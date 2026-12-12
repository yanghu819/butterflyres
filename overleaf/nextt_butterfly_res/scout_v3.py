"""Gate-2 2.88B + 250-step micro-anneal + 22-task CORE scout (exact V1 parity)."""
import argparse, json, math, os, shutil, time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from nanochat.loss_eval import evaluate_bpb as upstream_bpb
from nanochat.tokenizer import RustBPETokenizer
from nexttransformer.evaluation.formal import EvalRows, evaluate_core
from nexttransformer.models.config import candidate_config, debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.models.native.config import NativeTrainConfig
from nexttransformer.native.optimizer import set_schedule
from nexttransformer.protocol.admission import data_layout, share_batches
from nexttransformer.protocol.spec import Protocol
from nexttransformer.runtime.data import BestFitStream
from nexttransformer.runtime.process import initialize, reduce_sum, restore_rng, rng_state, synchronize
from nexttransformer.training.optimizer import build_optimizer


@torch.no_grad()
def eval_bpb_split(model, tokenizer, data_dir, resources, *, batch, rank, world, device, tokens=41_943_040):
    denominator = batch * world * model.config.sequence_len
    assert tokens % denominator == 0, f"{tokens} not divisible by {denominator}"
    stream_rank, stream_world, shares = data_layout(rank, world)
    stream = BestFitStream(data_dir, tokenizer, "val", stream_rank, stream_world, model.config.sequence_len)
    batches = share_batches(stream, batch, tokens // model.config.sequence_len // stream_world,
                            rank % shares, shares, device)
    byte_table = torch.load(Path(resources) / "tokenizer/token_bytes.pt", map_location=device, weights_only=True)
    wrapper = EvalRows(model, rank * (tokens // model.config.sequence_len // world))
    was_training = model.training
    old_offset = model.row_offset
    model.eval()
    t0 = time.perf_counter()
    try:
        val = upstream_bpb(wrapper, batches, tokens // denominator, byte_table)
        assert wrapper.input_tokens * world == tokens, "BPB token drift"
        return float(val), time.perf_counter() - t0
    finally:
        model.train(was_training)
        model.set_row_offset(old_offset)


def set_anneal_schedule(optimizer, k, anneal_steps, base_step, train_cfg):
    progress = (anneal_steps - k) / max(1, anneal_steps)
    mult = progress + (1.0 - progress) * train_cfg.final_lr_fraction
    mom = 0.97 + (0.90 - 0.97) * (k / max(1, anneal_steps))
    wd_scale = 0.5 * (1.0 + math.cos(math.pi * base_step / train_cfg.steps))
    for g in optimizer.param_groups:
        g["lr"] = g["initial_lr"] * mult
        if g["kind"] == "muon":
            g["momentum"] = mom
            g["weight_decay"] = g["initial_weight_decay"] * wd_scale
    return mult


def save_ckpt(out_dir, step, model, optimizer, stream, rank, world):
    cdir = out_dir / f"ckpt_{step:06d}"
    tmp = out_dir / f"ckpt_{step:06d}.tmp"
    if rank == 0:
        tmp.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()
    if rank == 0:
        torch.save(dict(step=step, model=model.state_dict()), tmp / "model.pt")
    torch.save(dict(optimizer=optimizer.state_dict(), stream=stream.state_dict(), rng=rng_state()),
               tmp / f"rank_{rank:02d}.pt")
    if world > 1:
        dist.barrier()
    if rank == 0:
        if cdir.exists():
            shutil.rmtree(cdir)
        os.replace(tmp, cdir)
        (out_dir / "latest.txt").write_text(str(step))
        for old in sorted(out_dir.glob("ckpt_*")):
            if old.name != cdir.name and not old.name.endswith(".tmp"):
                shutil.rmtree(old, ignore_errors=True)
    if world > 1:
        dist.barrier()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", type=str, required=True)
    ap.add_argument("--options-json", type=str, default="")
    ap.add_argument("--data-dir", type=Path, default=Path("./data/shards_50b"))
    ap.add_argument("--resources", type=Path, default=Path("./resources"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--base-steps", type=int, default=2500)
    ap.add_argument("--anneal-steps", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--debug-smoke", action="store_true")
    args = ap.parse_args()

    os.environ["NANOCHAT_BASE_DIR"] = str(args.resources)
    p = Protocol()
    rank, world, device = initialize(p.seed)
    train_cfg = NativeTrainConfig()

    if args.debug_smoke:
        config = replace(debug_config(args.method), vocab_size=32768)
    else:
        config = candidate_config(args.method)
        if args.options_json:
            opts = dict(config.options)
            opts.update(json.loads(args.options_json))
            config = replace(config, options=opts)

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
        print(f"[GATE2-V3] method={config.method} L={config.layers} M={config.mlp_width} opts={config.options} world={world} mb={args.micro_batch} dev={dev_name}", flush=True)

    tokenizer = RustBPETokenizer.from_directory(args.resources / "tokenizer")
    assert tokenizer.get_vocab_size() == config.vocab_size
    stream_rank, stream_world, shares = data_layout(rank, world)
    stream = BestFitStream(args.data_dir, tokenizer, "train", stream_rank, stream_world, config.sequence_len)

    if args.debug_smoke:
        acc = 2
        per_rank_rows = acc * args.micro_batch
        rows = per_rank_rows * world
        stream_rows = shares * per_rank_rows
        val_tokens = args.micro_batch * world * config.sequence_len
    else:
        rows = p.global_batch_tokens // config.sequence_len
        per_rank_rows = rows // world
        assert per_rank_rows % args.micro_batch == 0
        acc = per_rank_rows // args.micro_batch
        stream_rows = shares * acc * args.micro_batch
        val_tokens = p.val_tokens

    model = build_model(config, device, seed=p.seed)
    model.set_training_stage(0)
    wrapped = DDP(model, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False) if world > 1 else model
    optimizer = build_optimizer(model, train_cfg)

    start_step = 0
    latest_f = args.output / "latest.txt"
    if latest_f.exists():
        step_load = int(latest_f.read_text().strip())
        cdir = args.output / f"ckpt_{step_load:06d}"
        if (cdir / "model.pt").exists() and (cdir / f"rank_{rank:02d}.pt").exists():
            md = torch.load(cdir / "model.pt", map_location=device, weights_only=False)
            rd = torch.load(cdir / f"rank_{rank:02d}.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(md["model"])
            optimizer.load_state_dict(rd["optimizer"])
            stream.load_state_dict(rd["stream"])
            restore_rng(rd["rng"])
            start_step = step_load
            if rank == 0:
                print(f"[GATE2-V3] Resumed from step {start_step}", flush=True)

    if world > 1:
        rngs, routing = rng_state(), model.routing_rng_state()
        dummy = torch.zeros(args.micro_batch, config.sequence_len, dtype=torch.long, device=device)
        wrapped(dummy, dummy).backward()
        optimizer.zero_grad(set_to_none=True)
        restore_rng(rngs)
        model.restore_routing_rng(routing)

    total_steps = args.base_steps + args.anneal_steps
    metrics_path = args.output / "metrics.jsonl"

    def log_rec(rec):
        if rank == 0:
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)

    t_start = time.perf_counter()
    for step in range(start_step, total_steps):
        model.set_step(step)
        synchronize(device)
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        if step < args.base_steps:
            lr_m = set_schedule(optimizer, step, train_cfg)
            phase = "base"
        else:
            lr_m = set_anneal_schedule(optimizer, step - args.base_steps, args.anneal_steps, args.base_steps, train_cfg)
            phase = "anneal"

        totals = torch.zeros(2, device=device, dtype=torch.float64)
        batches = share_batches(stream, args.micro_batch, stream_rows, rank % shares, shares, device)
        for micro in range(acc):
            x, y = next(batches)
            model.set_row_offset(step * rows + rank * per_rank_rows + micro * args.micro_batch)
            with wrapped.no_sync() if world > 1 and micro < acc - 1 else nullcontext():
                loss = wrapped(x, y)
                (loss / acc).backward()
            totals += torch.stack((loss.detach().double() / (acc * world),
                                   x.new_full((), x.numel(), dtype=torch.float64)))
        assert next(batches, None) is None
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True))
        optimizer.step()
        synchronize(device)
        dt = time.perf_counter() - t0
        tr_loss, toks = reduce_sum(totals).tolist()
        step1 = step + 1

        if step1 == 1 or step1 % args.log_every == 0 or step1 == args.base_steps or step1 == total_steps:
            peak_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            log_rec(dict(event="train", phase=phase, step=step1, loss=round(tr_loss, 5), grad_norm=round(gnorm, 4),
                         lr_m=round(lr_m, 4), step_s=round(dt, 4), tok_s=int(toks / dt), peak_gb=round(peak_gb, 1),
                         elapsed_s=round(time.perf_counter() - t_start, 1)))

        if (step1 <= args.base_steps and step1 % args.eval_every == 0) or step1 == total_steps:
            val_bpb, val_s = eval_bpb_split(model, tokenizer, args.data_dir, args.resources,
                                            batch=args.micro_batch, rank=rank, world=world, device=device,
                                            tokens=val_tokens)
            log_rec(dict(event="val", phase=phase, step=step1, val_bpb=round(val_bpb, 6), val_s=round(val_s, 1)))

        if step1 % args.ckpt_every == 0 or step1 == args.base_steps or step1 == total_steps:
            save_ckpt(args.output, step1, model, optimizer, stream, rank, world)

    t_core = time.perf_counter()
    core_res = evaluate_core(model, tokenizer, args.resources, device,
                             smoke_max_per_task=4 if args.debug_smoke else None)
    core_s = time.perf_counter() - t_core
    if rank == 0:
        summary = dict(event="core", step=total_steps, core_metric=core_res["core_metric"],
                       centered_results=core_res.get("centered_results", {}), seconds=round(core_s, 1))
        (args.output / "core_final.json").write_text(json.dumps(summary, indent=2))
        log_rec(dict(event="core_done", step=total_steps, core_metric=round(core_res["core_metric"], 6),
                     seconds=round(core_s, 1)))
        # Keep lightweight final weights (2.7 GB, no optimizer state) for post-run diagnostics (e.g., BoolQ ROC-AUC)
        final_ckpt = args.output / f"ckpt_{total_steps:06d}/model.pt"
        if final_ckpt.exists():
            shutil.move(str(final_ckpt), str(args.output / "model_final.pt"))
        for old in sorted(args.output.glob("ckpt_*")):
            shutil.rmtree(old, ignore_errors=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
