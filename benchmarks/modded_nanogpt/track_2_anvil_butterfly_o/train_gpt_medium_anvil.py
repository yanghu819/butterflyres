"""NanoGPT speedrun, Track 2 (GPT-2 Medium, target val_loss <= 2.92):
ANVIL-2 Full-FP8 + 84.6M N-gram + Sampled Softmax + CUDA-Graphed Engine + PrefixButterflySO2.

Launch: torchrun --standalone --nproc_per_node=8 train_gpt_medium_anvil.py
"""
import os
import sys

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

from track_2_anvil.run_log import log_environment, read_source, start_run_log

code = read_source(sys.argv[0])

import copy
import gc
import time

import torch

torch.empty(
    1, device=f"cuda:{os.environ['LOCAL_RANK']}", requires_grad=True
).backward()
import torch._dynamo as dynamo
import torch.distributed as dist
from torch import nn

if int(os.environ.get("USE_CDT", "0")):
    torch._inductor.config.coordinate_descent_tuning = True  # allowed on GPT-2 Medium track

from track_2_anvil.canonical_mask import BackgroundCanonicalMask
from track_2_anvil.config import (
    LR_COOLDOWN_FRAC,
    SPLIT_EMBED_STAGE,
    TRAINING_STAGES,
    WS_POST_YARN_EXT,
    Hyperparameters,
)
from track_2_anvil.data import ScheduledBatches, cu_seqlens_rows, distributed_data_generator
from track_2_anvil.distributed import setup_distributed
from track_2_anvil.model.gpt import ATTN_BANK_ORDER, FP8_EXACT_SCALE_CALLS, GPT, MLP_HIDDEN_DIM
from track_2_anvil.model.prefix_prediction import build_prefix_table_bucket
from track_2_anvil.ngram_table import (
    MAX_CYCLE_STEPS,
    NGRAM_DIM,
    NgramTable,
    is_update_step,
    ngram_row_ids,
)
from track_2_anvil.perf.cuda_graphs.baked_addresses import assert_addresses_unchanged, baked_addresses
from track_2_anvil.perf.cuda_graphs.capture_plan import plan_warmup, step_graph_key
from track_2_anvil.perf.cuda_graphs.fp8_refresh_graphs import Fp8RefreshGraphs
from track_2_anvil.perf.cuda_graphs.optimizer_graphs import AnvilBankGraphs, assert_banks_alias_live_state
from track_2_anvil.perf.cuda_graphs.step_graphs import StepGraphs
from track_2_anvil.perf.deferred_gathers import DEFERRED_LABELS, DeferredGathers
from track_2_anvil.perf.kernels.mlp import prime_stage_cache
from track_2_anvil.perf.pinned_batches import PinnedBatchStaging
from track_2_anvil.perf.row_prefetch import PrefetchStaging, RowPrefetch
from track_2_anvil.perf.value_embed_pull import ValueEmbedPull
from track_2_anvil.sampled_softmax import SampledSoftmax
from track_2_anvil.schedule import TrainingSchedule
from track_2_anvil.tail_average import TailAverages
from track_2_anvil.training import TrainingManager

dynamo.config.recompile_limit = 64
PRINT_EVERY = 25


def train_step(training_manager, step_graphs, row_prefetch, sampled_softmax, batches, deferred_gathers,
               step: int, lm_head_f8_col, prefetch_next: bool):
    batch = batches.peek(step)
    ngram_table = row_prefetch.ngram
    ngram_slots = row_prefetch.forward_slots(step, batch.ngram_ids)
    sampled_softmax.upload(step, batch.targets_cpu)
    deferred_gathers.flush()
    sampled_loss = sampled_softmax.gather(step, lm_head_f8_col)
    step_graphs.forward(step, batch, ngram_slots, training_manager.get_forward_args(sampled_loss))
    row_prefetch.after_forward(step)
    ngram_grad = step_graphs.backward()
    ngram_table.accumulate_grad(ngram_slots, step_graphs.hold_ngram_grad(
        ngram_grad, pending=len(ngram_table.pending), event_this_step=row_prefetch.is_update(step)))
    sampled_softmax.mark_readers_done()
    row_prefetch.post_prep(step)
    if prefetch_next:
        sampled_softmax.prefetch(step + 1, batches.peek(step + 1).targets_cpu)
    gathers = training_manager.step_optimizers(step, row_prefetch, DEFERRED_LABELS)
    deferred_gathers.hand_over(gathers, refresh_lm=training_manager.is_adam_step(step))
    batches.take(step)


def _copy_state_to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device="cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _copy_state_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_copy_state_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_copy_state_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def main():
    args = Hyperparameters()
    env = setup_distributed()
    vram_cap_gib = float(os.environ.get("H100_VRAM_CAP_GIB", "0"))
    if vram_cap_gib > 0:
        total_gib = torch.cuda.get_device_properties(env.device).total_memory / (1024 ** 3)
        if vram_cap_gib < total_gib:
            torch.cuda.set_per_process_memory_fraction(vram_cap_gib / total_gib, env.device)
    if args.train_seed is not None:
        torch.manual_seed(args.train_seed)

    max_step_tokens = max(s.batch_size for s in TRAINING_STAGES) // env.world_size
    val_tokens_per_rank = args.val_batch_size // env.world_size
    batch_tokens = [s.batch_size // env.world_size for s in TRAINING_STAGES] + [val_tokens_per_rank]
    batch_staging = PinnedBatchStaging(max(batch_tokens), max(map(cu_seqlens_rows, batch_tokens)), env.device)

    def train_loader():
        return distributed_data_generator(
            args.train_files, TRAINING_STAGES[0].batch_size, TRAINING_STAGES[0].train_max_seq_len, batch_staging,
        )

    def val_loader():
        return distributed_data_generator(args.val_files, args.val_batch_size, -1, batch_staging, align_to_bos=False)

    training_schedule = TrainingSchedule(
        TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations, device=env.device,
        cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE, ws_post_yarn_ext=WS_POST_YARN_EXT,
    )

    print0, flush_log = start_run_log(env.master_process, args.run_id)
    log_environment(print0, code)
    flush_log()

    ########################################
    #          Model and optimizer         #
    ########################################
    model: nn.Module = GPT(
        vocab_size=50257,
        num_layers=16,
        num_heads=8,
        head_dim=128,
        model_dim=1024,
        max_seq_len=val_tokens_per_rank,
        ngram_dim=NGRAM_DIM,
        world_size=env.world_size,
        device=env.device,
    ).cuda()
    bf_p = sum(p.numel() for n, p in model.named_parameters() if n.startswith("bf_"))
    print0(
        f"Track2-ANVIL-Butterfly: L=16 D=1024 H=8 MLP={MLP_HIDDEN_DIM} USE_BUTTERFLY={int(model.use_butterfly)} "
        f"bf_params={bf_p:,} USE_CDT={os.environ.get('USE_CDT', '0')} "
        f"seed={'random' if args.train_seed is None else args.train_seed} "
        f"steps={training_schedule.total_steps} stage boundaries={training_schedule.boundaries}",
        console=True,
    )
    model.cast_matrix_weights_bf16()
    for param in model.parameters():
        dist.broadcast(param.detach(), 0)
    dist.broadcast(model.ngram_sign_pool, 0)

    ngram_table = NgramTable(model.ngram_cache, max_step_tokens=max_step_tokens,
                             max_events=training_schedule.total_steps,
                             rank=env.rank, world_size=env.world_size, device=env.device)
    prefetch_staging = PrefetchStaging(max_ngram_rows=2 * MAX_CYCLE_STEPS * max_step_tokens,
                                       max_value_embed_rows=model.value_embeds.shape[0], device=env.device)
    model.quantize_attn_fp8()
    model.quantize_mlp_fp8(refresh_lm=True)
    prime_stage_cache()

    sampled_softmax = SampledSoftmax(
        training_schedule, model.vocab_size, model_dim=model.lm_head.in_features, max_rows=max_step_tokens,
        rank=env.rank, world_size=env.world_size, device=env.device,
    )
    print0(f"sampled softmax: P by step change {[(s, sampled_softmax.counts[s]) for s in [0, *sampled_softmax.count_change_steps()]]}", console=True)

    uncompiled_model = model
    model: nn.Module = torch.compile(model, dynamic=False, fullgraph=True)
    optimizer_graphs = AnvilBankGraphs(env.device)
    training_manager = TrainingManager(model, training_schedule, bank_update=optimizer_graphs.update)
    value_embed_pull = ValueEmbedPull(model.value_embeds, model.vocab_size, training_manager.optimizer,
                                      rank=env.rank, world_size=env.world_size, device=env.device)
    tail_averages = TailAverages(training_manager.optimizer, env.rank, value_embed_updates=is_update_step,
                                 total_steps=training_schedule.total_steps)

    step_keys = [step_graph_key(training_schedule, sampled_softmax.counts, s, env.world_size)
                 for s in range(training_schedule.total_steps)]
    step_graphs = StepGraphs(model, training_manager.optimizer, step_keys, ngram_table, value_embed_pull,
                             max_step_tokens, env.device)
    fp8_refresh = Fp8RefreshGraphs(uncompiled_model)
    deferred_gathers = DeferredGathers(value_embed_pull, fp8_refresh)

    ########################################
    #            Warmup kernels            #
    ########################################
    print0("Compiling model, warming up kernels and capturing CUDA graphs", console=True)
    # Keep the untimed post-warmup reset snapshot on CPU (~3 GiB saved on GPU during graph capture).
    initial_state = dict(model=_copy_state_to_cpu(model.state_dict()),
                         optimizer=_copy_state_to_cpu(training_manager.optimizer.state_dict()))
    torch.cuda.empty_cache()

    transition_steps = sorted(set(training_manager.get_transition_steps()) | set(sampled_softmax.count_change_steps()))
    split_step = training_schedule.split_step
    compile_steps = sorted({0, 1} | {s + offset for s in transition_steps for offset in [-2, -1, 0, 1] if s + offset >= 2}
                           | {split_step + offset for offset in [1, 2, 3] if split_step + offset < training_schedule.total_steps})
    capture_plan = plan_warmup(compile_steps, step_keys, training_manager.is_adam_step, FP8_EXACT_SCALE_CALLS)
    warmup_steps = capture_plan.steps
    assert split_step in warmup_steps
    sampled_softmax.assert_warmup_covers(warmup_steps)
    print0(f"Sampling steps {warmup_steps} for warmup; {len(capture_plan.visits)} step-graph configurations "
           f"(warmup visits {sorted(capture_plan.visits.values())}); optimizer graphs at pos "
           f"{capture_plan.optimizer_capture_at}, fp8 refresh at pos {capture_plan.fp8_capture_at}", console=True)
    warmup_batches = ScheduledBatches(train_loader(), training_schedule, steps=warmup_steps)
    warmup_prefetch = RowPrefetch(ngram_table, value_embed_pull, warmup_batches, warmup_steps,
                                  training_manager.is_adam_step, prefetch_staging)
    for position, step in enumerate(warmup_steps):
        training_manager.advance_schedule(step)
        deferred_gathers.flush()
        if position == capture_plan.optimizer_capture_at:
            optimizer_graphs.capture([training_manager.optimizer.banks[label] for label in training_manager.work_order
                                      if label in training_manager.optimizer.banks])
        if position == capture_plan.fp8_capture_at:
            fp8_refresh.capture()
        train_step(training_manager, step_graphs, warmup_prefetch, sampled_softmax, warmup_batches, deferred_gathers,
                   step, uncompiled_model.lm_head_f8_col, prefetch_next=False)
    print0("Resetting Model", console=True)
    deferred_gathers.flush_final()
    warmup_prefetch.close()
    step_graphs.seal()
    optimizer_graphs.seal()
    fp8_refresh.seal()
    torch.cuda.synchronize()
    addresses = baked_addresses(uncompiled_model, training_manager.optimizer, step_graphs)
    model.zero_grad(set_to_none=True)
    model.load_state_dict(initial_state["model"])
    training_manager.reset(initial_state["optimizer"])
    ngram_table.reset()
    value_embed_pull.reset()
    sampled_softmax.reset()
    del warmup_batches, warmup_prefetch, initial_state
    model.rearm_fp8_bootstrap()
    model.quantize_attn_fp8()
    model.quantize_mlp_fp8(refresh_lm=True)
    model.train()
    assert_addresses_unchanged(addresses, baked_addresses(uncompiled_model, training_manager.optimizer, step_graphs))
    assert_banks_alias_live_state(training_manager.optimizer)
    del addresses
    print0(f"CUDA graphs sealed: {2 * len(step_graphs.captured)} step, {len(optimizer_graphs.graphs)} optimizer, "
           f"{len(fp8_refresh.captured)} fp8 refresh; addresses unchanged across reset", console=True)

    ########################################
    #        Training and validation       #
    ########################################
    batches = ScheduledBatches(train_loader(), training_schedule, steps=range(training_schedule.total_steps))
    row_prefetch = RowPrefetch(ngram_table, value_embed_pull, batches, range(training_schedule.total_steps),
                               is_update_step, prefetch_staging)
    canon_mask_builder = BackgroundCanonicalMask(model.vocab_size, owner=env.master_process, print0=print0)

    gc.collect()
    gc.freeze()
    gc.disable()
    uncompiled_model.limit_yarn_rebuild(max_step_tokens)

    training_time_ms = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    canon_mask_builder.start()
    model.prefix_table.copy_(build_prefix_table_bucket(model.vocab_size, bucket=env.rank, num_buckets=env.world_size))
    dist.all_reduce(model.prefix_table, op=dist.ReduceOp.MAX)
    sampled_softmax.set_prefix_table(model.prefix_table.cpu().numpy())

    for step in range(training_schedule.total_steps + 1):
        last_step = (step == training_schedule.total_steps)
        training_manager.advance_schedule(step)
        if last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0):
            if last_step:
                deferred_gathers.flush_final()
                training_manager.apply_final_ws_ext()
                canon_mask_builder.wait()
                canon_mask_builder.collect(model.canon_mask)
                tail_averages.ship()
            else:
                deferred_gathers.flush()
                value_embed_pull.gather_replica()
            uncompiled_model.complete_yarn_tables()
            assert args.val_tokens % args.val_batch_size == 0
            val_steps = args.val_tokens // args.val_batch_size
            val_loader_iter = val_loader()
            val_batches = [next(val_loader_iter) for _ in range(val_steps)]
            del val_loader_iter
            val_pulls = ngram_table.eval_pulls([batch.ngram_ids for batch in val_batches])
            for pull in val_pulls:
                ngram_table.land(pull)
            torch.cuda.synchronize()
            training_time_ms += 1000 * (time.perf_counter() - t0)
            if last_step:
                # Off the clock: free captured training step graphs (~40 GiB pool) before final 262k-tok eval.
                step_graphs.release()
                gc.collect()
                torch.cuda.empty_cache()
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch, pull in zip(val_batches, val_pulls):
                    ngram_table.land(pull)
                    val_loss += model(batch.inputs, batch.targets, batch.cum_seqlens, ngram_table.slots(pull, batch.ngram_ids),
                                      training_manager.get_forward_args()).mean()
            val_loss /= val_steps
            del val_batches, val_pulls
            dist.reduce(val_loss, 0, op=dist.ReduceOp.AVG)
            print0(f"step:{step}/{training_schedule.total_steps} val_loss:{val_loss:.4f} train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms/max(step, 1):.2f}ms", console=True)
            flush_log()
            gc.collect()
            model.train()
            torch.cuda.synchronize()
            t0 = time.perf_counter()

        if last_step:
            if env.master_process and args.save_checkpoint:
                log = dict(step=step, code=code, model=model.state_dict(), optimizer=training_manager.get_state())
                os.makedirs(f"logs/{args.run_id}", exist_ok=True)
                torch.save(log, f"logs/{args.run_id}/state_step{step:06d}.pt")
            break

        train_step(training_manager, step_graphs, row_prefetch, sampled_softmax, batches, deferred_gathers,
                   step, uncompiled_model.lm_head_f8_col, prefetch_next=step + 1 < training_schedule.total_steps)
        tail_averages.tick(step)

        if (step + 1) % PRINT_EVERY == 0 or step + 1 >= training_schedule.total_steps - 1:
            approx_training_time_ms = training_time_ms + 1000 * (time.perf_counter() - t0)
            print0(f"step:{step+1}/{training_schedule.total_steps} train_time:{approx_training_time_ms:.0f}ms step_avg:{approx_training_time_ms/(step + 1):.2f}ms", console=True)

    gc.enable()
    print0(f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
           f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB", console=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
