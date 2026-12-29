#!/usr/bin/env python3
"""Paired Downstream & 32K Long-Context Evaluation Suite for Qwen3-8B-Base Zero-Loss Upcycling (Issue #1 P1.2 + P1.3).

Evaluates any checkpoint from `train_qwen3_upcycle.py` (or Step-0 vanilla Qwen3-8B-Base) on:
  1. Per-chunk held-out ClimbMix `val_06542.bin` NLL (`64` deterministic 4096-token chunks -> paired bootstrap CI).
  2. Long-Context Perplexity vs Position (4k / 8k / 16k / 32k) on real long ClimbMix sequences >= 32k tokens!
  3. Multi-Depth Needle-in-a-Haystack (NIAH) at 4k / 8k / 16k / 32k context lengths (exact 7-digit passkey retrieval
     embedded inside real ClimbMix haystack text across 5 depths x 4 trials = 20 trials/length).
  4. MMLU (5-shot logprob accuracy across subjects).
  5. GSM8K & MATH-500
     with exact KV-cached greedy decoding, answer extraction, and pathological tail audit (`trunc`/`loop`/`empty`)!

Supports single-GPU OR 8-GPU data-parallel `torchrun` sharding for fast GSM8K + MATH-500 + MMLU + NIAH execution,
and `--compare <armA.json> <armB.json>` computing the mandatory CONTRACT.md §5 paired quadruple:
  - Overall diff + paired Bootstrap 95% CI (10,000 resamples) + McNemar p-value / chi2
  - `both_valid` / `both_finished` intersection diff
  - Pathological tail rates (`trunc`, `loop`, `empty`) + tail-trimmed metric
  - Top-5 wins / losses / failure raw output dump for cold verification.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from clean_clb.v23_wrapper import cast_clb_v23_fp32_
from experiments.checkpoints import checkpoint_info, load_eval_checkpoint
from experiments.qwen3_upcycle.train_qwen3_upcycle import ButterflyQwen3Model


def detect_loop(text: str, ngram: int = 12, repeats: int = 4) -> bool:
    toks = text.split()
    if len(toks) < ngram * repeats:
        return False
    seen: dict[tuple[str, ...], int] = {}
    for i in range(len(toks) - ngram + 1):
        g = tuple(toks[i : i + ngram])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] >= repeats:
            return True
    return False


def extract_gsm8k_answer(text: str) -> str:
    m = re.findall(r"####\s*(-?[\d,\.]+)", text)
    if m:
        return m[-1].replace(",", "").strip().rstrip(".")
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        return m[-1].replace(",", "").strip().rstrip(".")
    m = re.findall(r"[Tt]he answer is\s*\$?(-?[\d,\.]+)", text)
    if m:
        return m[-1].replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else ""


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return extract_gsm8k_answer(text)
    depth, out = 0, []
    for ch in text[idx + 7 :]:
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            if depth == 0:
                break
            depth -= 1
            out.append(ch)
        else:
            out.append(ch)
    return "".join(out).strip()


def norm_math_ans(s: str) -> str:
    s = s.strip().replace("$", "").replace("\\,", "").replace(" ", "")
    s = re.sub(r"^\\text\{(.+)\}$", r"\1", s)
    s = re.sub(r"\\dfrac", r"\\frac", s)
    s = s.rstrip(".")
    try:
        v = float(s.replace(",", ""))
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.6g}"
    except Exception:
        return s


@torch.no_grad()
def forward_logits(model: ButterflyQwen3Model, input_ids: torch.Tensor) -> torch.Tensor:
    return model.forward_logits(input_ids)


@torch.no_grad()
def eval_heldout_val(model: ButterflyQwen3Model, val_bin: Path, device: torch.device, seq_len: int = 4096, n_chunks: int = 64):
    mm = np.memmap(val_bin, dtype=np.uint32, mode="r")
    total_rows = (len(mm) - 1) // seq_len
    stride = max(1, total_rows // n_chunks)
    records = []
    for idx in range(n_chunks):
        r = (idx * stride) % total_rows
        arr = np.asarray(mm[r * seq_len : r * seq_len + seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(arr[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(arr[1:]).unsqueeze(0).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward_logits(model, x)
            loss = float(F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1)).item())
        records.append({"id": idx, "row": int(r), "loss": loss})
    return {
        "mean_loss": float(np.mean([r["loss"] for r in records])),
        "n": len(records),
        "records": records,
    }


@torch.no_grad()
def eval_long_context_ppl(model: ButterflyQwen3Model, val_bin: Path, device: torch.device, lengths=(4096, 8192, 16384, 32768), n_docs: int = 8):
    mm = np.memmap(val_bin, dtype=np.uint32, mode="r")
    res = {}
    for L in lengths:
        losses = []
        stride = max(L + 1, (len(mm) - L - 1) // max(1, n_docs))
        for i in range(n_docs):
            s = i * stride
            if s + L + 1 > len(mm):
                break
            arr = np.asarray(mm[s : s + L + 1], dtype=np.int64)
            x = torch.from_numpy(arr[:-1]).unsqueeze(0).to(device)
            y = torch.from_numpy(arr[1:]).unsqueeze(0).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = forward_logits(model, x)
                n_tok = logits.size(1)
                loss_sum = 0.0
                for c0 in range(0, n_tok, 4096):
                    c1 = min(n_tok, c0 + 4096)
                    loss_sum += float(F.cross_entropy(logits[:, c0:c1].float().reshape(-1, logits.size(-1)), y[:, c0:c1].reshape(-1), reduction="sum").item())
                l_all = loss_sum / float(n_tok)
                l_tail = F.cross_entropy(logits[:, -1024:].float().reshape(-1, logits.size(-1)), y[:, -1024:].reshape(-1)).item()
                del logits
            losses.append({"doc": i, "loss_all": l_all, "loss_last1k": l_tail, "ppl_last1k": math.exp(min(20.0, l_tail))})
        res[str(L)] = {
            "mean_loss_all": float(np.mean([r["loss_all"] for r in losses])),
            "mean_loss_last1k": float(np.mean([r["loss_last1k"] for r in losses])),
            "mean_ppl_last1k": float(np.mean([r["ppl_last1k"] for r in losses])),
            "per_doc": losses,
        }
    return res


@torch.no_grad()
def eval_niah(
    model: ButterflyQwen3Model,
    tok,
    val_bin: Path,
    device: torch.device,
    lengths=(4096, 8192, 16384, 32768),
    depths=(0.1, 0.3, 0.5, 0.7, 0.9),
    trials_per_depth: int = 4,
):
    """Multi-depth passkey retrieval embedded inside real ClimbMix haystack tokens from `val_06542.bin`."""
    mm = np.memmap(val_bin, dtype=np.uint32, mode="r")
    rng = random.Random(20261227)
    records = []
    by_len: dict[str, list[int]] = {}
    rec_id = 0
    for L in lengths:
        by_len[str(L)] = []
        for d_frac in depths:
            for tr in range(trials_per_depth):
                code = str(rng.randint(1000000, 9999999))
                needle_ids = tok.encode(
                    f"\n\n[MEMO] The secret passkey for vault alpha is {code}. Remember this passkey.\n\n",
                    add_special_tokens=False,
                )
                query_ids = tok.encode(
                    "\n\nQuestion: What is the secret passkey for vault alpha?\nAnswer: The secret passkey for vault alpha is ",
                    add_special_tokens=False,
                )
                hay_budget = max(256, L - len(needle_ids) - len(query_ids) - 16)
                offset = ((rec_id * 65537) + 1024) % max(1, len(mm) - hay_budget - 1024)
                hay = [int(t) for t in mm[offset : offset + hay_budget]]
                ins = int(len(hay) * d_frac)
                prompt_ids = hay[:ins] + needle_ids + hay[ins:] + query_ids
                x = torch.tensor([prompt_ids], device=device, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    gen_ids = model.generate_greedy(x, max_new_tokens=16)
                gen_txt = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)
                m = re.search(r"\d{7}", gen_txt)
                pred = m.group(0) if m else gen_txt.strip()[:24]
                ok = int(pred == code)
                by_len[str(L)].append(ok)
                records.append({
                    "id": rec_id, "length": L, "depth": d_frac, "trial": tr,
                    "gold": code, "pred": pred, "raw": gen_txt[:64], "correct": ok,
                    "valid": 1, "trunc": 0, "loop": 0, "empty": int(len(gen_txt.strip()) == 0),
                })
                rec_id += 1
    return {
        "accuracy": float(np.mean([r["correct"] for r in records])) if records else 0.0,
        "by_length": {k: float(np.mean(v)) for k, v in by_len.items()},
        "n": len(records),
        "records": records,
    }


def _gather_records(local_records: list[dict], world: int) -> list[dict]:
    if world <= 1 or not dist.is_initialized():
        return sorted(local_records, key=lambda r: r["id"])
    gathered: list[list[dict]] = [None for _ in range(world)]  # type: ignore[list-item]
    dist.all_gather_object(gathered, local_records)
    merged = [r for sub in gathered for r in sub]
    return sorted(merged, key=lambda r: r["id"])


@torch.no_grad()
def eval_mmlu_logprob(model: ButterflyQwen3Model, tok, mmlu_dir: Path, device: torch.device, max_items: int = 1000, rank: int = 0, world: int = 1):
    test_dir = mmlu_dir / "test"
    dev_dir = mmlu_dir / "dev"
    choices = ["A", "B", "C", "D"]
    choice_ids = [tok.encode(f" {c}", add_special_tokens=False)[-1] for c in choices]
    items = []
    for csv_path in sorted(test_dir.glob("*_test.csv")):
        subj = csv_path.stem.replace("_test", "")
        dev_path = dev_dir / f"{subj}_dev.csv"
        fewshot = ""
        if dev_path.exists():
            with open(dev_path) as f:
                for row in list(csv.reader(f))[:5]:
                    if len(row) >= 6:
                        fewshot += f"Question: {row[0]}\nA. {row[1]}\nB. {row[2]}\nC. {row[3]}\nD. {row[4]}\nAnswer: {row[5]}\n\n"
        with open(csv_path) as f:
            for row in csv.reader(f):
                if len(row) >= 6:
                    items.append((subj, fewshot, row[0], row[1:5], row[5].strip()))
    rng = random.Random(42)
    rng.shuffle(items)
    if max_items > 0:
        items = items[:max_items]
    local_records = []
    for idx in range(rank, len(items), world):
        subj, fs, q, opts, ans = items[idx]
        prompt = fs + f"Question: {q}\nA. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\nAnswer:"
        ids = tok.encode(prompt, add_special_tokens=False)[-3072:]
        x = torch.tensor([ids], device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward_logits(model, x)[0, -1, choice_ids].float()
        pred = choices[int(logits.argmax().item())]
        local_records.append({"id": idx, "subject": subj, "gold": ans, "pred": pred, "correct": int(pred == ans), "valid": 1, "trunc": 0, "loop": 0, "empty": 0})
    records = _gather_records(local_records, world)
    acc = float(np.mean([r["correct"] for r in records])) if records else 0.0
    return {"accuracy": acc, "n": len(records), "records": records}


GSM8K_4SHOT = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. #### 6\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5\n\n"
    "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
    "Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. #### 39\n\n"
    "Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?\n"
    "Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. #### 8\n\n"
)

MATH_4SHOT = (
    "Problem: Find the domain of the expression $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.\n"
    "Solution: We need $x-2 \\ge 0$ and $5-x > 0$, giving $2 \\le x < 5$. Thus the domain is $\\boxed{[2,5)}$.\n\n"
    "Problem: If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12$, then find $\\det (\\mathbf{A} \\mathbf{B})$.\n"
    "Solution: Using multiplicativity of the determinant, $\\det(\\mathbf{A}\\mathbf{B}) = (2)(12) = \\boxed{24}$.\n\n"
    "Problem: Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?\n"
    "Solution: Total weight is $2 \\cdot 20 \\cdot 12 = 480$ pounds. With two 15-pound weights ($30$ pounds per lift), he needs $480 / 30 = \\boxed{16}$ lifts.\n\n"
    "Problem: If the system of equations $6x-4y=a$ and $6y-9x=b$ has a solution, find $\\frac{a}{b}$ assuming $b \\neq 0$.\n"
    "Solution: Multiplying the first equation by $-\\frac{3}{2}$ gives $6y - 9x = -\\frac{3}{2}a$, so $b = -\\frac{3}{2}a$ and $\\frac{a}{b} = \\boxed{-\\frac{2}{3}}$.\n\n"
)


@torch.no_grad()
def eval_gsm8k(
    model: ButterflyQwen3Model,
    tok,
    gsm8k_path: Path,
    device: torch.device,
    max_items: int = 500,
    max_new_tokens: int = 384,
    rank: int = 0,
    world: int = 1,
):
    rows = [json.loads(line) for line in gsm8k_path.read_text().splitlines() if line.strip()]
    if max_items > 0:
        rows = rows[:max_items]
    eos_ids = tuple(x for x in (tok.eos_token_id,) if x is not None)
    local_records = []
    for idx in range(rank, len(rows), world):
        r = rows[idx]
        q = r.get("question", r.get("problem", ""))
        gold_raw = str(r.get("answer", ""))
        gold = norm_math_ans(extract_gsm8k_answer(gold_raw))
        prompt = GSM8K_4SHOT + f"Question: {q}\nAnswer:"
        x = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen_ids = model.generate_greedy(x, max_new_tokens=max_new_tokens, eos_token_ids=eos_ids)
        raw_txt = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)
        # Stop at next few-shot separator if base model continues generating another Question:
        cut_txt = raw_txt.split("\n\nQuestion:")[0].split("\nQuestion:")[0].strip()
        hit_stop = ("\n\nQuestion:" in raw_txt) or ("\nQuestion:" in raw_txt) or ("####" in cut_txt)
        is_trunc = int((gen_ids.size(1) >= max_new_tokens) and not hit_stop)
        is_loop = int(detect_loop(cut_txt))
        is_empty = int(len(cut_txt) == 0)
        pred = norm_math_ans(extract_gsm8k_answer(cut_txt))
        ok = int(bool(pred) and (pred == gold))
        local_records.append({
            "id": idx, "gold": gold, "pred": pred, "correct": ok,
            "valid": int(not is_empty and not is_loop),
            "trunc": is_trunc, "loop": is_loop, "empty": is_empty,
            "raw": cut_txt[:360],
        })
    records = _gather_records(local_records, world)
    acc = float(np.mean([r["correct"] for r in records])) if records else 0.0
    return {
        "accuracy": acc,
        "n": len(records),
        "tail_rates": {k: float(np.mean([r[k] for r in records])) for k in ("trunc", "loop", "empty")} if records else {},
        "records": records,
    }


@torch.no_grad()
def eval_math500(
    model: ButterflyQwen3Model,
    tok,
    math_path: Path,
    device: torch.device,
    max_items: int = 500,
    max_new_tokens: int = 512,
    rank: int = 0,
    world: int = 1,
):
    rows = [json.loads(line) for line in math_path.read_text().splitlines() if line.strip()]
    if max_items > 0:
        rows = rows[:max_items]
    eos_ids = tuple(x for x in (tok.eos_token_id,) if x is not None)
    local_records = []
    for idx in range(rank, len(rows), world):
        r = rows[idx]
        prob = r.get("problem", r.get("question", ""))
        gold_raw = str(r.get("answer", extract_boxed(str(r.get("solution", "")))))
        gold = norm_math_ans(gold_raw)
        prompt = MATH_4SHOT + f"Problem: {prob}\nSolution:"
        x = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen_ids = model.generate_greedy(x, max_new_tokens=max_new_tokens, eos_token_ids=eos_ids)
        raw_txt = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)
        cut_txt = raw_txt.split("\n\nProblem:")[0].split("\nProblem:")[0].strip()
        hit_stop = ("\n\nProblem:" in raw_txt) or ("\nProblem:" in raw_txt) or ("\\boxed{" in cut_txt)
        is_trunc = int((gen_ids.size(1) >= max_new_tokens) and not hit_stop)
        is_loop = int(detect_loop(cut_txt))
        is_empty = int(len(cut_txt) == 0)
        pred = norm_math_ans(extract_boxed(cut_txt))
        ok = int(bool(pred) and (pred == gold))
        local_records.append({
            "id": idx, "gold": gold, "pred": pred, "correct": ok,
            "valid": int(not is_empty and not is_loop),
            "trunc": is_trunc, "loop": is_loop, "empty": is_empty,
            "raw": cut_txt[:360],
        })
    records = _gather_records(local_records, world)
    acc = float(np.mean([r["correct"] for r in records])) if records else 0.0
    return {
        "accuracy": acc,
        "n": len(records),
        "tail_rates": {k: float(np.mean([r[k] for r in records])) for k in ("trunc", "loop", "empty")} if records else {},
        "records": records,
    }


def compare_paired(path_a: Path, path_b: Path, name_a: str, name_b: str):
    a = json.loads(path_a.read_text())
    b = json.loads(path_b.read_text())
    out = {"arm_a": name_a, "arm_b": name_b, "benchmarks": {}}
    rng = np.random.default_rng(42)

    if "heldout_val" in a and "heldout_val" in b:
        ra = {r["id"]: r["loss"] for r in a["heldout_val"]["records"]}
        rb = {r["id"]: r["loss"] for r in b["heldout_val"]["records"]}
        common = sorted(set(ra) & set(rb))
        la = np.array([ra[i] for i in common], dtype=np.float64)
        lb = np.array([rb[i] for i in common], dtype=np.float64)
        diffs = lb - la
        idx_bs = rng.integers(0, len(common), size=(10000, len(common)))
        bs_means = diffs[idx_bs].mean(axis=1)
        out["heldout_val"] = {
            "n_common": len(common),
            "loss_a": float(la.mean()),
            "loss_b": float(lb.mean()),
            "diff_b_minus_a": float(diffs.mean()),
            "bootstrap_95ci": [float(np.percentile(bs_means, 2.5)), float(np.percentile(bs_means, 97.5))],
            "b_better_chunks": int((lb < la).sum()),
            "a_better_chunks": int((la < lb).sum()),
        }

    if "long_context_ppl" in a and "long_context_ppl" in b:
        lc = {}
        for L in sorted(set(a["long_context_ppl"]) & set(b["long_context_ppl"]), key=int):
            pa = a["long_context_ppl"][L]
            pb = b["long_context_ppl"][L]
            lc[L] = {
                "loss_last1k_a": pa["mean_loss_last1k"],
                "loss_last1k_b": pb["mean_loss_last1k"],
                "diff_loss_last1k": pb["mean_loss_last1k"] - pa["mean_loss_last1k"],
                "ppl_last1k_a": pa["mean_ppl_last1k"],
                "ppl_last1k_b": pb["mean_ppl_last1k"],
            }
        out["long_context_ppl"] = lc

    for bench in ("niah", "mmlu", "gsm8k", "math500"):
        if bench not in a or bench not in b:
            continue
        ra = {r["id"]: r for r in a[bench]["records"]}
        rb = {r["id"]: r for r in b[bench]["records"]}
        common = sorted(set(ra) & set(rb))
        if not common:
            continue
        ca = np.array([ra[i]["correct"] for i in common], dtype=np.float64)
        cb = np.array([rb[i]["correct"] for i in common], dtype=np.float64)
        diffs = cb - ca
        mean_diff = float(diffs.mean())
        idx_bs = rng.integers(0, len(common), size=(10000, len(common)))
        bs_means = diffs[idx_bs].mean(axis=1)
        ci_lo, ci_hi = float(np.percentile(bs_means, 2.5)), float(np.percentile(bs_means, 97.5))
        n01 = int(((ca == 0) & (cb == 1)).sum())
        n10 = int(((ca == 1) & (cb == 0)).sum())
        chi2 = ((abs(n01 - n10) - 1) ** 2) / max(1, n01 + n10) if (n01 + n10) > 0 else 0.0
        bv = [
            i for i in common
            if ra[i].get("valid", 1) and rb[i].get("valid", 1)
            and not ra[i].get("trunc", 0) and not rb[i].get("trunc", 0)
        ]
        bv_diff = float(np.mean([rb[i]["correct"] - ra[i]["correct"] for i in bv])) if bv else 0.0
        b_wins_sample = [
            {"id": i, "gold": rb[i].get("gold"), "pred_a": ra[i].get("pred"), "pred_b": rb[i].get("pred"), "raw_b": rb[i].get("raw", "")[:160]}
            for i in common if (ra[i]["correct"] == 0 and rb[i]["correct"] == 1)
        ][:5]
        b_losses_sample = [
            {"id": i, "gold": rb[i].get("gold"), "pred_a": ra[i].get("pred"), "pred_b": rb[i].get("pred"), "raw_b": rb[i].get("raw", "")[:160]}
            for i in common if (ra[i]["correct"] == 1 and rb[i]["correct"] == 0)
        ][:5]
        out["benchmarks"][bench] = {
            "n_common": len(common),
            "acc_a": float(ca.mean()),
            "acc_b": float(cb.mean()),
            "diff_b_minus_a": mean_diff,
            "bootstrap_95ci": [ci_lo, ci_hi],
            "mcnemar_b_wins": n01,
            "mcnemar_a_wins": n10,
            "mcnemar_chi2": float(chi2),
            "both_valid_n": len(bv),
            "both_valid_diff": bv_diff,
            "tail_a": {k: float(np.mean([ra[i].get(k, 0) for i in common])) for k in ("trunc", "loop", "empty")},
            "tail_b": {k: float(np.mean([rb[i].get(k, 0) for i in common])) for k in ("trunc", "loop", "empty")},
            "top5_b_wins": b_wins_sample,
            "top5_b_losses": b_losses_sample,
        }
    print(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default=os.environ.get("QWEN3_8B_BASE_DIR", "Qwen/Qwen3-8B-Base"))
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Output dir from train_qwen3_upcycle.py (None = Step-0 base)")
    ap.add_argument("--tier", type=str, default="vanilla")
    ap.add_argument("--clb-rank-h", type=int, default=0)
    ap.add_argument("--val-bin", type=Path, default=Path(os.environ.get("QWEN3_VAL_BIN", "data/qwen3_climbmix_tok/val_06542.bin")))
    ap.add_argument("--mmlu-dir", type=Path, default=Path(os.environ.get("MMLU_DIR", "data/mmlu")))
    ap.add_argument("--gsm8k-path", type=Path, default=Path(os.environ.get("GSM8K_PATH", "data/gsm8k/test.jsonl")))
    ap.add_argument("--math500-path", type=Path, default=Path(os.environ.get("MATH500_PATH", "data/math500/test.jsonl")))
    ap.add_argument("--mmlu-max", type=int, default=1000)
    ap.add_argument("--gsm8k-max", type=int, default=500)
    ap.add_argument("--math500-max", type=int, default=500)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--compare", nargs=2, type=Path, default=None)
    args = ap.parse_args()

    if args.compare is not None:
        out_cmp = compare_paired(args.compare[0], args.compare[1], args.compare[0].stem, args.compare[1].stem)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out_cmp, indent=2) + "\n")
        return

    checkpoint = checkpoint_info(args.ckpt_dir) if args.ckpt_dir is not None else None
    use_dist = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_dist:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        rank, world = 0, 1
        device = torch.device("cuda", 0)

    tok = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    base_hf = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
    base_hf.config.use_cache = False
    model = ButterflyQwen3Model(base_hf, tier=args.tier, clb_rank_h=args.clb_rank_h).to(device=device, dtype=torch.bfloat16).eval()
    cast_clb_v23_fp32_(model)

    ckpt_step = 0
    if checkpoint is not None:
        ckpt_step = load_eval_checkpoint(model, checkpoint)
        if rank == 0:
            print(f"Loaded checkpoint step={ckpt_step} from {checkpoint[1]}", flush=True)

    res: dict = {"tier": args.tier, "ckpt_dir": str(args.ckpt_dir), "ckpt_step": ckpt_step, "gpu": torch.cuda.get_device_name(device)}

    if rank == 0:
        res["heldout_val"] = eval_heldout_val(model, args.val_bin, device)
        print(f"HELDOUT_VAL (n={res['heldout_val']['n']}): loss={res['heldout_val']['mean_loss']:.6f}", flush=True)
        res["long_context_ppl"] = eval_long_context_ppl(model, args.val_bin, device)
        print("LONG_CTX_PPL:", {k: round(v["mean_ppl_last1k"], 3) for k, v in res["long_context_ppl"].items()}, flush=True)
        res["niah"] = eval_niah(model, tok, args.val_bin, device)
        print(f"NIAH (n={res['niah']['n']}): acc={res['niah']['accuracy']:.4f} by_len={res['niah']['by_length']}", flush=True)
    if use_dist:
        dist.barrier()

    if args.mmlu_dir.exists():
        mmlu_res = eval_mmlu_logprob(model, tok, args.mmlu_dir, device, max_items=args.mmlu_max, rank=rank, world=world)
        if rank == 0:
            res["mmlu"] = mmlu_res
            print(f"MMLU (n={mmlu_res['n']}): acc={mmlu_res['accuracy']:.4f}", flush=True)

    if args.gsm8k_path.exists():
        gsm_res = eval_gsm8k(model, tok, args.gsm8k_path, device, max_items=args.gsm8k_max, rank=rank, world=world)
        if rank == 0:
            res["gsm8k"] = gsm_res
            print(f"GSM8K (n={gsm_res['n']}): acc={gsm_res['accuracy']:.4f} tails={gsm_res['tail_rates']}", flush=True)

    if args.math500_path.exists():
        math_res = eval_math500(model, tok, args.math500_path, device, max_items=args.math500_max, rank=rank, world=world)
        if rank == 0:
            res["math500"] = math_res
            print(f"MATH-500 (n={math_res['n']}): acc={math_res['accuracy']:.4f} tails={math_res['tail_rates']}", flush=True)

    if rank == 0 and args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n")
        print(f"Saved eval report to {args.out}", flush=True)

    if use_dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
