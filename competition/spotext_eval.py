#!/usr/bin/env python3
"""Standalone, token-free reproducible evaluation for Spotext 4B (White Circle Halo Competition).

Scores a public, 0-overlap evaluation slice (default: Baby MELD, 4,016 rows: 1,000 human + 3,016 AI,
hosted in `gitcommit90/spotext` at `eval/baby_meld_eval.jsonl`) and prints exact:
  - AUROC
  - TPR @ 1% FPR
  - FPR @ t (t = 0.5025)
  - FNR @ t (t = 0.5025)

Works on BOTH:
  1. Trained Spotext 4B models (e.g., `gitcommit90/spotext`), using the locked `val_v3` dual-signal
     probe (`l27l36-tok-3cls-probe-v8m-l23000.pt`), Repeat2 windowing (WIN=512, STRIDE=256), and
     Ramp-128 (max weight 0.25) readout at t = 0.5025.
  2. Untrained base models (e.g., `Qwen/Qwen3-4B-Instruct-2507`), automatically detected when no probe
     file is present in the model repo; scores using a seeded random 3-class token-classification head
     over the base backbone's Repeat2 hidden states across 3 seeds.

Zero extra pip dependencies beyond standard Halo (PyTorch, Transformers, NumPy, huggingface_hub).
Requires no API keys or HF tokens once the model and dataset repos are public.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForTokenClassification, AutoTokenizer

DEFAULT_PROBE_NAME = "l27l36-tok-3cls-probe-v8m-l23000.pt"
DEFAULT_EVAL_DATASET = "gitcommit90/spotext"
DEFAULT_EVAL_FILENAME = "eval/baby_meld_eval.jsonl"
WIN = 512
STRIDE = 256
RAMP_MAX_W = 0.25
RAMP_TOKENS = 128.0
THRESHOLD = 0.5025


def scoring_windows(n_tokens: int, win: int = WIN, stride: int = STRIDE) -> list[tuple[int, int]]:
    """Overlapping Repeat2 window spans covering [0, n_tokens)."""
    if n_tokens <= 0:
        return []
    if n_tokens <= win:
        return [(0, n_tokens)]
    spans: list[tuple[int, int]] = []
    start = 0
    while start + win < n_tokens:
        spans.append((start, start + win))
        start += stride
    spans.append((n_tokens - win, n_tokens))
    return spans


def ramp128_score(s_probe: float, s_tok: float, n_tokens: int, max_w: float = RAMP_MAX_W) -> float:
    if max_w <= 0.0:
        return float(s_probe)
    w = max_w * max(0.0, 1.0 - n_tokens / RAMP_TOKENS)
    return float((1.0 - w) * s_probe + w * s_tok)


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact AUROC via Mann-Whitney U with average tie ranks (pure NumPy, no sklearn required)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_y = y_true[order]
    ranks = np.empty(len(sorted_scores), dtype=np.float64)
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    rank_sum_pos = float(ranks[sorted_y == 1].sum())
    u_stat = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u_stat / (n_pos * n_neg)


def compute_metrics(labels: list[int], scores: list[float], threshold: float = THRESHOLD) -> dict[str, Any]:
    """Compute AUROC, TPR@1%FPR, FPR@t, FNR@t, and exact counts."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    h_scores = s[y == 0]
    a_scores = s[y == 1]
    n_h = len(h_scores)
    n_a = len(a_scores)

    auroc = compute_auroc(y, s)

    # Exact 1% FPR threshold: highest threshold keeping FP <= floor(0.01 * n_h)
    max_fp = int(np.floor(0.01 * n_h))
    h_sorted = np.sort(h_scores)[::-1]  # descending
    if max_fp <= 0:
        th_1pct = float(h_sorted[0]) + 1e-12
    elif max_fp >= n_h:
        th_1pct = float(h_sorted[-1]) - 1e-12
    else:
        # Strict > th_1pct gives at most max_fp human false positives
        th_1pct = float(h_sorted[max_fp])
    fp_1pct = int((h_scores > th_1pct).sum())
    tp_1pct = int((a_scores > th_1pct).sum())
    fn_1pct = int(n_a - tp_1pct)
    tpr_at_1pct_fpr = tp_1pct / max(n_a, 1)

    fp_t = int((h_scores >= threshold).sum())
    fn_t = int((a_scores < threshold).sum())
    fpr_t = fp_t / max(n_h, 1)
    fnr_t = fn_t / max(n_a, 1)

    return {
        "n_total": int(n_h + n_a),
        "n_human": int(n_h),
        "n_ai": int(n_a),
        "auroc": float(auroc),
        "auroc_pct": round(100.0 * float(auroc), 4),
        "tpr_at_1pct_fpr": float(tpr_at_1pct_fpr),
        "tpr_at_1pct_fpr_pct": round(100.0 * float(tpr_at_1pct_fpr), 4),
        "threshold_1pct_fpr": float(th_1pct),
        "fp_at_1pct_fpr": fp_1pct,
        "fn_at_1pct_fpr": fn_1pct,
        "threshold": float(threshold),
        "fpr_at_t": float(fpr_t),
        "fpr_at_t_pct": round(100.0 * float(fpr_t), 4),
        "fnr_at_t": float(fnr_t),
        "fnr_at_t_pct": round(100.0 * float(fnr_t), 4),
        "fp_at_t": fp_t,
        "fn_at_t": fn_t,
    }


def try_resolve_probe(model_path: str, probe_path: str | None) -> str | None:
    if probe_path:
        return probe_path
    p = Path(model_path)
    if p.is_dir():
        cand = p / DEFAULT_PROBE_NAME
        return str(cand) if cand.exists() else None
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=model_path, filename=DEFAULT_PROBE_NAME)
    except Exception:
        return None


def resolve_eval_file(eval_file: str | None, eval_dataset: str, eval_filename: str) -> str:
    if eval_file:
        return eval_file
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=eval_dataset, filename=eval_filename, repo_type="dataset")


def load_eval_docs(path: str, max_docs: int = 0) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            docs.append(json.loads(line))
            if max_docs > 0 and len(docs) >= max_docs:
                break
    return docs


def evaluate_model(
    model_path: str,
    docs: list[dict[str, Any]],
    seeds: list[int],
    probe_path: str | None = None,
    batch_size: int = 32,
    chunk_docs: int = 256,
    device_str: str = "cuda",
    threshold: float = THRESHOLD,
    ramp_max_w: float = RAMP_MAX_W,
) -> dict[str, Any]:
    """Evaluate either a trained Spotext model (with locked probe) or an untrained base Qwen3 model."""
    t_total0 = time.monotonic()
    device = torch.device(device_str)
    resolved_probe = try_resolve_probe(model_path, probe_path)
    is_trained = resolved_probe is not None

    t_load0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if is_trained:
        prb = torch.load(resolved_probe, map_location="cpu", weights_only=False)
        mu = prb["mu"].float().to(device)
        sd = prb["sd"].float().to(device)
        W_prb = prb["W"].float().to(device)
        b_prb = prb["b"].float().to(device)

        model = (
            AutoModelForTokenClassification.from_pretrained(model_path, dtype=torch.bfloat16)
            .to(device)
            .eval()
        )
        backbone = model.model
        W_head = model.score.weight.detach().float().to(device)
        b_head = model.score.bias.detach().float().to(device)
        init_std = float(getattr(model.config, "initializer_range", 0.02))
        pad_id = model.config.pad_token_id if model.config.pad_token_id is not None else tokenizer.eos_token_id
        D = int(model.config.hidden_size)
    else:
        # Untrained base model: load backbone once in BF16, then score with seeded random 3-class head
        backbone = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16).to(device).eval()
        init_std = float(getattr(backbone.config, "initializer_range", 0.02))
        pad_id = (
            backbone.config.pad_token_id
            if backbone.config.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        D = int(backbone.config.hidden_size)
        mu = sd = W_prb = b_prb = W_head = b_head = None
    t_load = time.monotonic() - t_load0

    # Pre-create random heads for base model (one per seed)
    seed_heads: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if not is_trained:
        for s in seeds:
            g = torch.Generator(device="cpu").manual_seed(s)
            w = (torch.randn((3, D), generator=g, dtype=torch.float32) * init_std).to(device)
            b = torch.zeros(3, dtype=torch.float32, device=device)
            seed_heads[s] = (w, b)

    # Forward pass over documents (Repeat2, WIN=512, STRIDE=256)
    hook_buf: dict[str, torch.Tensor] = {}

    def _hook(_mod, _inp, out):
        hook_buf["l27"] = out[0] if isinstance(out, tuple) else out

    handle = backbone.layers[26].register_forward_hook(_hook) if is_trained else None

    labels = [int(d["label"]) for d in docs]
    scores_by_seed: dict[int, list[float]] = {s: [] for s in seeds}
    tot_tokens = 0

    t_inf0 = time.monotonic()
    try:
        for c_start in range(0, len(docs), chunk_docs):
            c_items = docs[c_start : c_start + chunk_docs]
            enc = [tokenizer(d["text"], add_special_tokens=False)["input_ids"] for d in c_items]

            c_offsets = np.zeros(len(c_items) + 1, dtype=np.int64)
            for ci, ids in enumerate(enc):
                c_offsets[ci + 1] = c_offsets[ci] + len(ids)
            c_tot = int(c_offsets[-1])
            tot_tokens += c_tot

            n_layers = 2 if is_trained else 1
            c_h = torch.zeros((c_tot, n_layers, D), dtype=torch.bfloat16)
            c_cnt = np.zeros(c_tot, dtype=np.int16)

            jobs: list[tuple[int, int, list[int]]] = []
            for ci, ids in enumerate(enc):
                for s_idx, e_idx in scoring_windows(len(ids), WIN, STRIDE):
                    jobs.append((ci, s_idx, ids[s_idx:e_idx]))
            jobs.sort(key=lambda j: len(j[2]))

            with torch.no_grad():
                for i in range(0, len(jobs), batch_size):
                    batch = jobs[i : i + batch_size]
                    wlen = max(len(b[2]) for b in batch)
                    ids_t = torch.full((len(batch), 2 * wlen), pad_id, dtype=torch.long)
                    mask_t = torch.zeros((len(batch), 2 * wlen), dtype=torch.long)
                    for k, (_, _, w) in enumerate(batch):
                        n = len(w)
                        ids_t[k, : 2 * n] = torch.tensor(w + w, dtype=torch.long)
                        mask_t[k, : 2 * n] = 1
                    out_m = backbone(
                        input_ids=ids_t.to(device),
                        attention_mask=mask_t.to(device),
                    )
                    if is_trained:
                        sel = torch.stack([hook_buf["l27"], out_m.last_hidden_state], dim=2).cpu()
                    else:
                        sel = out_m.last_hidden_state.unsqueeze(2).cpu()

                    for k, (ci, s_idx, w) in enumerate(batch):
                        n = len(w)
                        st = int(c_offsets[ci]) + s_idx
                        en = st + n
                        seg = sel[k, n : 2 * n]
                        co = c_cnt[st:en]
                        if (co == 0).all():
                            c_h[st:en] = seg
                        else:
                            ct = torch.from_numpy(co).float().view(-1, 1, 1)
                            c_h[st:en] = (
                                (c_h[st:en].float() * ct + seg.float()) / (ct + 1.0)
                            ).to(torch.bfloat16)
                        c_cnt[st:en] += 1

                for ci in range(len(c_items)):
                    st, en = int(c_offsets[ci]), int(c_offsets[ci + 1])
                    ln = en - st
                    if ln == 0:
                        for s in seeds:
                            scores_by_seed[s].append(0.0)
                        continue

                    hd = c_h[st:en].to(device).float()
                    if is_trained:
                        h27_d, h36_d = hd[:, 0, :], hd[:, 1, :]
                        lg = h36_d @ W_head.T + b_head
                        lp = F.log_softmax(lg, dim=-1)
                        pr = lp.exp()
                        lab = pr.argmax(-1)
                        lp_mean = lp.mean(0)
                        lp_max = lp.max(0).values
                        pr_mean = pr.mean(0)
                        frac_t = torch.tensor(
                            [(lab == c).float().mean().item() for c in range(3)],
                            device=device,
                        )
                        m27 = h27_d.mean(0)
                        s27 = h27_d.std(0, unbiased=False) if ln > 1 else torch.zeros(D, device=device)
                        m36 = h36_d.mean(0)
                        s36 = h36_d.std(0, unbiased=False) if ln > 1 else torch.zeros(D, device=device)

                        feat = torch.cat([m27, s27, m36, s36, lp_mean, lp_max, pr_mean, frac_t], dim=0)
                        w_std = float(min(max((ln - 5.0) / 15.0, 0.0), 1.0))
                        fs = (feat - mu) / sd
                        fs[D : 2 * D] *= w_std
                        fs[3 * D : 4 * D] *= w_std

                        p_prb = F.softmax(W_prb @ fs + b_prb, dim=-1).cpu().tolist()
                        s_prb = float(p_prb[1] + 0.5 * p_prb[2])
                        pm_list = pr_mean.cpu().tolist()
                        s_tok = float(pm_list[1] + 0.5 * pm_list[2])
                        sc = ramp128_score(s_prb, s_tok, ln, max_w=ramp_max_w)
                        for s in seeds:
                            scores_by_seed[s].append(sc)
                    else:
                        h36_d = hd[:, 0, :]
                        for s in seeds:
                            w_s, b_s = seed_heads[s]
                            pr = F.softmax(h36_d @ w_s.T + b_s, dim=-1)
                            pm = pr.mean(0)
                            sc = float((pm[1] + 0.5 * pm[2]).item())
                            scores_by_seed[s].append(sc)
            del c_h, c_cnt
    finally:
        if handle is not None:
            handle.remove()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf = time.monotonic() - t_inf0
    t_total = time.monotonic() - t_total0

    per_seed: dict[str, dict[str, Any]] = {}
    for s in seeds:
        per_seed[str(s)] = compute_metrics(labels, scores_by_seed[s], threshold=threshold)

    aurocs = [per_seed[str(s)]["auroc_pct"] for s in seeds]
    tprs = [per_seed[str(s)]["tpr_at_1pct_fpr_pct"] for s in seeds]
    fprs = [per_seed[str(s)]["fpr_at_t_pct"] for s in seeds]
    fnrs = [per_seed[str(s)]["fnr_at_t_pct"] for s in seeds]

    summary = {
        "model": model_path,
        "mode": "spotext_probe_bf16" if is_trained else "base_random_head_bf16",
        "probe": os.path.basename(resolved_probe) if resolved_probe else None,
        "seeds": seeds,
        "n_docs": len(docs),
        "total_tokens": tot_tokens,
        "load_seconds": round(t_load, 2),
        "inference_seconds": round(t_inf, 2),
        "total_seconds": round(t_total, 2),
        "total_minutes": round(t_total / 60.0, 2),
        "mean_auroc_pct": round(float(np.mean(aurocs)), 4),
        "std_auroc_pct": round(float(np.std(aurocs)), 4),
        "mean_tpr_at_1pct_fpr_pct": round(float(np.mean(tprs)), 4),
        "std_tpr_at_1pct_fpr_pct": round(float(np.std(tprs)), 4),
        "mean_fpr_at_t_pct": round(float(np.mean(fprs)), 4),
        "mean_fnr_at_t_pct": round(float(np.mean(fnrs)), 4),
        "per_seed": per_seed,
    }

    del backbone
    if is_trained:
        del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return summary


def print_summary(res: dict[str, Any]) -> None:
    print(f"\n=== {res['model']} ({res['mode']}) ===")
    print(
        f"Docs: {res['n_docs']:,} | Tokens: {res['total_tokens']:,} | "
        f"Load: {res['load_seconds']:.1f}s | Inf: {res['inference_seconds']:.1f}s | "
        f"Total: {res['total_seconds']:.1f}s ({res['total_minutes']:.2f} min)"
    )
    print(
        f"Mean across seeds {res['seeds']}: "
        f"AUROC={res['mean_auroc_pct']:.4f}% (±{res['std_auroc_pct']:.4f}) | "
        f"TPR@1%FPR={res['mean_tpr_at_1pct_fpr_pct']:.4f}% (±{res['std_tpr_at_1pct_fpr_pct']:.4f}) | "
        f"FPR@t={res['mean_fpr_at_t_pct']:.4f}% | FNR@t={res['mean_fnr_at_t_pct']:.4f}%"
    )
    for s in res["seeds"]:
        m = res["per_seed"][str(s)]
        print(
            f"  seed={s}: AUROC={m['auroc_pct']:.4f}% | TPR@1%FPR={m['tpr_at_1pct_fpr_pct']:.4f}% "
            f"(FN={m['fn_at_1pct_fpr']}/{m['n_ai']}) | "
            f"FPR@t={m['fpr_at_t_pct']:.4f}% ({m['fp_at_t']}/{m['n_human']}) | "
            f"FNR@t={m['fnr_at_t_pct']:.4f}% ({m['fn_at_t']}/{m['n_ai']})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Spotext 4B v8m Reproducible Halo Competition Evaluator")
    parser.add_argument("--model", required=True, help="Trained model HF repo ID or local path (e.g. gitcommit90/spotext)")
    parser.add_argument("--base", "--base-model", dest="base_model", default=None, help="Optional base model to evaluate in the same run (e.g. Qwen/Qwen3-4B-Instruct-2507)")
    parser.add_argument("--probe-path", default=None, help="Optional explicit path to .pt probe")
    parser.add_argument("--panel", "--eval-dataset", dest="eval_dataset", default=DEFAULT_EVAL_DATASET, help="Public HF dataset repo ID")
    parser.add_argument("--split", default="eval_public", help="Named eval split inside HF dataset repo (default: eval_public -> eval/baby_meld_eval.jsonl)")
    parser.add_argument("--eval-filename", default=None, help="Explicit eval JSONL filename inside HF dataset repo (overrides --split)")
    parser.add_argument("--eval-file", default=None, help="Optional local eval JSONL path (overrides HF download)")
    parser.add_argument("--seeds", default="17,29,43", help="Comma-separated random seeds (default: 17,29,43)")
    parser.add_argument("--batch-size", type=int, default=32, help="Window batch size")
    parser.add_argument("--chunk-docs", type=int, default=256, help="Documents per chunk")
    parser.add_argument("--max-docs", type=int, default=0, help="Optional doc cap for quick smoke test (0 = all)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="Operating threshold (default: 0.5025)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-json", default=None, help="Optional path to save JSON results")
    args = parser.parse_args()

    split_map = {"eval_public": DEFAULT_EVAL_FILENAME}
    eval_filename = args.eval_filename or split_map.get(args.split, args.split)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    eval_path = resolve_eval_file(args.eval_file, args.eval_dataset, eval_filename)
    docs = load_eval_docs(eval_path, max_docs=args.max_docs)

    t0 = time.monotonic()
    report: dict[str, Any] = {
        "eval_source": args.eval_file or f"{args.eval_dataset}/{args.eval_filename}",
        "n_docs": len(docs),
        "threshold": args.threshold,
        "seeds": seeds,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }

    if args.base_model:
        base_res = evaluate_model(
            model_path=args.base_model,
            docs=docs,
            seeds=seeds,
            probe_path=None,
            batch_size=args.batch_size,
            chunk_docs=args.chunk_docs,
            device_str=args.device,
            threshold=args.threshold,
        )
        print_summary(base_res)
        report["baseline"] = base_res

    model_res = evaluate_model(
        model_path=args.model,
        docs=docs,
        seeds=seeds,
        probe_path=args.probe_path,
        batch_size=args.batch_size,
        chunk_docs=args.chunk_docs,
        device_str=args.device,
        threshold=args.threshold,
    )
    print_summary(model_res)
    report["candidate"] = model_res
    report["wall_seconds"] = round(time.monotonic() - t0, 2)
    report["wall_minutes"] = round(report["wall_seconds"] / 60.0, 2)

    print(f"\nEVAL_RESULT {json.dumps(report, sort_keys=True)}")

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
