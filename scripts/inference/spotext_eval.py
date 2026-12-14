"""Standalone BF16 Inference & Evaluation Entrypoint for Spotext 4B v5m.

Loads `Qwen3ForTokenClassification` (`halo-tok-4b-v5m`) and the `10,252`-dim
dual-signal 3-class linear probe (`l27l36-tok-3cls-probe-v5m-l23000.pt`), runs
Repeat2 windowing (WIN=512, STRIDE=256), and applies the locked Ramp-128
(max 0.25) readout at t = 0.5025.

Zero extra pip dependencies beyond standard Halo/PyTorch/Transformers.
Works with either a local directory or a public HuggingFace model repo ID.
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
from transformers import AutoModelForTokenClassification, AutoTokenizer

DEFAULT_PROBE_NAME = "l27l36-tok-3cls-probe-v5m-l23000.pt"
WIN = 512
STRIDE = 256
RAMP_MAX_W = 0.25
RAMP_TOKENS = 128.0
THRESHOLD = 0.5025
VERDICT_NAMES = {0: "human", 1: "ai", 2: "ai_assisted", 3: "mixed"}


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


def resolve_probe_path(model_path: str, probe_path: str | None) -> str:
    if probe_path:
        return probe_path
    local_candidate = Path(model_path) / DEFAULT_PROBE_NAME
    if local_candidate.exists():
        return str(local_candidate)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=model_path, filename=DEFAULT_PROBE_NAME)


def ramp128_score(s_probe: float, s_tok: float, n_tokens: int, max_w: float = RAMP_MAX_W) -> float:
    if max_w <= 0.0:
        return float(s_probe)
    w = max_w * max(0.0, 1.0 - n_tokens / RAMP_TOKENS)
    return float((1.0 - w) * s_probe + w * s_tok)


def verdict_of(score: float, frac: list[float], threshold: float = THRESHOLD) -> int:
    if score < threshold:
        return 0
    if frac[1] >= 0.80:
        return 1
    if frac[2] >= 0.80:
        return 2
    return 3


class SpotextV5mDetector:
    """Native BF16 Spotext 4B v5m detector (Repeat2 + L27/L36/TokLogit dual-signal probe)."""

    def __init__(
        self,
        model_path: str,
        probe_path: str | None = None,
        device: str = "cuda",
        win: int = WIN,
        stride: int = STRIDE,
        ramp_max_w: float = RAMP_MAX_W,
        threshold: float = THRESHOLD,
    ) -> None:
        self.device = torch.device(device)
        self.win = win
        self.stride = stride
        self.ramp_max_w = ramp_max_w
        self.threshold = threshold

        p_path = resolve_probe_path(model_path, probe_path)
        prb = torch.load(p_path, map_location="cpu", weights_only=False)
        self.mu = prb["mu"].float().to(self.device)
        self.sd = prb["sd"].float().to(self.device)
        self.W_prb = prb["W"].float().to(self.device)
        self.b_prb = prb["b"].float().to(self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = (
            AutoModelForTokenClassification.from_pretrained(model_path, dtype=torch.bfloat16)
            .to(self.device)
            .eval()
        )
        self.pad_id = (
            self.model.config.pad_token_id
            if self.model.config.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )
        self.D = int(self.model.config.hidden_size)
        self.W_head = self.model.score.weight.detach().float().to(self.device)
        self.b_head = self.model.score.bias.detach().float().to(self.device)

    def score_documents(
        self,
        docs: list[dict[str, Any]],
        batch_size: int = 32,
        chunk_docs: int = 256,
    ) -> list[dict[str, Any]]:
        """Score a list of {'id': str, 'text': str} dicts in BF16."""
        hook_buf: dict[str, torch.Tensor] = {}

        def _hook(_mod, _inp, out):
            hook_buf["l27"] = out[0] if isinstance(out, tuple) else out

        handle = self.model.model.layers[26].register_forward_hook(_hook)
        results: list[dict[str, Any]] = []
        D = self.D

        try:
            for c_start in range(0, len(docs), chunk_docs):
                c_items = docs[c_start : c_start + chunk_docs]
                enc = [self.tokenizer(d["text"], add_special_tokens=False)["input_ids"] for d in c_items]

                c_offsets = np.zeros(len(c_items) + 1, dtype=np.int64)
                for ci, ids in enumerate(enc):
                    c_offsets[ci + 1] = c_offsets[ci] + len(ids)
                c_tot = int(c_offsets[-1])
                c_h = torch.zeros((c_tot, 2, D), dtype=torch.bfloat16)
                c_cnt = np.zeros(c_tot, dtype=np.int16)

                jobs: list[tuple[int, int, list[int]]] = []
                for ci, ids in enumerate(enc):
                    for s, e in scoring_windows(len(ids), self.win, self.stride):
                        jobs.append((ci, s, ids[s:e]))
                jobs.sort(key=lambda j: len(j[2]))

                with torch.no_grad():
                    for i in range(0, len(jobs), batch_size):
                        batch = jobs[i : i + batch_size]
                        wlen = max(len(b[2]) for b in batch)
                        ids_t = torch.full((len(batch), 2 * wlen), self.pad_id, dtype=torch.long)
                        mask_t = torch.zeros((len(batch), 2 * wlen), dtype=torch.long)
                        for k, (_, _, w) in enumerate(batch):
                            n = len(w)
                            ids_t[k, : 2 * n] = torch.tensor(w + w, dtype=torch.long)
                            mask_t[k, : 2 * n] = 1
                        out_m = self.model.model(
                            input_ids=ids_t.to(self.device),
                            attention_mask=mask_t.to(self.device),
                        )
                        sel = torch.stack([hook_buf["l27"], out_m.last_hidden_state], dim=2).cpu()
                        for k, (ci, s, w) in enumerate(batch):
                            n = len(w)
                            st = int(c_offsets[ci]) + s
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

                    for ci, d in enumerate(c_items):
                        tid = d.get("id", str(c_start + ci))
                        st, en = int(c_offsets[ci]), int(c_offsets[ci + 1])
                        ln = en - st
                        if ln == 0:
                            results.append(
                                {
                                    "text_id": tid,
                                    "n_tokens": 0,
                                    "p_probe": [1.0, 0.0, 0.0],
                                    "s_probe": 0.0,
                                    "prob_mean": [1.0, 0.0, 0.0],
                                    "s_tok": 0.0,
                                    "score": 0.0,
                                    "frac": [1.0, 0.0, 0.0],
                                    "verdict": 0,
                                    "verdict_label": "human",
                                }
                            )
                            continue

                        hd = c_h[st:en].to(self.device).float()
                        h27_d, h36_d = hd[:, 0, :], hd[:, 1, :]
                        lg = h36_d @ self.W_head.T + self.b_head
                        lp = F.log_softmax(lg, dim=-1)
                        pr = lp.exp()
                        lab = pr.argmax(-1)
                        lp_mean = lp.mean(0)
                        lp_max = lp.max(0).values
                        pr_mean = pr.mean(0)
                        frac_t = torch.tensor(
                            [(lab == c).float().mean().item() for c in range(3)],
                            device=self.device,
                        )

                        m27 = h27_d.mean(0)
                        s27 = h27_d.std(0, unbiased=False) if ln > 1 else torch.zeros(D, device=self.device)
                        m36 = h36_d.mean(0)
                        s36 = h36_d.std(0, unbiased=False) if ln > 1 else torch.zeros(D, device=self.device)

                        feat = torch.cat([m27, s27, m36, s36, lp_mean, lp_max, pr_mean, frac_t], dim=0)
                        w_std = float(min(max((ln - 5.0) / 15.0, 0.0), 1.0))
                        fs = (feat - self.mu) / self.sd
                        fs[D : 2 * D] *= w_std
                        fs[3 * D : 4 * D] *= w_std

                        p_prb = F.softmax(self.W_prb @ fs + self.b_prb, dim=-1).cpu().tolist()
                        s_prb = float(p_prb[1] + 0.5 * p_prb[2])
                        pm_list = pr_mean.cpu().tolist()
                        s_tok = float(pm_list[1] + 0.5 * pm_list[2])
                        frac_list = frac_t.cpu().tolist()
                        sc = ramp128_score(s_prb, s_tok, ln, max_w=self.ramp_max_w)
                        vd = verdict_of(sc, frac_list, threshold=self.threshold)

                        results.append(
                            {
                                "text_id": tid,
                                "n_tokens": ln,
                                "p_probe": p_prb,
                                "s_probe": s_prb,
                                "prob_mean": pm_list,
                                "s_tok": s_tok,
                                "score": sc,
                                "frac": frac_list,
                                "verdict": vd,
                                "verdict_label": VERDICT_NAMES[vd],
                            }
                        )
                del c_h, c_cnt
        finally:
            handle.remove()

        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Spotext 4B v5m BF16 Inference & Evaluation")
    parser.add_argument("--model-path", required=True, help="Local checkpoint dir or HF repo ID")
    parser.add_argument("--probe-path", default=None, help="Optional explicit path to .pt probe")
    parser.add_argument("--input-jsonl", required=True, help="Input JSONL with {'id', 'text'} rows")
    parser.add_argument("--output-jsonl", required=True, help="Output JSONL path")
    parser.add_argument("--batch-size", type=int, default=32, help="Window batch size")
    parser.add_argument("--chunk-docs", type=int, default=256, help="Documents per chunk")
    parser.add_argument("--ramp-max-w", type=float, default=RAMP_MAX_W, help="Ramp-128 max weight (0.25 default)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="Operating threshold (0.5025 default)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.monotonic()
    detector = SpotextV5mDetector(
        model_path=args.model_path,
        probe_path=args.probe_path,
        device=args.device,
        ramp_max_w=args.ramp_max_w,
        threshold=args.threshold,
    )
    t_load = time.monotonic() - t0

    docs = [json.loads(line) for line in open(args.input_jsonl) if line.strip()]
    t_inf0 = time.monotonic()
    rows = detector.score_documents(docs, batch_size=args.batch_size, chunk_docs=args.chunk_docs)
    if detector.device.type == "cuda":
        torch.cuda.synchronize()
    t_inf = time.monotonic() - t_inf0

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    tot_toks = sum(r["n_tokens"] for r in rows)
    print(
        f"Scored {len(rows):,} docs ({tot_toks:,} tokens) in {t_inf:.2f}s "
        f"({len(rows)/max(t_inf, 1e-6):.2f} docs/s, {tot_toks/max(t_inf, 1e-6):,.0f} tok/s; load {t_load:.2f}s) -> {out_path}"
    )


if __name__ == "__main__":
    main()
