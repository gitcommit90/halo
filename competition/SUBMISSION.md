# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Best-use tracks: `modal`, `baseten`, `nebius`, `openrouter`, `firecrawl`
- Team lead: `@gitcommit90`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Spotext 4B post-trains `Qwen/Qwen3-4B-Instruct-2507` using White Circle Halo's token-classification pipeline with a single concrete goal: meet or beat the commercial Pangram 4 detector (`arXiv:2607.27183`) across its published public benchmarks while remaining small enough to run privately in a browser tab (~2.6 GiB at 4-bit WebGPU) as a free tool for teachers. Training uses staged r32/α64 LoRA adapters merged in fp32 (0.50·stage-7 + 0.50·stage-8 ep2, 13,154 steps, 444.45M work tokens) paired with a multinomial logistic-regression document probe on L27+L36 hidden-state mean/std plus 12 token-logit statistics (`L2 = 3000`), Ramp-128 aggregation, and a fixed threshold `t = 0.5025`. Every training row is screened against all evaluation benchmarks using exact hash, 80-char prefix/midpoint, and word 8-gram decontamination.

## Result

Measured in native BF16 (`WIN=512`, `STRIDE=256`, Repeat2, Ramp-128 max `0.25`, `t = 0.5025`, locked `val_v3` probe sha256 `154f5a11...`, checkpoint sha256 `ea6000b2...`, seeds `17, 29, 43`, 3 repeats) on the 0-overlap `eval_public` Baby MELD slice (`4,016` rows: `1,000` human + `3,016` AI) and across Pangram 4's published public benchmark suite (Appendix Tables 18–29 and Full MELD):

- **Headline (`eval_public` Baby MELD, 4,016 rows, 3-seed mean):** **TPR @ 1% FPR** improves from **`3.7356%`** (±3.2380, base `Qwen/Qwen3-4B-Instruct-2507`) to **`99.9668%`** (±0.0000, Spotext 4B, `1/3,016` FN); **AUROC** **`52.1008%` → `99.9908%`**; **Human FPR @ `t`** **`20.1667%` → `0.0%`** (`0/1,000`); **AI FNR @ `t`** **`71.9054%` → `0.0332%`** (`1/3,016`).
- **T25–26 Full MELD (227,998 rows):** **99.995% TPR @ 1% FPR** (`11` FN vs Pangram 4's `21`), **99.9991% AUROC**, `5 / 7,862` (`0.0636%`) human FP @ `t`, `17 / 220,136` AI misses @ `t`.
- **T18 UChicago Standard / StealthGPT:** Full Standard **99.86% TPR@1%** (`99.99%` AUROC); StealthGPT Full **87.87% TPR@1%** (`99.15%` AUROC).
- **T19 UChicago Humans:** **100.0% accuracy** (`0 / 7,968` false positives).
- **T20 VUB:** **100.0% AI detection** (`40 / 40` caught; buckets `[39, 1, 0, 0, 0]`).
- **T21 GEDESub:** **100.0% human accuracy** (`0 / 95` FP incl. 40 AAEC); Overall **99.16% TPR@1%** (`0.9997` AUROC).
- **T23 Epoch:** **97.64% doc recall** (`580 / 594`), `3 / 495` human FP.
- **T24 DetectRL (72,548 rows):** Avg F1 **`94.07`**.
- **T27 Sem-Detect:** **`96.28%` TPR@1%**, **`0 / 610` human false positives**.
- **T28 Saha:** **`100.0%` human accuracy** (`0.00%` FP).

## How to reproduce

```bash
python competition/spotext_eval.py --model gitcommit90/spotext --base Qwen/Qwen3-4B-Instruct-2507 --panel gitcommit90/spotext --split eval_public --seeds 17,29,43
```

Runs on 1× H200 in ~6 minutes (verified end-to-end on local 1× GB10 in 66.1 min incl. first-time 7.0 GB base-model download) with public checkpoints/data only and no API tokens.

## What it builds on

- `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0)
- White Circle Halo 1.3.0
- Pangram 4 Technical Report (`arXiv:2607.27183`) benchmark protocols
- Public evaluation benchmarks: MELD, UChicago/NBER, VUB, GEDE/AAEC, Perkins, Epoch, DetectRL, Sem-Detect, Saha, OpAI-Bench

## Limits

- Very short adversarial text (`<50` words under StealthGPT, T18) and `<64`-token DetectRL snippets (T24) remain harder than standard-length prose.
- Perkins human controls (T22, `N=10`) flag `2/10` documents (`53.1%` 3-method mean), and Epoch (T23) clears `2/5` Vanchurin snippets.
- All reported numbers above are native BF16 GPU evaluations; 4-bit ONNX/WebGPU browser quantization parity is measured separately.

## Acknowledgment

- Rules read and accepted by: `@gitcommit90`, `2026-12-13`
