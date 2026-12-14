# Token Classification

One label per token on `AutoModelForTokenClassification`, from character spans over raw text. Trainer `TokenClassificationTrainer` (`halo/trainers/token_classification.py`), script `scripts/training/token_classification.py`, span helpers `halo/data/token_spans.py`. Text-only. Use it to tag spans inside a document, such as which sentences of an essay were written or rewritten by an AI model.

Data parallel only (FSDP2 or DDP). The script refuses TP, EP, CP and PP.

## Dataset

A raw-text column (`text_field`, default `text`) and a spans column (`spans_field`, default `spans`) of `[start, end, label]` character spans, `end` exclusive. A label is an id into `label_names` or one of its names. Spans may come in any order and must not overlap. A token takes the label of the span that holds its character midpoint; a token outside every span is not supervised.

```jsonl
{"text": "I wrote this part. This part came from a model.", "spans": [[0, 19, "human"], [19, 47, "ai"]]}
```

No chat template is applied: the model reads the text as written, and the tokenizer's offsets map labels exactly.

## Windows and the repeated layout

Each document is tokenized once and cut into consecutive windows of `window_tokens`; each window is its own row, so no token is dropped. A trailing piece shorter than `min_window_tokens` is widened backwards to a full window ending at the document end.

With `repeat_window: true` (the default) a window is fed twice and only the second copy carries labels. A causal model's prediction at token *i* of the second copy has attended to the whole first copy, so every label sees the full window, as a bidirectional encoder would. Rows are then `2 * window_tokens` long, which `max_length` reports.

At inference, score overlapping windows (`scoring_windows` in `halo/data/token_spans.py`: stride half a window, the last anchored to the end), use the same repeated layout, read the second copy's logits, and average each token's logits over the windows that hold it.

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
dataset: data/ai-spans          # a save_to_disk DatasetDict with train and validation splits
label_names: [human, ai, ai_assisted]
window_tokens: 512
repeat_window: true
class_weights: [1.5, 1.0, 1.0]
per_device_train_batch_size: 16
learning_rate: 1.0e-04
gradient_checkpointing: true
use_peft: true
lora_task_type: TOKEN_CLS
lora_r: 32
lora_alpha: 64
```

The loss is the trainer's own per-token cross-entropy in fp32, averaged over supervised tokens, with optional `class_weights` in label-id order. Full recipe: `examples/token_classification/qwen3/tokcls-qwen3-4b-ai-spans.yaml`.

## Launch

```bash
halo launch token_classification examples/token_classification/qwen3/tokcls-qwen3-4b-ai-spans.yaml --nproc 1
```

## Testing a setup

```bash
python scripts/training/token_classification.py <config> --max_steps=5 --save_strategy=no --report_to=none
pytest tests/cpu/trainers/test_token_classification_spans.py -m cpu
```

## What to watch

| Signal | Reading |
|---|---|
| `token_accuracy` | Share of supervised tokens labelled correctly |
| `recall_<label>`, `precision_<label>` | Per class; for detection, watch `recall_human`, since a missed human token is a false flag |
