#!/usr/bin/env python
"""Token classification: one label per token from character spans over raw text, for span tagging such as
sentence-level detection of AI-generated or AI-edited writing.

Rows carry a raw ``text_field`` and a ``spans_field`` of ``[start, end, label]`` character spans. Each document is
tokenized without a chat template and cut into consecutive windows of ``window_tokens``; with ``repeat_window`` the
window is fed twice and only the second copy is supervised, so a causal model's every prediction sees the whole
window. Data parallel only (FSDP2 or DDP); TP, EP, CP and PP are refused."""

import logging
import os
import sys

from datasets import DatasetDict
from transformers import AutoModelForTokenClassification

from halo.config_validation import reject_unsupported_args
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.token_classification import TokenClassificationConfig, TokenClassificationScriptArguments
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.token_spans import IGNORE_INDEX, repeated_row, token_labels, window_bounds
from halo.entrypoints.data_setup import load_script_datasets
from halo.entrypoints.model_setup import load_model_and_tokenizer, log_model_info
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.training_args_overrides import uses_evaluation
from halo.trainers.token_classification import TokenClassificationTrainer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from epoch_end_save import EpochEndSave  # noqa: E402

logger = logging.getLogger(__name__)


def window_rows(
    batch: dict,
    *,
    tokenizer,
    text_field: str,
    spans_field: str,
    label_to_id: dict[str, int],
    window: int,
    min_window: int,
    repeat: bool,
) -> dict:
    """Batched map: one input document becomes one row per window. Windows with no supervised token are dropped."""
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for text, spans in zip(batch[text_field], batch[spans_field]):
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        labels = token_labels(enc["offset_mapping"], spans, label_to_id)
        for start, end in window_bounds(len(enc["input_ids"]), window, min_window):
            lab = labels[start:end]
            if all(x == IGNORE_INDEX for x in lab):
                continue
            row = repeated_row(enc["input_ids"][start:end], lab, repeat)
            for key in out:
                out[key].append(row[key])
    return out


def reject_model_parallel(parallelism_config) -> None:
    sizes = {
        "tensor_parallel_size": parallelism_config.tp_size,
        "expert_parallel_size": parallelism_config.ep_size,
        "context_parallel_size": parallelism_config.cp_size,
        "pipeline_parallel_size": parallelism_config.pp_size,
    }
    used = {k: v for k, v in sizes.items() if v and v > 1}
    if used:
        raise ValueError(f"Token classification runs data parallel only; remove {sorted(used)}.")


def main():
    args, config, model_config, dist_args = parse_script_args(
        TokenClassificationScriptArguments, TokenClassificationConfig, ModelArguments, ParallelismArguments
    )
    reject_unsupported_args("Token classification", text_only_model=args.text_only_model)
    context = init_training_script(
        args, config, model_config, dist_args, script_prefix="token_classification", trainer_cls=TokenClassificationTrainer
    )
    reject_model_parallel(context.parallelism_config)

    ds, dataset_presharded = load_script_datasets(args, context.parallelism_config)
    for column in (args.text_field, args.spans_field):
        if column not in ds["train"].column_names:
            raise ValueError(f"Token classification dataset has no '{column}' column ({ds['train'].column_names}).")

    label_to_id = {name: i for i, name in enumerate(config.label_names)}
    model, tokenizer = load_model_and_tokenizer(
        context,
        config,
        model_config,
        args,
        model_class=AutoModelForTokenClassification,
        model_config_overrides={
            "num_labels": len(label_to_id),
            "label2id": label_to_id,
            "id2label": {i: name for name, i in label_to_id.items()},
        },
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    peft_config = configure_adapter_training(args, model, model_config, "TOKEN_CLS")
    log_model_info(model, tokenizer)

    splits = ("train", "test") if uses_evaluation(config) and "test" in ds else ("train",)
    ds = coordinated_map(
        DatasetDict({split: ds[split] for split in splits}),
        window_rows,
        num_proc=resolve_map_num_proc(config.dataset_num_proc),
        batched=True,
        remove_columns=ds["train"].column_names,
        desc="Windowing token-classification rows",
        fn_kwargs={
            "tokenizer": tokenizer,
            "text_field": args.text_field,
            "spans_field": args.spans_field,
            "label_to_id": label_to_id,
            "window": config.window_tokens,
            "min_window": config.min_window_tokens,
            "repeat": config.repeat_window,
        },
        cache_key_extras={"label_names": list(config.label_names)},
    )
    if is_global_main_process():
        logger.info(f"Token classification windows: { {k: len(v) for k, v in ds.items()} }")
    barrier()

    callbacks = configure_balancing_and_build_callbacks(args, config, model, context)
    # Spotext v8: epoch-end saves on top of the recipe's step-based saves (see epoch_end_save.py).
    callbacks = [*(callbacks or []), EpochEndSave()]
    trainer = TokenClassificationTrainer(
        model=model,
        args=config,
        train_dataset=ds["train"],
        eval_dataset=ds.get("test"),
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=dataset_presharded),
    )
    run_trainer(trainer, context, method_name="Token classification")
    # The adapters and token head (or the full model) are the run's product: save them whatever save_strategy says.
    trainer.save_model(config.output_dir)
    if is_global_main_process():
        tokenizer.save_pretrained(config.output_dir)


if __name__ == "__main__":
    with_distributed_teardown(main)()
