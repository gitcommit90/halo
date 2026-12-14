# Copyright 2024 White Circle
#
# Licensed under the Halo License (the "License"): the Apache License, Version 2.0
# (a copy is provided in APACHE-2.0.txt), as modified by, and subject to, the
# Supplemental Terms in the LICENSE file at the root of this repository.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Token classification trainer: per-token cross-entropy over ``AutoModelForTokenClassification`` logits, in fp32,
with optional class weights. Rows are pre-tokenized by ``scripts/training/token_classification.py``.

Data parallel (FSDP2/DDP) only: the training script refuses TP, EP, CP and PP."""

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase, Trainer
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_pt_utils import nested_detach
from transformers.trainer_utils import EvalPrediction

from halo.configs.token_classification import TokenClassificationConfig
from halo.data.token_spans import IGNORE_INDEX
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.peft_setup import peft_bf16_autocast, prepare_policy_model
from halo.trainers.distributed_trainer import DistributedTrainerMixin

logger = logging.getLogger(__name__)


class TokenClassificationCollator:
    """Right-pads ``input_ids`` with the pad id, ``attention_mask`` with 0 and ``labels`` with the ignore index."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        width = max(len(r["input_ids"]) for r in rows)
        ids = torch.full((len(rows), width), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        labels = torch.full((len(rows), width), IGNORE_INDEX, dtype=torch.long)
        for k, r in enumerate(rows):
            n = len(r["input_ids"])
            ids[k, :n] = torch.as_tensor(r["input_ids"])
            mask[k, :n] = torch.as_tensor(r["attention_mask"])
            if "labels" in r:
                labels[k, :n] = torch.as_tensor(r["labels"])
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


class TokenClassificationTrainer(DistributedTrainerMixin, Trainer):
    _tag_names = ["halo", "token-classification"]

    PP_REFUSAL = "the per-token head and its fp32 loss are not split into pipeline stages"
    LOSS_IS_OWN_MEAN = True

    def __init__(
        self,
        model: PreTrainedModel | nn.Module | None = None,
        args: TokenClassificationConfig | None = None,
        train_dataset: Dataset | None = None,
        eval_dataset: Dataset | None = None,
        processing_class: PreTrainedTokenizerBase | None = None,
        callbacks: list[TrainerCallback] | None = None,
        peft_config: dict | None = None,
        compute_metrics: Callable[[EvalPrediction], dict] | None = None,
        parallelism_config: ParallelismConfig = None,
        save_sharded_ep: bool = False,
        dataset_presharded: bool = False,
        **kwargs,
    ):
        dist_kwargs = self._init_distributed_config(
            kwargs,
            training_args=args,
            parallelism_config=parallelism_config,
            save_sharded_ep=save_sharded_ep,
            dataset_presharded=dataset_presharded,
            model=model,
            peft_config=peft_config,
        )
        model = dist_kwargs.pop("model")
        peft_config = dist_kwargs.pop("peft_config")
        model, self._peft_has_been_casted_to_bf16 = prepare_policy_model(
            model, peft_config, args, disable_dropout=args.disable_dropout, merge_existing=False
        )
        if processing_class is None or processing_class.pad_token_id is None:
            raise ValueError("TokenClassificationTrainer needs a tokenizer with a pad token.")
        self.num_labels = len(args.label_names)
        weights = args.class_weights
        self._class_weights = torch.tensor(weights, dtype=torch.float32) if weights is not None else None
        self._doc_aux_weight = float(args.doc_aux_loss_weight)
        self._doc_aux_buf: dict[str, torch.Tensor] = {}
        self._doc_aux_handles: list[Any] = []
        if self._doc_aux_weight > 0.0:
            self._attach_doc_aux_head(model, args.doc_aux_layer_idx)
        super().__init__(
            model=model,
            args=args,
            data_collator=TokenClassificationCollator(processing_class.pad_token_id),
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            compute_metrics=compute_metrics or self._default_compute_metrics,
            callbacks=callbacks,
            **dist_kwargs,
        )
        self.model.add_model_tags(self._tag_names)
        self._configure_distributed_modes()

    def _token_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Mean fp32 cross-entropy over supervised tokens; a batch with none contributes a zero that keeps the graph."""
        weight = self._class_weights.to(logits.device) if self._class_weights is not None else None
        flat_logits = logits.float().reshape(-1, logits.size(-1))
        flat_labels = labels.reshape(-1)
        if not (flat_labels != IGNORE_INDEX).any():
            return flat_logits.sum() * 0.0
        return nn.functional.cross_entropy(flat_logits, flat_labels, weight=weight, ignore_index=IGNORE_INDEX)

    def _find_backbone(self, model: nn.Module) -> nn.Module:
        """Unwrap PEFT / TokenClassification wrappers to reach the transformer backbone with ``layers`` and ``norm``."""
        cur = model
        for _ in range(6):
            if hasattr(cur, "layers") and hasattr(cur, "norm"):
                return cur
            if hasattr(cur, "base_model") and cur.base_model is not cur:
                cur = cur.base_model
            elif hasattr(cur, "model") and cur.model is not cur:
                cur = cur.model
            else:
                break
        raise AttributeError(f"Could not locate transformer backbone with .layers and .norm inside {type(model).__name__}")

    def _attach_doc_aux_head(self, model: nn.Module, layer_idx: int) -> None:
        backbone = self._find_backbone(model)
        layers = backbone.layers
        if not 0 <= layer_idx < len(layers):
            raise ValueError(f"doc_aux_layer_idx={layer_idx} out of range for {len(layers)} layers.")
        hidden_size = int(getattr(model.config, "hidden_size"))
        head = nn.Linear(4 * hidden_size, self.num_labels, dtype=torch.float32)
        nn.init.normal_(head.weight, std=0.02)
        nn.init.zeros_(head.bias)
        model.doc_aux_head = head

        def _mid_hook(_mod, _inp, out):
            self._doc_aux_buf["mid"] = out[0] if isinstance(out, tuple) else out

        def _last_hook(_mod, _inp, out):
            self._doc_aux_buf["last"] = out[0] if isinstance(out, tuple) else out

        self._doc_aux_handles.append(layers[layer_idx].register_forward_hook(_mid_hook))
        self._doc_aux_handles.append(backbone.norm.register_forward_hook(_last_hook))

    def _doc_aux_loss(self, model: nn.Module, labels: torch.Tensor) -> torch.Tensor:
        h_mid = self._doc_aux_buf.pop("mid", None)
        h_last = self._doc_aux_buf.pop("last", None)
        if h_mid is None or h_last is None:
            return labels.new_zeros((), dtype=torch.float32)
        feats, targets = [], []
        for k in range(labels.size(0)):
            valid = labels[k] != IGNORE_INDEX
            if not valid.any():
                continue
            hm = h_mid[k, valid].float()
            hl = h_last[k, valid].float()
            ln = hm.size(0)
            w_std = min(max((ln - 5.0) / 15.0, 0.0), 1.0)
            m_mid = hm.mean(dim=0)
            s_mid = (hm.std(dim=0, unbiased=False) if ln > 1 else torch.zeros_like(m_mid)) * w_std
            m_last = hl.mean(dim=0)
            s_last = (hl.std(dim=0, unbiased=False) if ln > 1 else torch.zeros_like(m_last)) * w_std
            feats.append(torch.cat([m_mid, s_mid, m_last, s_last], dim=0))
            targets.append(torch.bincount(labels[k, valid], minlength=self.num_labels).argmax())
        if not feats:
            return (h_mid.sum() + h_last.sum()).float() * 0.0
        x = torch.stack(feats, dim=0)
        x = nn.functional.layer_norm(x, (x.size(-1),))
        head = model.module.doc_aux_head if hasattr(model, "module") else model.doc_aux_head
        doc_logits = head(x.to(head.weight.dtype)).float()
        doc_targets = torch.stack(targets, dim=0).to(doc_logits.device)
        weight = self._class_weights.to(doc_logits.device) if self._class_weights is not None else None
        return nn.functional.cross_entropy(doc_logits, doc_targets, weight=weight)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        self._doc_aux_buf.clear()
        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            logits = model(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], return_dict=True
            ).logits
            loss = self._token_loss(logits, inputs["labels"])
            if self._doc_aux_weight > 0.0:
                loss = loss + self._doc_aux_weight * self._doc_aux_loss(model, inputs["labels"])
        return (loss, {"logits": logits}) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss, outputs = self.compute_loss(model, inputs, return_outputs=True)
        if prediction_loss_only:
            return (loss, None, None)
        # Argmax on device keeps evaluation memory at one id per token instead of a logit row.
        return loss.detach(), nested_detach(outputs["logits"].argmax(-1)), inputs["labels"]

    def _default_compute_metrics(self, eval_pred: EvalPrediction) -> dict:
        preds, labels = eval_pred
        preds, labels = np.asarray(preds).reshape(-1), np.asarray(labels).reshape(-1)
        keep = labels != IGNORE_INDEX
        preds, labels = preds[keep], labels[keep]
        metrics = {"token_accuracy": float((preds == labels).mean()) if len(labels) else 0.0}
        for i, name in enumerate(self.args.label_names):
            true, pred = labels == i, preds == i
            tp = float((true & pred).sum())
            metrics[f"recall_{name}"] = tp / max(float(true.sum()), 1.0)
            metrics[f"precision_{name}"] = tp / max(float(pred.sum()), 1.0)
        return metrics
