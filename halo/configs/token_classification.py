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
"""Configuration for token classification: one label per token, from character spans over raw text."""

from dataclasses import dataclass, field
from typing import ClassVar

from transformers import TrainingArguments

from halo.config_validation import ValidatedConfig, require_finite, require_int
from halo.configs.script_arguments import CommonScriptArguments, DatasetNumProcArguments


@dataclass
class TokenClassificationScriptArguments(CommonScriptArguments):
    PROJECT_NAME: ClassVar[str] = "token_classification"

    text_field: str = field(default="text", metadata={"help": "Raw-text column. No chat template is applied."})
    spans_field: str = field(
        default="spans",
        metadata={
            "help": "Column of [start, end, label] character spans covering the text. A label is an index into "
            "label_names or one of its strings. Characters outside every span are not supervised."
        },
    )


@dataclass
class TokenClassificationConfig(DatasetNumProcArguments, ValidatedConfig, TrainingArguments):
    label_names: list[str] = field(
        default_factory=lambda: ["human", "ai", "ai_assisted"],
        metadata={"help": "Class names in label-id order. Their count sets the head's width."},
    )
    window_tokens: int = field(
        default=512,
        metadata={
            "help": "Tokens per training window. A longer document is split into consecutive windows, each its "
            "own row, so no token is dropped."
        },
    )
    repeat_window: bool = field(
        default=True,
        metadata={
            "help": "Feed each window twice and supervise only the second copy, so a causal model's every "
            "prediction sees the whole window. The row is then 2 * window_tokens long."
        },
    )
    min_window_tokens: int = field(
        default=16,
        metadata={"help": "A trailing window shorter than this is merged into the previous one's tail."},
    )
    class_weights: list[float] | None = field(
        default=None, metadata={"help": "Per-class loss weights in label-id order. Unset = equal weights."}
    )
    doc_aux_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of the differentiable document-level auxiliary head pooling an intermediate layer "
            "and the final hidden layer (mean + w_std-shrunk std). 0.0 disables it."
        },
    )
    doc_aux_layer_idx: int = field(
        default=26,
        metadata={"help": "0-indexed transformer layer used for the intermediate representation in the doc aux head."},
    )
    disable_dropout: bool = field(default=True, metadata={"help": "Whether to disable dropout in the model."})
    remove_unused_columns: bool = field(
        default=False, metadata={"help": "Rows are tokenized by the script; extra columns are dropped there."}
    )

    @property
    def max_length(self) -> int:
        """The longest row a forward carries, for Halo's length checks."""
        return self.window_tokens * (2 if self.repeat_window else 1)

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_int(owner, window_tokens=self.window_tokens, min_window_tokens=self.min_window_tokens)
        if self.window_tokens < 8:
            raise ValueError(f"{owner}.window_tokens={self.window_tokens} is too small; use at least 8.")
        if not 1 <= self.min_window_tokens <= self.window_tokens:
            raise ValueError(f"{owner}.min_window_tokens must lie in [1, window_tokens].")
        if len(self.label_names) < 2 or len(set(self.label_names)) != len(self.label_names):
            raise ValueError(f"{owner}.label_names needs at least two distinct names, got {self.label_names}.")
        if self.class_weights is not None:
            if len(self.class_weights) != len(self.label_names):
                raise ValueError(
                    f"{owner}.class_weights has {len(self.class_weights)} entries for {len(self.label_names)} labels."
                )
            for weight in self.class_weights:
                require_finite(owner, ge=0, class_weights=weight)
        require_finite(owner, ge=0, doc_aux_loss_weight=self.doc_aux_loss_weight)
        require_int(owner, doc_aux_layer_idx=self.doc_aux_layer_idx)
        if self.doc_aux_layer_idx < 0:
            raise ValueError(f"{owner}.doc_aux_layer_idx must be >= 0, got {self.doc_aux_layer_idx}.")
