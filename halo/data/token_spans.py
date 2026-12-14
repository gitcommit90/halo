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
"""Character spans to token labels, windowing and the repeated-window layout. Pure functions with no torch import, so
the CPU tests and the inference script share them with training."""

from collections.abc import Sequence

IGNORE_INDEX = -100


def resolve_span_label(label, label_to_id: dict[str, int]) -> int:
    """A span label is an int id or one of the label names."""
    if isinstance(label, bool):
        raise ValueError(f"Span label {label!r} is a bool, not a class id or name.")
    if isinstance(label, int):
        if not 0 <= label < len(label_to_id):
            raise ValueError(f"Span label id {label} is outside [0, {len(label_to_id)}).")
        return label
    key = str(label)
    if key.lstrip("-").isdigit():
        return resolve_span_label(int(key), label_to_id)
    if key not in label_to_id:
        raise ValueError(f"Span label {label!r} is not one of {sorted(label_to_id)}.")
    return label_to_id[key]


def token_labels(offsets: Sequence[Sequence[int]], spans: Sequence[Sequence], label_to_id: dict[str, int]) -> list[int]:
    """Each token takes the label of the span holding its character midpoint; a token in no span is ignored.
    ``spans`` are ``[start, end, label]`` with ``end`` exclusive, and may come in any order."""
    resolved = sorted((int(s), int(e), resolve_span_label(lab, label_to_id)) for s, e, lab in spans)
    for (s0, e0, _), (s1, _, _) in zip(resolved, resolved[1:]):
        if s1 < e0:
            raise ValueError(f"Spans overlap: [{s0}, {e0}) and one starting at {s1}.")
    out, j = [], 0
    for start, end in offsets:
        mid = (start + end) / 2 if end > start else start
        while j < len(resolved) and resolved[j][1] <= mid:
            j += 1
        if j < len(resolved) and resolved[j][0] <= mid < resolved[j][1]:
            out.append(resolved[j][2])
        else:
            out.append(IGNORE_INDEX)
    return out


def window_bounds(n_tokens: int, window: int, min_window: int) -> list[tuple[int, int]]:
    """Consecutive ``[start, end)`` windows covering every token. A trailing piece shorter than ``min_window`` is
    widened backwards to a full window ending at the document end; the overlap is supervised twice."""
    if n_tokens == 0:
        return []
    bounds = [(s, min(s + window, n_tokens)) for s in range(0, n_tokens, window)]
    if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < min_window:
        bounds[-1] = (max(0, n_tokens - window), n_tokens)
    return bounds


def scoring_windows(n_tokens: int, window: int, stride: int) -> list[tuple[int, int]]:
    """Overlapping inference windows: stride ``stride``, the last anchored to the document end."""
    if n_tokens <= window:
        return [(0, n_tokens)] if n_tokens else []
    starts = list(range(0, n_tokens - window + 1, stride))
    if starts[-1] != n_tokens - window:
        starts.append(n_tokens - window)
    return [(s, s + window) for s in starts]


def repeated_row(ids: Sequence[int], labels: Sequence[int] | None, repeat: bool) -> dict:
    """The model row for one window: ``ids`` twice when ``repeat``, with labels only on the second copy."""
    ids = list(ids)
    if not repeat:
        row = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if labels is not None:
            row["labels"] = list(labels)
        return row
    row = {"input_ids": ids + ids, "attention_mask": [1] * (2 * len(ids))}
    if labels is not None:
        row["labels"] = [IGNORE_INDEX] * len(ids) + list(labels)
    return row
