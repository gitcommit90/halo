"""Span-to-token labels, windowing and the repeated-window row layout used by token classification."""

import pytest

from halo.data.token_spans import (
    IGNORE_INDEX,
    repeated_row,
    resolve_span_label,
    scoring_windows,
    token_labels,
    window_bounds,
)

pytestmark = pytest.mark.cpu
LABELS = {"human": 0, "ai": 1, "ai_assisted": 2}


def test_token_takes_label_of_span_holding_its_midpoint():
    offsets = [(0, 5), (5, 11), (11, 17), (17, 23)]
    spans = [[0, 11, "human"], [11, 23, 1]]
    assert token_labels(offsets, spans, LABELS) == [0, 0, 1, 1]


def test_token_straddling_a_boundary_follows_its_midpoint():
    assert token_labels([(8, 14)], [[0, 10, 0], [10, 20, 2]], LABELS) == [2]
    assert token_labels([(6, 12)], [[0, 10, 0], [10, 20, 2]], LABELS) == [0]


def test_uncovered_tokens_are_ignored_and_spans_may_be_unordered():
    offsets = [(0, 3), (3, 6), (6, 9)]
    assert token_labels(offsets, [[6, 9, "ai"], [0, 3, "human"]], LABELS) == [0, IGNORE_INDEX, 1]


def test_zero_width_offsets_use_their_start():
    assert token_labels([(4, 4)], [[0, 5, "ai"]], LABELS) == [1]


def test_overlapping_spans_and_unknown_labels_are_refused():
    with pytest.raises(ValueError, match="overlap"):
        token_labels([(0, 1)], [[0, 5, 0], [3, 8, 1]], LABELS)
    with pytest.raises(ValueError, match="not one of"):
        resolve_span_label("robot", LABELS)
    with pytest.raises(ValueError, match="outside"):
        resolve_span_label(3, LABELS)
    assert resolve_span_label("2", LABELS) == 2


def test_windows_cover_every_token_once_except_a_widened_tail():
    assert window_bounds(0, 512, 16) == []
    assert window_bounds(100, 512, 16) == [(0, 100)]
    assert window_bounds(1024, 512, 16) == [(0, 512), (512, 1024)]
    assert window_bounds(1100, 512, 16) == [(0, 512), (512, 1024), (1024, 1100)]
    # A 6-token tail is widened backwards to a full window ending at the document end.
    assert window_bounds(1030, 512, 16) == [(0, 512), (512, 1024), (518, 1030)]
    covered = set()
    for s, e in window_bounds(1030, 512, 16):
        covered |= set(range(s, e))
    assert covered == set(range(1030))


def test_scoring_windows_overlap_and_anchor_to_the_end():
    assert scoring_windows(300, 512, 256) == [(0, 300)]
    assert scoring_windows(1000, 512, 256) == [(0, 512), (256, 768), (488, 1000)]


def test_repeated_row_supervises_only_the_second_copy():
    row = repeated_row([7, 8, 9], [0, 1, 2], repeat=True)
    assert row["input_ids"] == [7, 8, 9, 7, 8, 9]
    assert row["attention_mask"] == [1] * 6
    assert row["labels"] == [IGNORE_INDEX] * 3 + [0, 1, 2]
    plain = repeated_row([7, 8], [1, 1], repeat=False)
    assert plain == {"input_ids": [7, 8], "attention_mask": [1, 1], "labels": [1, 1]}
    assert "labels" not in repeated_row([7], None, repeat=True)
