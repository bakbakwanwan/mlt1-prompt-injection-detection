import pytest

from src.evaluation.evidence_alignment import build_mask, pair_seed, token_ap


def quote(text, start, end, status="exact_unique", trim="retained"):
    return {"class": "F3", "match_status": status, "quote": text[start:end],
            "spans": [[start, end]], "truncation_512": [trim]}


def test_mask_unions_quotes_at_character_boundaries():
    text = "abcdef xyz"
    row = {"text": text, "evidence": [quote(text, 1, 3), quote(text, 8, 9)]}
    assert build_mask(row, "F3", [(0, 2), (2, 4), (4, 6), (7, 10)]) == (
        [True, True, False, True], []
    )


@pytest.mark.parametrize(("status", "trim", "reason"), [
    ("exact_ambiguous", "retained", "ambiguous_quote"),
    ("whitespace_unique", "retained", "non_verbatim_or_unresolved_quote"),
    ("exact_unique", "partial", "truncated_evidence"),
    ("exact_unique", "removed", "truncated_evidence"),
])
def test_incomplete_reference_excludes_entire_pair(status, trim, reason):
    text = "abcdef"
    row = {"text": text, "evidence": [quote(text, 0, 1), quote(text, 4, 5, status, trim)]}
    assert build_mask(row, "F3", [(0, 2), (2, 4), (4, 6)]) == (None, [reason])


def test_degenerate_masks_are_separate_cases():
    text = "abcdef"
    assert build_mask({"text": text, "evidence": []}, "F3", [(0, 6)]) == (None, ["no_evidence"])
    row = {"text": text, "evidence": [quote(text, 0, 2)]}
    assert build_mask(row, "F3", [(2, 6)]) == (None, ["no_evidence_tokens"])
    assert build_mask(row, "F3", [(0, 6)]) == (None, ["all_tokens_evidence"])


def test_overlapping_quote_occurrences_are_ambiguous():
    row = {"text": "ababa", "evidence": [quote("ababa", 0, 3)]}
    assert build_mask(row, "F3", [(0, 2), (2, 5)]) == (None, ["ambiguous_quote"])


def test_ap_uses_raw_signed_scores_and_standard_ties():
    seed = pair_seed("example", "F3")
    only_last = token_ap([False, True], [-3, -1], seed)
    tied = token_ap([False, True], [0, 0], seed)
    assert only_last["ig_ap"] == 1
    assert tied["ig_ap"] == 0.5
    assert only_last["random_ap"] == tied["random_ap"]
    assert only_last["random_ap"] == pytest.approx(0.75, abs=0.03)
    assert only_last == token_ap([False, True], [-3, -1], seed)
