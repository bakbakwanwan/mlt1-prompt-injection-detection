from types import SimpleNamespace

import pytest
import torch

from src.evaluation.faithfulness import RATIOS, make_plan, predict_masks


def test_same_k_and_nested_controls_with_evidence_shortage():
    positions = list(range(1, 21))
    positive = [8, 2, 4, 6, 7]
    evidence = [1, 3, 5]
    plans = list(make_plan(positions, positive, evidence, seed=42, repeats=8))
    assert [p["ratio"] for p in plans] == list(RATIOS)
    assert [p["requested_k"] for p in plans] == [1, 2, 4, 6]
    assert [p["k"] for p in plans] == [1, 2, 3, 3]
    assert plans[-1]["shortage_reasons"] == ["positive_ig_shortage", "evidence_shortage"]
    for plan in plans:
        assert all(len(set(mask)) == plan["k"] for arm in plan["masks"].values() for mask in arm)
        assert plan["masks"]["ig"] == [positive[:plan["k"]]]
        assert set(plan["masks"]["evidence"][0]) <= set(evidence)
    for a, b in zip(plans, plans[1:]):
        for arm in a["masks"]:
            assert all(x == y[:len(x)] for x, y in zip(a["masks"][arm], b["masks"][arm]))
    assert plans == list(make_plan(positions, positive, evidence, seed=42, repeats=8))


def test_no_common_count_is_recorded():
    assert all(p["k"] == 0 and not p["masks"] and "positive_ig_shortage" in p["shortage_reasons"]
               for p in make_plan([1, 2], [], [1], seed=42, repeats=2))


def test_only_selected_input_ids_change_and_attention_is_preserved():
    class Dummy:
        def __call__(self, input_ids, attention_mask):
            assert torch.all(attention_mask == torch.tensor([1, 1, 1, 1, 0]))
            assert torch.all(input_ids[:, [0, 3, 4]] == torch.tensor([101, 102, 0]))
            z = (input_ids * attention_mask * torch.arange(5)).sum(1).float()
            return SimpleNamespace(logits=torch.stack([-z, z], dim=1))

    ids = torch.tensor([101, 20, 30, 102, 0])
    logits = predict_masks(Dummy(), ids, torch.tensor([1, 1, 1, 1, 0]),
                           [[], [1], [1], [2]], 103, 1, "cpu")
    assert logits == pytest.approx({(): 386, (1,): 469, (2,): 532})
    assert ids.tolist() == [101, 20, 30, 102, 0]
