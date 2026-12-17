"""Splits must never let a family span parts.

Bahai et al. showed every published method drops to a median INF-nwc near zero
once homology is absent, and CASP16 found improvement over the best template
was not significant. A split that leaks a homolog measures recall of that
homolog and reports it as generalisation.
"""
import pandas as pd
import pytest

from rnareact.data.split_orphan import greedy_balance, non_canonical_by_structure


def test_non_canonical_counts_use_family_and_composition():
    pairs = pd.DataFrame([
        # Demoted canonicals: cis-WW with complementary bases.
        {"source": "A", "lw": "WWc", "i_base": "C", "j_base": "G"},
        {"source": "A", "lw": "WWc", "i_base": "G", "j_base": "U"},
        # Genuinely non-canonical.
        {"source": "A", "lw": "WWc", "i_base": "A", "j_base": "G"},
        {"source": "A", "lw": "WHt", "i_base": "C", "j_base": "G"},
        # Asserted canonical, and an unassigned contact.
        {"source": "B", "lw": "WCc", "i_base": "A", "j_base": "U"},
        {"source": "B", "lw": "XXX", "i_base": "C", "j_base": "G"},
    ])
    nc = non_canonical_by_structure(pairs)
    assert nc["A"] == 2
    assert nc["B"] == 0


class TestGreedyBalance:
    def test_every_family_lands_in_exactly_one_part(self):
        weights = {f"f{i}": i + 1 for i in range(20)}
        assign, _ = greedy_balance(weights, {"train": 0.7, "val": 0.15,
                                             "test": 0.15})
        assert set(assign) == set(weights)
        assert set(assign.values()) <= {"train", "val", "test"}

    def test_a_dominant_family_does_not_land_last(self):
        """RNase P holds most of the weight; placing it late skews everything."""
        weights = {"rnasep": 6000, **{f"small{i}": 20 for i in range(40)}}
        assign, running = greedy_balance(weights, {"train": 0.7, "val": 0.15,
                                                   "test": 0.15})
        assert assign["rnasep"] == "train", "the heaviest family goes first"
        assert running["train"] >= running["val"]
        assert running["train"] >= running["test"]

    def test_weights_are_roughly_respected_without_a_dominant_family(self):
        weights = {f"f{i}": 100 for i in range(30)}
        _, running = greedy_balance(weights, {"train": 0.7, "val": 0.15,
                                              "test": 0.15})
        total = sum(running.values())
        assert running["train"] / total == pytest.approx(0.70, abs=0.08)

    def test_empty_input_does_not_divide_by_zero(self):
        assign, running = greedy_balance({}, {"train": 0.8, "test": 0.2})
        assert assign == {}
        assert running == {"train": 0.0, "test": 0.0}
