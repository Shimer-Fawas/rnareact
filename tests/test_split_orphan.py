"""Splits must never let a family span parts.

Bahai et al. showed every published method drops to a median INF-nwc near zero
once homology is absent, and CASP16 found improvement over the best template
was not significant. A split that leaks a homolog measures recall of that
homolog and reports it as generalisation.
"""
from pathlib import Path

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


class TestFamiliesMergeAcrossAStructuresChains:
    """A structure cannot be split, so its chains' families must be one group.

    The clustering runs per chain; dict(zip(source, family)) kept only the last
    chain's family, so a structure with chain A in a train family and chain B in
    a test family sat on both sides of the split.
    """

    def test_a_structures_chains_share_one_family(self):
        pd = pytest.importorskip("pandas")
        from rnareact.data.split_orphan import merge_families_by_structure
        clusters = pd.DataFrame({
            "source": ["X", "X", "Y", "Z"],
            "family": ["F1", "F2", "F2", "F9"],
        })
        fam = merge_families_by_structure(clusters)
        assert fam["X"] == fam["Y"], "X and Y both touch F2: one group"
        assert fam["Z"] != fam["X"]

    def test_the_merge_is_transitive(self):
        pd = pytest.importorskip("pandas")
        from rnareact.data.split_orphan import merge_families_by_structure
        clusters = pd.DataFrame({
            "source": ["X", "X", "Y", "Y", "W", "W"],
            "family": ["F1", "F2", "F2", "F3", "F3", "F4"],
        })
        fam = merge_families_by_structure(clusters)
        assert fam["X"] == fam["Y"] == fam["W"]

    def test_every_structure_gets_exactly_one_family(self):
        pd = pytest.importorskip("pandas")
        from rnareact.data.split_orphan import merge_families_by_structure
        clusters = pd.DataFrame({
            "source": ["A", "A", "A", "B"],
            "family": ["F1", "F1", "F2", "F3"],
        })
        fam = merge_families_by_structure(clusters)
        assert set(fam) == {"A", "B"}
        assert isinstance(fam["A"], str)

    def test_the_merged_name_does_not_depend_on_row_order(self):
        pd = pytest.importorskip("pandas")
        from rnareact.data.split_orphan import merge_families_by_structure
        rows = [("X", "F2"), ("X", "F1"), ("Y", "F1")]
        a = merge_families_by_structure(
            pd.DataFrame(rows, columns=["source", "family"]))
        b = merge_families_by_structure(
            pd.DataFrame(list(reversed(rows)), columns=["source", "family"]))
        assert a == b


class TestClusteringMonotonicity:
    """Loosening the identity threshold can only merge, never split."""

    def _check(self, assignments, **kw):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from cluster_matches import check_monotone
        return check_monotone(assignments, **kw)

    def test_a_monotone_run_is_accepted(self):
        self._check({0.95: {"a": "a", "b": "b"}, 0.90: {"a": "a", "b": "a"}})

    def test_a_rising_family_count_is_refused(self):
        with pytest.raises(SystemExit, match="non-monotone"):
            self._check({0.95: {"a": "a", "b": "a"},
                         0.80: {"a": "a", "b": "b"}})

    def test_the_override_writes_anyway(self):
        self._check({0.95: {"a": "a", "b": "a"}, 0.80: {"a": "a", "b": "b"}},
                    strict=False)
