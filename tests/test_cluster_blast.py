"""Clustering that catches what cd-hit missed.

84 of 148 leaked chains were same-length, fully identical matches that cd-hit
at 90% put in separate families; 42 more were short chains contained in a
longer training chain, which cd-hit declines to cluster by its own definition.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from cluster_blast import Union, cluster  # noqa: E402


class TestUnionFind:
    def test_the_representative_is_the_smallest_label(self):
        u = Union()
        u.union("b", "a")
        assert u.find("b") == "a"

    def test_merges_are_transitive(self):
        u = Union()
        u.union("a", "b")
        u.union("b", "c")
        assert u.find("a") == u.find("c") == "a"

    def test_order_does_not_change_the_grouping(self):
        first, second = Union(), Union()
        for a, b in (("c", "b"), ("b", "a")):
            first.union(a, b)
        for a, b in (("b", "a"), ("c", "b")):
            second.union(a, b)
        assert first.groups() == second.groups()


class TestBlastClustering:
    def _blast_available(self):
        import shutil
        return all(shutil.which(e) for e in ("makeblastdb", "blastn"))

    def test_identical_chains_land_in_one_family(self):
        if not self._blast_available():
            pytest.skip("blast is not installed")
        seq = "ACGUACGGAUCGAUCGGAUC"
        groups = cluster({"1AAA_A": seq, "2BBB_B": seq, "3CCC_C": "G" * 40},
                         0.90)
        assert groups["1AAA_A"] == groups["2BBB_B"]
        assert groups["3CCC_C"] != groups["1AAA_A"]

    def test_a_contained_chain_joins_its_container(self):
        """The 42 containment cases: a short chain wholly inside a longer one
        is leaked whichever sequence is longer, so either direction links."""
        if not self._blast_available():
            pytest.skip("blast is not installed")
        short = "ACGGAUCGAUCGGAUCAUCG"
        groups = cluster({"1AAA_A": short,
                          "2BBB_B": "GGGGCCCCAAAA" + short + "UUUUGGGGCCCC"},
                         0.90)
        assert groups["1AAA_A"] == groups["2BBB_B"]

    def test_unrelated_chains_stay_apart(self):
        if not self._blast_available():
            pytest.skip("blast is not installed")
        groups = cluster({"1AAA_A": "ACGUACGUACGUACGUACGU",
                          "2BBB_B": "GGCCGGCCGGCCGGCCGGCC"}, 0.90)
        assert groups["1AAA_A"] != groups["2BBB_B"]
