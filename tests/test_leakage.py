"""Same-molecule families must be detected and merged.

Clustering at 95% sequence identity left eight entries of one group I intron
in eight 'families'. Held out one at a time they scored R^2 up to 0.994, which
is what a model does when the molecule is in training under another name.
"""
import pandas as pd
import pytest

from rnareact.eval.leakage import (leakage_summary, merge_same_molecule,
                                   overlap_report, residue_pair_sets)


def _table(rows):
    return pd.DataFrame(rows)


def _entry(family, pairs, distances=None, source=None):
    distances = distances or {p: 10.0 + i for i, p in enumerate(pairs)}
    return [{"family": family, "source": source or family,
             "rp": p, "distance": distances[p]} for p in pairs]


SHARED = [(10, 50), (12, 48), (14, 46), (16, 44), (18, 42)]
OTHER = [(100, 200), (102, 198), (104, 196), (106, 194), (108, 192)]


def test_identical_content_merges():
    t = _table(_entry("A", SHARED) + _entry("B", SHARED))
    groups = merge_same_molecule(t)
    assert groups["A"] == groups["B"]


def test_unrelated_content_does_not_merge():
    t = _table(_entry("A", SHARED) + _entry("B", OTHER))
    groups = merge_same_molecule(t)
    assert groups["A"] != groups["B"]


def test_merging_is_transitive():
    """A matches B over one fragment, B matches C over another; all are one."""
    mid = SHARED[2:] + OTHER[:2]
    t = _table(_entry("A", SHARED) + _entry("B", mid) + _entry("C", OTHER))
    groups = merge_same_molecule(t, jaccard=0.2)
    assert groups["A"] == groups["B"] == groups["C"]


def test_partial_overlap_below_threshold_stays_apart():
    t = _table(_entry("A", SHARED) + _entry("B", SHARED[:1] + OTHER[:4]))
    groups = merge_same_molecule(t, jaccard=0.5)
    assert groups["A"] != groups["B"]


def test_overlap_report_measures_distance_agreement():
    d1 = {p: 15.0 for p in SHARED}
    d2 = {p: 15.1 for p in SHARED}
    t = _table(_entry("A", SHARED, d1) + _entry("B", SHARED, d2))
    rep = overlap_report(t, min_shared=3)
    assert len(rep) == 1
    row = rep.iloc[0]
    assert row["shared"] == len(SHARED)
    assert row["jaccard"] == pytest.approx(1.0)
    assert row["median_abs_distance_diff"] == pytest.approx(0.1, abs=1e-6)


def test_summary_counts_families_against_molecules():
    t = _table(_entry("A", SHARED) + _entry("B", SHARED) + _entry("C", OTHER))
    s = leakage_summary(t)
    assert s["families"] == 3
    assert s["molecules"] == 2
    assert s["largest_group"] == 2


def test_residue_pair_sets_accepts_array_like_pairs():
    """Parquet returns the pair column as arrays, not tuples."""
    import numpy as np
    t = _table([{"family": "A", "source": "A", "rp": np.array([10, 50]),
                 "distance": 15.0}])
    assert residue_pair_sets(t) == {"A": {(10, 50)}}
