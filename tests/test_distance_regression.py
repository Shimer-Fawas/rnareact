"""The guards that decide whether a regression number means anything."""
import numpy as np
import pandas as pd
import pytest

from rnareact.eval.distance_regression import (
    aggregate_pairs, leave_one_group_out, motif_transferability,
    shuffled_control, variance_explained_by_motif)


def _rows(n_pairs=40, traces=3, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for p in range(n_pairs):
        dist = 10 + rng.normal(0, 2)
        for t in range(traces):
            out.append({
                "source": f"S{p // 10}", "chain": "A", "family": f"F{p // 10}",
                "atom_pair": "P-P", "probe": "shape", "i_resseq": p,
                "j_resseq": 100 + p, "i_base": "A", "j_base": "G",
                "distance": dist, "react_i": rng.random(),
                "react_j": rng.random(),
                "react_i_window": [rng.random(), rng.random()],
                "react_j_window": [rng.random(), rng.random()],
            })
    return pd.DataFrame(out)


def test_repeated_traces_collapse_to_one_row_per_pair_and_probe():
    reg = _rows(n_pairs=20, traces=4)
    agg = aggregate_pairs(reg)
    assert len(reg) == 80
    assert len(agg) == 20
    assert agg["n_traces"].eq(4).all()


def test_distance_is_unchanged_by_aggregation():
    reg = _rows(n_pairs=10, traces=3)
    agg = aggregate_pairs(reg)
    assert agg["distance"].between(reg["distance"].min(),
                                   reg["distance"].max()).all()


def test_variance_decomposition_bounds():
    t = pd.DataFrame({
        "atom_pair": ["P-P"] * 8,
        "motif": ["a"] * 4 + ["b"] * 4,
        # Within each motif the distance is constant, so the motif explains all.
        "distance": [10.0] * 4 + [20.0] * 4,
    })
    ve = variance_explained_by_motif(t)
    assert ve["P-P"]["explained_by_motif"] == pytest.approx(1.0)


def test_variance_decomposition_zero_when_motif_is_uninformative():
    rng = np.random.default_rng(1)
    t = pd.DataFrame({"atom_pair": ["P-P"] * 40,
                      "motif": ["a", "b"] * 20,
                      "distance": rng.normal(10, 2, 40)})
    assert abs(variance_explained_by_motif(t)["P-P"]["explained_by_motif"]) < 0.2


class TestLeaveOneGroupOut:
    """Needs scikit-learn; environment.yml installs it."""

    @pytest.fixture(autouse=True)
    def _needs_sklearn(self):
        pytest.importorskip("sklearn")

    def _learnable(self, n=120, seed=0):
        """Distance is a clean function of reactivity, shared across groups."""
        rng = np.random.default_rng(seed)
        r = rng.random(n)
        return pd.DataFrame({
            "group": [f"G{i % 6}" for i in range(n)],
            "react_i": r, "react_j": rng.random(n),
            "win_i": rng.random(n), "win_j": rng.random(n),
            "distance": 10 + 8 * r + rng.normal(0, 0.1, n),
        })

    def test_a_real_relationship_is_recovered(self):
        out = leave_one_group_out(self._learnable())
        assert out["pooled_R2"] > 0.7
        assert out["n_tested"] > 50

    def test_its_shuffled_control_scores_near_zero(self):
        d = self._learnable()
        ctrl = shuffled_control(d, seeds=3)
        assert ctrl["mean"] < 0.2, "a within-group shuffle must destroy the signal"

    def test_per_fold_results_are_reported(self):
        out = leave_one_group_out(self._learnable())
        assert len(out["per_fold"]) >= 4
        assert {"held_out", "n", "R2", "MAE"} <= set(out["per_fold"][0])

    def test_group_identity_alone_does_not_pass_the_control(self):
        """Group means differ but reactivity is noise: the control matches."""
        rng = np.random.default_rng(2)
        n = 120
        g = [f"G{i % 6}" for i in range(n)]
        d = pd.DataFrame({
            "group": g, "react_i": rng.random(n), "react_j": rng.random(n),
            "win_i": rng.random(n), "win_j": rng.random(n),
            "distance": [10 + 3 * int(x[1]) + rng.normal(0, 0.2) for x in g],
        })
        real = leave_one_group_out(d)["pooled_R2"]
        ctrl = shuffled_control(d, seeds=3)["mean"]
        assert real - ctrl < 0.3, "no claim should survive its own control here"


def test_motif_transferability_counts_single_molecule_motifs():
    t = pd.DataFrame({
        "motif": ["x", "x", "y", "z", "z"],
        "group": ["A", "B", "A", "A", "A"],
    })
    tr = motif_transferability(t)
    assert tr["motifs"] == 3
    assert tr["in_one_molecule"] == 2        # y and z
    assert tr["in_two"] == 1                 # x
    assert tr["rows_with_transferable_motif"] == 2


class TestMotifBaseline:
    """The naive variance share counts a motif seen once as fully explained.

    With 53 of 145 motifs holding a single structural pair, that inflated the
    P-P figure from 0.81 to 0.91. The cross-validated form predicts a held-out
    pair from the others sharing its motif, which is what a lookup table can
    actually do.
    """

    def _table(self, rows):
        return pd.DataFrame([
            {"pair_id": f"p{i}", "atom_pair": "P-P", "motif": m,
             "distance": d} for i, (m, d) in enumerate(rows)])

    def test_a_motif_seen_once_contributes_nothing(self):
        from rnareact.eval.distance_regression import motif_baseline
        # Two recurring motifs, plus singletons that the naive measure would
        # score as perfect.
        rows = [("a", 10.0), ("a", 10.2), ("b", 20.0), ("b", 19.8)]
        rows += [(f"solo{i}", 15.0 + i) for i in range(6)]
        out = motif_baseline(self._table(rows))["P-P"]
        assert out["pairs"] == 10
        assert out["pairs_in_recurring_motifs"] == 4, "singletons are excluded"

    def test_a_predictive_motif_scores_high(self):
        from rnareact.eval.distance_regression import motif_baseline
        rows = [(m, base + j * 0.05)
                for m, base in (("a", 10.0), ("b", 20.0), ("c", 30.0))
                for j in range(4)]
        out = motif_baseline(self._table(rows))["P-P"]
        assert out["cv_R2"] > 0.95
        assert out["MAE"] < 0.2

    def test_an_uninformative_motif_scores_at_or_below_zero(self):
        from rnareact.eval.distance_regression import motif_baseline
        rng = np.random.default_rng(0)
        rows = [(f"m{i % 4}", float(rng.normal(15, 3))) for i in range(40)]
        out = motif_baseline(self._table(rows))["P-P"]
        assert out["cv_R2"] < 0.3

    def test_repeated_measurements_of_one_pair_are_not_counted_twice(self):
        from rnareact.eval.distance_regression import motif_baseline
        t = pd.DataFrame([
            {"pair_id": "p1", "atom_pair": "P-P", "motif": "a", "distance": 10.0},
            {"pair_id": "p1", "atom_pair": "P-P", "motif": "a", "distance": 10.0},
            {"pair_id": "p2", "atom_pair": "P-P", "motif": "a", "distance": 12.0},
            {"pair_id": "p3", "atom_pair": "P-P", "motif": "b", "distance": 20.0},
            {"pair_id": "p4", "atom_pair": "P-P", "motif": "b", "distance": 21.0},
        ])
        out = motif_baseline(t)["P-P"]
        assert out["pairs"] == 4, "p1 appears twice but is one pair"

    def test_naive_measure_exceeds_the_cross_validated_one(self):
        """The whole reason this function exists."""
        from rnareact.eval.distance_regression import (
            motif_baseline, variance_explained_by_motif)
        rows = [("a", 10.0 + j) for j in range(4)]
        rows += [("b", 20.0 + j) for j in range(4)]
        rows += [(f"solo{i}", 15.0 + 2 * i) for i in range(8)]
        t = self._table(rows)
        naive = variance_explained_by_motif(t)["P-P"]["explained_by_motif"]
        honest = motif_baseline(t)["P-P"]["cv_R2"]
        assert naive > honest
