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
