"""Does reactivity predict inter-atomic distance across a non-canonical pair?

Deenalattha et al. reported R^2 of 0.51 (A-G, P-P, n=122), 0.51 (C-A, O3'-C2',
n=48) and 0.64 (C-C, O3'-OP2, n=35), fitted within sequence-context motifs on
one protocol. This module tests the stronger claim the project needs: that the
relationship transfers to a molecule the model has not seen.

Three things decide whether a number here means anything.

**Repeats are not independent.** A structural pair appears once per reactivity
trace, median 3 times, so 2,074 rows are 686 distinct pairs. Aggregating per
(pair, probe) keeps genuine remeasurement -- within-pair reactivity SD is about
0.12 -- without counting one geometry many times. Probes are not pooled: DMS is
base-specific while SHAPE reagents report backbone flexibility.

**Folds must be drawn over molecules, not sequence families** (see
``leakage``).

**Every model needs its own shuffled control.** Shuffling the target within a
group preserves group means, so a model that has learned group identity still
scores. On O3'-OP2 the real fit reached 0.367 and its control 0.344: not signal.
"""

from __future__ import annotations

import numpy as np

FEATURES = ("react_i", "react_j", "win_i", "win_j")


def _window_mean(w):
    a = np.asarray(w, dtype=float) if w is not None else np.array([np.nan])
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def aggregate_pairs(reg):
    """One row per (structural pair, probe), medians over repeated traces."""
    import pandas as pd  # noqa: F401

    d = reg[np.isfinite(reg["distance"])].copy()
    chain = d["chain"] if "chain" in d else d["i_chain"]
    d["pair_id"] = (d["source"].astype(str) + "_" + chain.astype(str) + "_"
                    + d["i_resseq"].astype(str) + "_" + d["j_resseq"].astype(str))
    d["rp"] = list(zip(d["i_resseq"], d["j_resseq"]))
    if "react_i_window" in d:
        d["win_i"] = [_window_mean(w) for w in d["react_i_window"]]
        d["win_j"] = [_window_mean(w) for w in d["react_j_window"]]
    keep = {"source": ("source", "first"), "family": ("family", "first"),
            "atom_pair": ("atom_pair", "first"), "rp": ("rp", "first"),
            "distance": ("distance", "median"),
            "react_i": ("react_i", "median"), "react_j": ("react_j", "median"),
            "win_i": ("win_i", "median"), "win_j": ("win_j", "median"),
            "n_traces": ("distance", "size")}
    if "motif" in d:
        keep["motif"] = ("motif", "first")
    return d.groupby(["pair_id", "probe"]).agg(**keep).reset_index()


def variance_explained_by_motif(table, motif_col: str = "motif") -> dict:
    """Share of distance variance that knowing the motif alone accounts for.

    On the joined data this is 91-93% for the P-P and C2'/O3' panels. The
    distance is mostly a property of the sequence context, so a predictor is
    competing against a lookup table before reactivity is consulted.
    """
    out = {}
    for ap, d in table.groupby("atom_pair"):
        grouped = d.groupby(motif_col)["distance"]
        sizes = grouped.size()
        within = float(np.average(grouped.var(ddof=0).fillna(0), weights=sizes))
        total = float(d["distance"].var(ddof=0))
        out[str(ap)] = {"n": int(len(d)), "total_var": total,
                        "within_motif_var": within,
                        "explained_by_motif": (1 - within / total) if total else float("nan")}
    return out


def leave_one_group_out(table, features=FEATURES, group_col: str = "group",
                        target: str = "distance", model: str = "gb",
                        min_test: int = 3, min_train: int = 20):
    """Pooled out-of-fold R^2, holding out one molecule at a time."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def make():
        if model == "gb":
            return HistGradientBoostingRegressor(max_depth=3, max_iter=300,
                                                 random_state=0)
        return make_pipeline(StandardScaler(), RidgeCV())

    d = table.reset_index(drop=True)
    feats = list(features)
    X = d[feats].fillna(d[feats].median()).to_numpy(float)
    y = d[target].to_numpy(float)
    g = d[group_col].astype(str).to_numpy()

    preds, truth, per_fold = [], [], []
    for grp in sorted(set(g)):
        held = g == grp
        if held.sum() < min_test or (~held).sum() < min_train:
            continue
        est = make()
        est.fit(X[~held], y[~held])
        p = est.predict(X[held])
        preds.extend(p)
        truth.extend(y[held])
        per_fold.append({"held_out": grp, "n": int(held.sum()),
                         "R2": float(r2_score(y[held], p)) if held.sum() > 2 else float("nan"),
                         "MAE": float(np.mean(np.abs(p - y[held])))})
    pooled = float(r2_score(truth, preds)) if len(truth) > 5 else float("nan")
    return {"pooled_R2": pooled, "n_tested": len(truth), "per_fold": per_fold}


def shuffled_control(table, features=FEATURES, group_col: str = "group",
                     target: str = "distance", model: str = "gb",
                     seeds: int = 5) -> dict:
    """The same pipeline with the target shuffled inside each group.

    Group means survive the shuffle, so this is what a model scores when it has
    learned only which group a row belongs to. A real result has to clear it.
    """
    import pandas as pd  # noqa: F401

    scores = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        d = table.reset_index(drop=True).copy()
        y = d[target].to_numpy(float).copy()
        g = d[group_col].astype(str).to_numpy()
        for grp in np.unique(g):
            m = g == grp
            y[m] = rng.permutation(y[m])
        d[target] = y
        scores.append(leave_one_group_out(d, features, group_col, target,
                                          model)["pooled_R2"])
    arr = np.asarray([s for s in scores if s == s], dtype=float)
    return {"mean": float(arr.mean()) if arr.size else float("nan"),
            "sd": float(arr.std()) if arr.size else float("nan"),
            "scores": [float(s) for s in scores]}


def motif_baseline(table, motif_col: str = "motif",
                   pair_col: str = "pair_id") -> dict:
    """What a sequence-motif lookup table actually buys, cross-validated.

    ``variance_explained_by_motif`` is the naive quantity: it counts a motif
    seen once as perfectly explained, because a single observation has no
    variance. With 53 of 145 motifs holding one structural pair that inflates
    the figure from 0.81 to 0.91 on the P-P panel.

    This predicts each held-out pair from the mean of the *other* pairs
    sharing its motif, which is what a lookup table can really do, and counts
    only motifs that recur. On the joined data it gives R^2 = 0.81 for P-P at
    an MAE of 0.63 A against a distance SD of 3.24 A -- the baseline any
    reactivity model has to beat, and reactivity scored at or below zero.

    One row per structural pair: a pair measured under several probes carries
    the same distance each time and would otherwise count repeatedly.
    """
    out = {}
    unique = table.drop_duplicates(subset=[pair_col])
    for atom_pair, d in unique.groupby("atom_pair"):
        counts = d.groupby(motif_col)[pair_col].nunique()
        recurring = d[d[motif_col].map(counts) >= 2]
        preds, truth = [], []
        for _motif, m in recurring.groupby(motif_col):
            vals = m["distance"].to_numpy(float)
            for k in range(len(vals)):
                preds.append(float(np.delete(vals, k).mean()))
                truth.append(float(vals[k]))
        if len(truth) > 5:
            t, p_ = np.asarray(truth), np.asarray(preds)
            ss_res = float(((t - p_) ** 2).sum())
            ss_tot = float(((t - t.mean()) ** 2).sum())
            r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
            mae = float(np.abs(t - p_).mean())
        else:
            r2 = mae = float("nan")
        out[str(atom_pair)] = {
            "pairs": int(d[pair_col].nunique()),
            "pairs_in_recurring_motifs": int(len(recurring)),
            "cv_R2": r2, "MAE": mae,
            "distance_sd": float(d["distance"].std()),
        }
    return out


def motif_transferability(table, motif_col: str = "motif",
                          group_col: str = "group") -> dict:
    """How far a motif vocabulary reaches across molecules.

    On the joined data 117 of 145 motifs occur in exactly one molecule, so
    there is almost nothing for a within-motif relationship to transfer to --
    the limit is the dataset, not the model.
    """
    per = table.groupby(motif_col)[group_col].nunique()
    shared = table[table[motif_col].map(per) >= 2]
    return {"motifs": int(len(per)),
            "in_one_molecule": int((per == 1).sum()),
            "in_two": int((per == 2).sum()),
            "in_three_or_more": int((per >= 3).sum()),
            "rows_with_transferable_motif": int(len(shared)),
            "rows_total": int(len(table))}
