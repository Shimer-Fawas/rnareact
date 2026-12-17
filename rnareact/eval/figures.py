"""The figure that carries the finding: apparent performance is leakage."""

from __future__ import annotations

from pathlib import Path

FOCAL, OTHER, GREY = "#C2452D", "#7E9FB8", "#6B6B6B"


def leakage_figure(agg, evidence, results, path: str | Path,
                   atom_pair: str = "P-P", probe: str = "shape"):
    """Three panels: per-family R^2, the duplicate evidence, before and after.

    Shows: homology leakage in reactivity-to-distance regression. (a) R^2 on
    each held-out sequence family, red where a near-duplicate stays in
    training. (b) Jaccard overlap of residue pairs against median distance
    difference. (c) R^2 per atom pair, folds by sequence family versus by
    distinct molecule.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from .distance_regression import FEATURES, leave_one_group_out

    sub = agg[(agg["atom_pair"] == atom_pair) & (agg["probe"] == probe)]
    per_fold = pd.DataFrame(
        leave_one_group_out(sub, FEATURES, group_col="family")["per_fold"])
    sizes = agg.groupby("group")["family"].nunique()
    fam_group = dict(zip(agg["family"].astype(str), agg["group"].astype(str)))
    per_fold["leaked"] = [sizes.get(fam_group.get(f, f), 1) > 1
                          for f in per_fold["held_out"]]

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9,
                         "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3))

    d = per_fold.sort_values("R2").reset_index(drop=True)
    ax = axes[0]
    cols = [FOCAL if lk else OTHER for lk in d["leaked"]]
    y = np.arange(len(d))
    ax.hlines(y, 0, d["R2"], color=cols, lw=1.4, zorder=2)
    ax.scatter(d["R2"], y, s=26, c=cols, zorder=3, edgecolors="white", linewidths=0.5)
    ax.axvline(0, color=GREY, lw=0.8, ls=":", zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(d["held_out"], fontsize=7)
    ax.set_xlabel("$R^2$ on the held-out family")
    ax.set_title("Only families with a twin\nin training score well", loc="left")
    lo = min(-1.0, float(d["R2"].min()) * 1.05)
    ax.set_xlim(lo, 1.6); ax.set_ylim(-0.9, len(d) + 1.7)
    ax.text(lo * 0.97, len(d) + 0.9, "near-duplicate in training",
            color=FOCAL, fontsize=7, va="center")
    ax.text(lo * 0.97, len(d) + 0.1, "genuinely alone",
            color=OTHER, fontsize=7, va="center")

    ax = axes[1]
    if len(evidence):
        same = ((evidence["jaccard"] > 0.5)
                & (evidence["median_abs_distance_diff"] < 0.5))
        for mask, colour in ((~same, OTHER), (same, FOCAL)):
            ax.scatter(evidence.loc[mask, "jaccard"],
                       evidence.loc[mask, "median_abs_distance_diff"],
                       s=26, c=colour, edgecolors="white", linewidths=0.5, zorder=3)
    ax.set_ylim(0, 0.62)
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":", zorder=1)
    ax.text(0.97, 0.46, "0.5 Å", color=GREY, fontsize=7, va="top", ha="right")
    ax.set_xlabel("Shared residue pairs (Jaccard)")
    ax.set_ylabel("Median |Δ distance| (Å)")
    ax.set_title("Most family pairs agree to\ncrystallographic error", loc="left")
    ax.margins(x=0.08)

    ax = axes[2]
    o = results.sort_values("n", ascending=False).reset_index(drop=True)
    x = np.arange(len(o))
    ax.hlines(x, o["R2_by_molecule"], o["R2_by_family"], color=GREY, lw=1.0, zorder=2)
    ax.scatter(o["R2_by_family"], x, s=30, c=FOCAL, zorder=3,
               edgecolors="white", linewidths=0.5)
    ax.scatter(o["R2_by_molecule"], x, s=30, c=OTHER, zorder=3,
               edgecolors="white", linewidths=0.5)
    ax.axvline(0, color=GREY, lw=0.8, ls=":", zorder=1)
    ax.set_yticks(x)
    ax.set_yticklabels([f"{r.atom_pair}\n(n={r.n})" for r in o.itertuples()],
                       fontsize=7)
    left = min(-1.4, float(o["R2_by_molecule"].min()) * 1.1)
    ax.set_xlim(left, 1.05); ax.set_ylim(-0.6, len(o) + 1.4)
    ax.text(left * 0.97, len(o) + 0.95, "split by sequence family",
            color=FOCAL, fontsize=7, va="center")
    ax.text(left * 0.97, len(o) + 0.15, "split by distinct molecule",
            color=OTHER, fontsize=7, va="center")
    ax.set_xlabel("$R^2$, pooled over held-out folds")
    ax.set_title("Merging the twins removes\nall of the signal", loc="left")

    for ax, letter in zip(axes, "abc"):
        ax.text(-0.42 if letter != "b" else -0.32, 1.05, letter,
                transform=ax.transAxes, fontsize=10, fontweight="bold",
                va="bottom", ha="left")
    fig.tight_layout(w_pad=2.2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
