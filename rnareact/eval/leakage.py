"""Detect and remove homology leakage between 'different' sequence families.

Clustering the joined chains with cd-hit-est at 95% identity gave 59 families,
and a gradient-boosted fit on the P-P SHAPE subset reached R^2 = 0.72 under
leave-one-family-out. The per-fold numbers gave it away: held-out 1GID scored
0.986 and 6D8L 0.994. An R^2 of 0.99 on a family that is genuinely held out
does not happen.

They were not held out. 1GID, 1HR2, 1L8V, 6BJX and 6D8L/M/N/O are all the same
group I intron P4-P6 molecule: they share up to 89% of their residue pairs and
agree on the distance across those pairs to a median of 0.06-0.22 A, which is
crystallographic error. cd-hit never merged them because the constructs have
different boundaries, so alignment coverage never triggered -- sequence
identity at 95%, or even 80%, is not sufficient to separate molecules.

Shared *structural content* is. Two entries that assign the same distances to
the same residue numbers are one molecule whatever their sequences do, and
merging on that basis took 20 families to 9 and the same fit from 0.72 to 0.005.
"""

from __future__ import annotations

from itertools import combinations

DEFAULT_JACCARD = 0.20


def residue_pair_sets(table, family_col: str = "family",
                      pair_col: str = "rp") -> "dict[str, set]":
    """``{family: {(i_resseq, j_resseq), ...}}``."""
    out: dict[str, set] = {}
    for fam, grp in table.groupby(family_col):
        out[str(fam)] = {tuple(int(x) for x in v) for v in grp[pair_col]}
    return out


def overlap_report(table, family_col: str = "family", pair_col: str = "rp",
                   distance_col: str = "distance", min_shared: int = 5):
    """One row per family pair that shares residue pairs, with distance agreement.

    The evidence, not the verdict: a high Jaccard with a tiny median distance
    difference means the two 'families' are the same molecule.
    """
    import numpy as np
    import pandas as pd

    sets = residue_pair_sets(table, family_col, pair_col)
    keyed = {}
    for fam, grp in table.groupby(family_col):
        keyed[str(fam)] = {tuple(int(x) for x in v): d
                           for v, d in zip(grp[pair_col], grp[distance_col])}
    rows = []
    for a, b in combinations(sorted(sets), 2):
        shared = sets[a] & sets[b]
        if len(shared) < min_shared:
            continue
        union = sets[a] | sets[b]
        diffs = [abs(keyed[a][p] - keyed[b][p]) for p in shared
                 if p in keyed[a] and p in keyed[b]]
        rows.append({
            "family_a": a, "family_b": b, "shared": len(shared),
            "jaccard": len(shared) / len(union),
            "median_abs_distance_diff": float(np.median(diffs)) if diffs else float("nan"),
        })
    return pd.DataFrame(rows)


def merge_same_molecule(table, family_col: str = "family", pair_col: str = "rp",
                        jaccard: float = DEFAULT_JACCARD) -> "dict[str, str]":
    """``{family: group}``, unioning families that share residue-pair content.

    Union-find rather than pairwise: if A is the same molecule as B and B as C,
    all three are one group even where A and C were solved over different
    fragments and share little directly.
    """
    sets = residue_pair_sets(table, family_col, pair_col)
    parent = {f: f for f in sets}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in combinations(sorted(sets), 2):
        union = len(sets[a] | sets[b])
        if union and len(sets[a] & sets[b]) / union >= jaccard:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    return {f: find(f) for f in sets}


def leakage_summary(table, family_col: str = "family", pair_col: str = "rp",
                    jaccard: float = DEFAULT_JACCARD) -> dict:
    """How much the family count overstates the number of distinct molecules."""
    groups = merge_same_molecule(table, family_col, pair_col, jaccard)
    n_fam = len({str(f) for f in table[family_col]})
    n_grp = len(set(groups.values()))
    absorbed = {}
    for fam, grp in groups.items():
        absorbed.setdefault(grp, []).append(fam)
    merged = {g: v for g, v in absorbed.items() if len(v) > 1}
    return {"families": n_fam, "molecules": n_grp,
            "merged_groups": merged,
            "largest_group": max((len(v) for v in absorbed.values()), default=0)}
