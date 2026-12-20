"""Split the joined dataset so held-out families are genuinely unseen.

Bahai et al. measured what happens when homology is absent: on orphan RNAs
every published method sits at a median INF-nwc of about zero while still
scoring respectably on canonical pairs. CASP16 found the same from the other
side -- improvement over the best available template was 0.027 +/- 0.014 and
not significant. Both say the field's headline numbers largely measure
template and homolog recall, so a split that leaks homologs measures that too
and reports it as success.

The joined set makes this concrete. 186 structures at identity >= 0.98 reduce
to 59 sequence families, one of which (RNase P) holds 72 chains, and only 8
families carry 50 or more non-canonical pairs. A random split over structures
would put RNase P in both halves and report a number that means nothing.

Two modes:

``lofo``     one fold per family: train on the rest, test on that family.
             With tens of families and a handful of rich ones, a single
             held-out test set is noise; leave-one-family-out reports a
             distribution instead, and each fold is an orphan by construction.
``grouped``  a train/validation/test split over whole families, greedily
             balanced on non-canonical pairs rather than on structure count,
             since that is what the endpoint scores.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_THRESHOLD = 0.95


def merge_families_by_structure(clusters) -> "dict[str, str]":
    """One family per structure, merging the families of all of its chains.

    The clustering runs per chain (4,096 chains over 2,152 structures), so a
    structure can have chains in several families. dict(zip(source, family))
    silently kept only the last chain's, which let a structure whose chain A
    sits in a train family and whose chain B sits in a test family appear on
    both sides -- exactly the leakage this split exists to prevent, in the
    half of the dataset that is multi-chain.

    Two chains of one structure make their families one family: a structure
    cannot be split, so anything homologous to any of its chains has to travel
    with it. Transitively, via union-find, because the merge chains: if
    structure X joins families F1 and F2, and structure Y joins F2 and F3,
    then F1, F2 and F3 are one group and X and Y cannot be separated.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Smaller label wins, so the merged name is deterministic.
            lo, hi = sorted((ra, rb))
            parent[hi] = lo

    by_source: dict[str, list[str]] = {}
    for source, family in zip(clusters["source"].astype(str),
                              clusters["family"].astype(str)):
        by_source.setdefault(source, []).append(family)
        find(family)
    for families in by_source.values():
        first = families[0]
        for other in families[1:]:
            union(first, other)

    return {source: find(families[0]) for source, families in by_source.items()}


def _read(p: Path):
    import pandas as pd
    if not p.exists():
        sys.exit(f"{p} not found")
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def non_canonical_by_structure(pairs):
    """Non-canonical pair count per structure, by family + composition."""
    from ..eval.metrics import ANY_CIS_WW, CANONICAL_BASES, WOBBLE_BASES

    complementary = {"".join(sorted(b)) for b in CANONICAL_BASES | WOBBLE_BASES}
    lw = pairs["lw"].fillna("").astype(str)
    combo = (pairs["i_base"].astype(str) + pairs["j_base"].astype(str)).map(
        lambda t: "".join(sorted(t)))
    canonical = lw.isin(ANY_CIS_WW) & combo.isin(complementary)
    nc = (~canonical) & (~lw.isin({"XXX", ""}))
    return pairs.assign(_nc=nc).groupby("source")["_nc"].sum()


def greedy_balance(weights: "dict[str, int]", fractions: "dict[str, float]",
                   *, min_families: "dict[str, int] | None" = None):
    """Assign whole families to parts, by weight deficit, largest first.

    Largest-first matters: dropping the heaviest family into whichever part is
    emptiest at the end hands one part most of the dataset.

    Weight alone is not enough. In the real table one family (RNase P) holds
    60% of the non-canonical pairs, and the weight-optimal split then gives a
    validation set of a single family -- model selection on one molecule, which
    is no selection at all. ``min_families`` sets a floor on how many distinct
    families each part must hold, repaired after the weight pass by moving the
    lightest families out of the part holding the most.
    """
    total = sum(weights.values()) or 1
    targets = {k: f * total for k, f in fractions.items()}
    running = {k: 0.0 for k in fractions}
    out: dict[str, str] = {}
    for fam, w in sorted(weights.items(), key=lambda kv: (-kv[1], kv[0])):
        part = max(running, key=lambda k: (targets[k] - running[k], k))
        out[fam] = part
        running[part] += w

    floors = dict(min_families or {})
    if floors and out:
        for _ in range(len(out) * 2):
            counts = {k: 0 for k in fractions}
            for part in out.values():
                counts[part] += 1
            short = [k for k, floor in floors.items() if counts[k] < floor]
            if not short:
                break
            need = min(short, key=lambda k: counts[k])
            donors = sorted(
                (k for k in counts
                 if counts[k] - 1 >= floors.get(k, 0) and counts[k] > counts[need]),
                key=lambda k: -counts[k],
            )
            if not donors:
                break
            donor = donors[0]
            movable = sorted((f for f, pt in out.items() if pt == donor),
                             key=lambda f: weights[f])
            if not movable:
                break
            moved = movable[0]
            out[moved] = need
            running[donor] -= weights[moved]
            running[need] += weights[moved]
    return out, running


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clusters", default="data/match_clusters.parquet")
    ap.add_argument("--pairs", default="data/pairs_curated.parquet")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help="which clustering threshold's families to split on")
    ap.add_argument("--mode", choices=["lofo", "grouped"], default="lofo")
    ap.add_argument("--min-non-canonical", type=int, default=10,
                    help="in lofo mode, only make a fold of a family with at "
                         "least this many non-canonical pairs: a family with "
                         "two teaches nothing about INF-nwc when held out")
    ap.add_argument("--min-families", type=int, default=5,
                    help="floor on distinct families in the validation and "
                         "test parts. One family holds 60% of the "
                         "non-canonical pairs, so balancing weight alone "
                         "yields a validation set of a single molecule.")
    ap.add_argument("--out", default="data/splits.parquet")
    args = ap.parse_args(argv)

    import pandas as pd

    clusters = _read(Path(args.clusters))
    clusters = clusters[clusters["threshold"] == args.threshold]
    if not len(clusters):
        have = sorted(_read(Path(args.clusters))["threshold"].unique())
        sys.exit(f"no rows at threshold {args.threshold}; available: {have}")
    fam_of = merge_families_by_structure(clusters)

    pairs = _read(Path(args.pairs))
    nc = non_canonical_by_structure(pairs)
    counts = {str(k): int(v) for k, v in nc.items()}

    # Every matched structure belongs to the split, including one whose pairs
    # are all canonical: it still carries reactivity and canonical geometry and
    # is usable training data. Only being a LOFO test fold needs non-canonical
    # pairs. Keying off the pair table alone silently dropped 10 families.
    per_family: dict[str, int] = {}
    structs_per_family: dict[str, list[str]] = {}
    for src, fam in fam_of.items():
        per_family[fam] = per_family.get(fam, 0) + counts.get(src, 0)
        structs_per_family.setdefault(fam, []).append(src)

    import math

    # Per-pair loss weight. With one family at 60% of the non-canonical pairs,
    # uniform weighting fits that family and calls it a method. Inverse-root
    # weighting equalises families without discarding any structure, which
    # capping would. Normalised so the mean weight is 1.
    raw = {f: 1.0 / math.sqrt(n) for f, n in per_family.items() if n > 0}
    mean_raw = (sum(raw.values()) / len(raw)) if raw else 1.0
    family_weight = {f: w / mean_raw for f, w in raw.items()}

    print(f"families at {args.threshold:.0%}: {len(per_family)}   "
          f"structures: {sum(len(v) for v in structs_per_family.values())}   "
          f"non-canonical pairs: {sum(per_family.values()):,}")
    top = sorted(per_family.items(), key=lambda kv: -kv[1])[:6]
    share = top[0][1] / max(sum(per_family.values()), 1) if top else 0
    print(f"largest family {top[0][0] if top else '-'} holds "
          f"{share:.0%} of the non-canonical pairs")

    rows = []
    if args.mode == "lofo":
        eligible = [f for f, n in per_family.items()
                    if n >= args.min_non_canonical]
        print(f"\nfolds: {len(eligible)} families with >= "
              f"{args.min_non_canonical} non-canonical pairs "
              f"({len(per_family) - len(eligible)} too small to test on, "
              f"kept in training)")
        for fold, held in enumerate(sorted(eligible, key=lambda f: -per_family[f])):
            for fam, srcs in structs_per_family.items():
                part = "test" if fam == held else "train"
                for src in srcs:
                    rows.append({"fold": fold, "held_out_family": held,
                                 "family": fam, "source": src, "part": part,
                                 "non_canonical": per_family[fam],
                                 "weight": family_weight.get(fam, 0.0)})
        df = pd.DataFrame(rows)
        summary = (df[df["part"] == "test"]
                   .groupby("held_out_family")
                   .agg(structures=("source", "nunique"),
                        non_canonical=("non_canonical", "first"))
                   .sort_values("non_canonical", ascending=False))
        print("\nper-fold test set:")
        print(summary.head(12).to_string())
    else:
        assign, running = greedy_balance(
            per_family, {"train": 0.70, "val": 0.15, "test": 0.15},
            min_families={"train": 1, "val": args.min_families,
                          "test": args.min_families})
        for fam, srcs in structs_per_family.items():
            for src in srcs:
                rows.append({"fold": 0, "held_out_family": "", "family": fam,
                             "source": src, "part": assign[fam],
                             "non_canonical": per_family[fam],
                             "weight": family_weight.get(fam, 0.0)})
        df = pd.DataFrame(rows)
        print("\npart        families  structures  non-canonical")
        for part in ("train", "val", "test"):
            sel = df[df["part"] == part]
            print(f"  {part:<9} {sel['family'].nunique():>8} "
                  f"{sel['source'].nunique():>11} "
                  f"{int(sel.groupby('family')['non_canonical'].first().sum()):>14,}")

    # No family may ever span parts within a fold: that is the whole point.
    for fold, grp in df.groupby("fold"):
        spans = (grp.groupby("family")["part"].nunique() > 1)
        if spans.any():
            sys.exit(f"fold {fold}: families span parts: "
                     f"{list(spans[spans].index)[:5]}")
    print("\ncheck: no family spans parts in any fold")
    if family_weight:
        heaviest = max(per_family, key=lambda f: per_family[f])
        print(f"loss weights: {heaviest} weighted "
              f"{family_weight.get(heaviest, 0):.3f} against a mean of 1.000 "
              f"(it holds {per_family[heaviest] / max(sum(per_family.values()), 1):.0%} "
              f"of the non-canonical pairs)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (df.to_parquet if out.suffix == ".parquet" else df.to_csv)(out, index=False)
    print(f"{len(df):,} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
