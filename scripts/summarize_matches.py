#!/usr/bin/env python3
"""What the structure-reactivity join actually contains.

Two properties of a match table decide whether a model trained on it means
anything, and neither is visible in the match count.

**Identity is not all-or-nothing.** The matcher's floor is 0.90, so the table
holds a tail of ~90-95% matches. Those are homologues, not the same molecule:
roughly one position in fifteen differs, and at a differing position the
reactivity was measured on a different base from the one in the structure. For
transferring reactivity onto residues that is a label error, so the tiers are
reported separately rather than pooled.

**Matches are many-to-many.** One riboswitch is solved a dozen times and probed
under a dozen conditions, so 2,459 matches over 247 structures is not 247
independent examples. Structures reached through the same RMDB entry are the
same molecule; taking connected components of the structure-entry graph gives
the number of distinct molecules, which is what a split must be drawn over. A
random split across structures would put the same riboswitch in train and test.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

TIERS = [
    ("exact      (identity = 1.00)", lambda s: s >= 0.999),
    ("high       (0.98 - 1.00)", lambda s: (s >= 0.98) & (s < 0.999)),
    ("moderate   (0.95 - 0.98)", lambda s: (s >= 0.95) & (s < 0.98)),
    ("homologous (0.90 - 0.95)", lambda s: s < 0.95),
]


def read(p: Path) -> pd.DataFrame:
    if not p.exists():
        sys.exit(f"{p} not found")
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def families(df: pd.DataFrame) -> dict[str, int]:
    """Connected components of the structure <-> RMDB-entry bipartite graph."""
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
            parent[ra] = rb

    for src, rid in zip(df["source"].astype(str), df["rmdb_id"].astype(str)):
        union("S:" + src, "E:" + rid)

    return {s: find("S:" + s) for s in df["source"].astype(str).unique()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", default="data/rmdb_structure_matches.parquet")
    ap.add_argument("--pairs", default="data/pairs_curated.parquet")
    ap.add_argument("--min-identity", type=float, default=0.98,
                    help="tier treated as safe for direct reactivity transfer")
    args = ap.parse_args(argv)

    df = read(Path(args.matches))
    print(f"== {args.matches}")
    print(f"matches {len(df):,}   RMDB entries {df['rmdb_id'].nunique():,}   "
          f"structures {df['source'].nunique():,}")

    # One row per structure-chain / entry pair, keeping the best alignment.
    best = (df.sort_values(["identity", "aligned"], ascending=False)
              .drop_duplicates(subset=["source", "chain", "rmdb_id"]))
    print(f"\nafter deduplicating to the best alignment per "
          f"structure-chain/entry: {len(best):,}")

    print("\n-- identity tiers (structures, entries, matches)")
    for label, pred in TIERS:
        sel = best[pred(best["identity"])]
        print(f"  {label:<28} {sel['source'].nunique():>5} structures  "
              f"{sel['rmdb_id'].nunique():>5} entries  {len(sel):>6} matches")

    safe = best[best["identity"] >= args.min_identity]
    print(f"\nat identity >= {args.min_identity}: "
          f"{safe['source'].nunique()} structures, "
          f"{safe['rmdb_id'].nunique()} entries")

    fam_all = families(best)
    fam_safe = families(safe) if len(safe) else {}
    print("\n-- distinct molecules (connected components)")
    print(f"  all matches:            {len(set(fam_all.values())):>5} molecules "
          f"from {best['source'].nunique()} structures")
    if fam_safe:
        print(f"  at identity >= {args.min_identity}:     "
              f"{len(set(fam_safe.values())):>5} molecules "
              f"from {safe['source'].nunique()} structures")
    comp_sizes = pd.Series(list(fam_all.values())).value_counts()
    print(f"  largest component holds {int(comp_sizes.iloc[0])} structures")
    print(f"  components with one structure: {int((comp_sizes == 1).sum())}")

    pairs = Path(args.pairs)
    if pairs.exists():
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from rnareact.eval.metrics import (ANY_CIS_WW, CANONICAL_BASES,
                                           WOBBLE_BASES)
        complementary = {"".join(sorted(b)) for b in CANONICAL_BASES | WOBBLE_BASES}
        pdf = read(pairs)
        lw = pdf["lw"].fillna("").astype(str)
        combo = (pdf["i_base"].astype(str) + pdf["j_base"].astype(str)).map(
            lambda t: "".join(sorted(t)))
        canon = lw.isin(ANY_CIS_WW) & combo.isin(complementary)
        pdf = pdf.assign(_nc=(~canon) & (~lw.isin({"XXX", ""})))

        print("\n-- non-canonical geometry by tier")
        for label, pred in TIERS:
            srcs = set(best[pred(best["identity"])]["source"].astype(str))
            sel = pdf[pdf["source"].astype(str).isin(srcs)]
            per = sel.groupby("source")["_nc"].sum() if len(sel) else pd.Series(dtype=int)
            print(f"  {label:<28} {int(sel['_nc'].sum()):>7,} non-canonical  "
                  f"{int((per >= 10).sum()):>4} structures with >=10")

        safe_srcs = set(safe["source"].astype(str))
        sel = pdf[pdf["source"].astype(str).isin(safe_srcs)]
        per = sel.groupby("source")["_nc"].sum() if len(sel) else pd.Series(dtype=int)
        print(f"\ntrainable at identity >= {args.min_identity}: "
              f"{int(sel['_nc'].sum()):,} non-canonical pairs across "
              f"{int((per >= 10).sum())} structures with >=10, "
              f"in {len(set(fam_safe.values()))} distinct molecules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
