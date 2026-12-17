#!/usr/bin/env python3
"""Describe an annotated pair table: what is in it, and what it can support.

The numbers that matter for the project are the non-canonical ones. INF-nwc,
the primary endpoint, is computed over pairs that are not Watson-Crick or
wobble, and every published method scores near zero on it for orphan RNAs, so
the size and composition of that subset decides what can be trained.

Barnaba's vocabulary, from barnaba/functions.py:
  WCc  canonical Watson-Crick (AU with >1 H-bond, CG with >2)
  GUc  wobble
  ..c / ..t / ..x   edge1, edge2, then cis / trans / unknown, where the edges
                    are W (Watson-Crick), H (Hoogsteen), S (sugar). "x" means
                    the glycosidic atoms were missing so cis/trans could not
                    be determined.
  XXX  a close contact that failed the angle or H-bond tests: not a pair.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

UNASSIGNED = {"XXX", ""}

# The classification comes from rnareact.eval.metrics so the summary and the
# endpoint cannot drift apart. Canonical is cis-WW geometry AND complementary
# bases: the label alone counts demoted canonical pairs as non-canonical.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rnareact.eval.metrics import (  # noqa: E402
    ANY_CIS_WW,
    CANONICAL_BASES,
    WOBBLE_BASES,
    WC_LW,
    WOBBLE_LW,
)

_COMPLEMENTARY = {"".join(sorted(b)) for b in CANONICAL_BASES | WOBBLE_BASES}


def classify(lw: pd.Series, combo: pd.Series | None) -> pd.Series:
    """canonical / non-canonical / unassigned, vectorised.

    Agreement with ``metrics.is_canonical`` is asserted in
    ``tests/test_summary_classification.py``.
    """
    out = pd.Series("non-canonical", index=lw.index, dtype=object)
    out[lw.isin(UNASSIGNED)] = "unassigned"
    cis_ww = lw.isin(ANY_CIS_WW)
    if combo is None:
        # Without bases only the asserting labels can be resolved.
        out[cis_ww & lw.isin(WC_LW | WOBBLE_LW)] = "canonical"
        return out
    out[cis_ww & combo.isin(_COMPLEMENTARY)] = "canonical"
    return out


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"{path} not found")
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default="data/pairs.parquet")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--write-curated", default=None,
                    help="write a curated copy of the table: integrative "
                         "entries dropped. Needs --structures to identify them.")
    ap.add_argument("--structures", default=None,
                    help="directory of mmCIF files; when given, reports which "
                         "entries in the table are integrative/hybrid models. "
                         "Those coordinates are computed from restraints that "
                         "often include chemical probing, so they contaminate "
                         "a reactivity-conditioned training set.")
    args = ap.parse_args(argv)

    df = load(Path(args.pairs))
    lw = df["lw"].fillna("").astype(str)
    n = len(df)

    combo = None
    if {"i_base", "j_base"}.issubset(df.columns):
        combo = (df["i_base"].astype(str) + df["j_base"].astype(str)).map(
            lambda t: "".join(sorted(t))
        )
    klass = classify(lw, combo)

    print(f"== {args.pairs}")
    print(f"pairs       {n:,}")
    print(f"structures  {df['source'].nunique():,}")
    if "inter_chain" in df:
        inter = int(df["inter_chain"].sum())
        print(f"inter-chain {inter:,} ({inter / max(n, 1):.1%})")

    typed = lw[~lw.isin(UNASSIGNED)]
    canon = klass[klass == "canonical"]
    noncanon = klass[klass == "non-canonical"]
    print(f"\n-- classification (cis-WW family + base composition)")
    print(f"typed            {len(typed):,} ({len(typed)/max(n,1):.1%})")
    print(f"  canonical      {len(canon):,} ({len(canon)/max(n,1):.1%})")
    print(f"  NON-CANONICAL  {len(noncanon):,} ({len(noncanon)/max(n,1):.1%})")
    print(f"unassigned/empty {int((klass == 'unassigned').sum()):,}")
    if combo is None:
        print("  (no base columns: demoted canonical pairs cannot be separated)")

    print(f"\n-- LW families (top {args.top})")
    print(typed.value_counts().head(args.top).to_string())

    print(f"\n-- non-canonical families only")
    print(lw[klass == "non-canonical"].value_counts().head(args.top).to_string())

    # Structures carrying non-canonical pairs: the trainable subset for the
    # endpoint, since a structure of pure duplex teaches nothing about INF-nwc.
    nc_by_struct = (
        df.assign(_nc=(klass == "non-canonical"))
          .groupby("source")["_nc"].sum()
    )
    print(f"\n-- non-canonical pairs per structure")
    print(f"structures with >=1   {int((nc_by_struct >= 1).sum()):,}")
    print(f"structures with >=5   {int((nc_by_struct >= 5).sum()):,}")
    print(f"structures with >=10  {int((nc_by_struct >= 10).sum()):,}")
    print(nc_by_struct.describe().to_string())

    if "deenalattha_pair" in df:
        dp = df["deenalattha_pair"].fillna("").astype(str)
        have = dp[dp != ""]
        print(f"\n-- Deenalattha regressable mismatches: {len(have):,} "
              f"({len(have)/max(n,1):.1%})")
        print(have.value_counts().to_string())
        if "deenalattha_distance" in df:
            d = df.loc[dp != "", "deenalattha_distance"].dropna()
            print(f"distance available for {len(d):,}; "
                  f"median {d.median():.2f} A, range {d.min():.2f}-{d.max():.2f}")

    # Base composition per family. WWc is what survives barnaba's canonical
    # promotion failing, so it mixes genuine non-canonical cis-WW pairs with
    # A-U / C-G / G-U pairs that missed the H-bond or coplanarity thresholds.
    # Only the composition separates the two, and the split decides whether the
    # non-canonical count -- the INF-nwc denominator -- is real.
    if {"i_base", "j_base"}.issubset(df.columns):
        combo = df.apply(
            lambda r: "".join(sorted((str(r["i_base"]), str(r["j_base"])))), axis=1
        )
        print("\n-- base composition of the families that define the endpoint")
        for fam in ["WCc", "GUc", "WWc"]:
            sel = combo[lw == fam]
            if not len(sel):
                continue
            counts = sel.value_counts()
            print(f"\n{fam}  ({len(sel):,} pairs)")
            print(counts.head(10).to_string())
            if fam == "WWc":
                canon_like = int(counts.reindex(["AU", "CG", "GU"]).fillna(0).sum())
                print(f"  A-U / C-G / G-U within WWc: {canon_like:,} "
                      f"({canon_like / max(len(sel), 1):.1%})")
                print(f"  -> these are canonical pairs demoted by a threshold, "
                      f"not novel geometry")
                print(f"  genuinely non-canonical compositions: "
                      f"{len(sel) - canon_like:,}")
            else:
                expected = {"WCc": {"AU", "CG"}, "GUc": {"GU"}}[fam]
                odd = counts[~counts.index.isin(expected)]
                if len(odd):
                    print(f"  unexpected for {fam} (expected {sorted(expected)}): "
                          f"{int(odd.sum()):,} pairs across {len(odd)} compositions")

    if args.structures:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from rnareact.data.annotate_pairs import is_integrative

        root = Path(args.structures)
        present = set(df["source"].astype(str))
        hits = []
        for f in sorted(root.glob("*.cif")):
            if f.stem.upper() in present and is_integrative(f):
                hits.append(f.stem.upper())
        print(f"\n-- integrative/hybrid entries present in this table: {len(hits)}")
        if hits:
            n_rows = int(df["source"].astype(str).isin(hits).sum())
            print(f"   {n_rows:,} pairs ({n_rows/max(len(df),1):.2%}) come from them")
            print("   " + ", ".join(hits[:20]) + (" ..." if len(hits) > 20 else ""))
            print("   re-run annotate_pairs to exclude them, or filter on these")
            if args.write_curated:
                clean = df[~df["source"].astype(str).isin(hits)].copy()
                outp = Path(args.write_curated)
                outp.parent.mkdir(parents=True, exist_ok=True)
                if outp.suffix == ".parquet":
                    clean.to_parquet(outp, index=False)
                else:
                    clean.to_csv(outp, index=False)
                print(f"   wrote {len(clean):,} pairs "
                      f"({df['source'].nunique() - len(hits):,} structures) to {outp}")
        else:
            print("   none -- the table is free of computed-coordinate entries")

    print(f"\n-- pairs per structure")
    print(df.groupby("source").size().describe().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
