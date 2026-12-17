#!/usr/bin/env python3
"""Reproduce the reactivity-to-distance analysis end to end.

    python scripts/run_distance_analysis.py

Writes to --outdir: motif table, leakage evidence, variance decomposition,
leave-one-out results with matched controls, and the summary figure.

The question is whether reactivity predicts the inter-atomic distance across a
non-canonical pair well enough, and transferably enough, to condition a
structure model on. The analysis answers it in four steps, each of which
changed the answer:

1. Aggregate repeats. 2,074 rows are 686 distinct pairs.
2. Detect leakage. 59 sequence families are 9 distinct molecules.
3. Fit with folds over molecules, against matched shuffled controls.
4. Condition on sequence motif, which turns out to explain most of the
   distance variance by itself and not to transfer between molecules.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rnareact.data.motif_context import (  # noqa: E402
    add_motifs, structure_index, validate_against)
from rnareact.eval.distance_regression import (  # noqa: E402
    FEATURES, aggregate_pairs, leave_one_group_out, motif_baseline,
    motif_transferability, shuffled_control, variance_explained_by_motif)
from rnareact.eval.leakage import (  # noqa: E402
    leakage_summary, merge_same_molecule, overlap_report)


def _read(p: Path):
    import pandas as pd
    if not p.exists():
        sys.exit(f"{p} not found")
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def _write(df, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    (df.to_parquet if p.suffix == ".parquet" else df.to_csv)(p, index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regression", default="data/distance_regression.parquet")
    ap.add_argument("--structures", default="data/structures")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--figure", default="results/leakage.png")
    ap.add_argument("--skip-figure", action="store_true")
    ap.add_argument("--min-frame-agreement", type=float, default=0.99,
                    help="abort if the parsed context disagrees with the pair "
                         "table's own bases more often than this allows")
    args = ap.parse_args(argv)

    import pandas as pd

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    reg = _read(Path(args.regression))
    print(f"{len(reg):,} rows from {reg['source'].nunique()} structures")

    # 1 -- sequence context, and proof it is in the same frame as the pairs
    ok_i, ok_j = validate_against(reg, args.structures)
    print(f"\nresidue numbering agrees with the pair table: "
          f"i {ok_i:.1%}, j {ok_j:.1%}")
    if min(ok_i, ok_j) < args.min_frame_agreement:
        n_found = len(structure_index(args.structures))
        print(
            f"\nSTOPPING: the sequence context is not in the same residue frame "
            f"as the pair table ({ok_i:.1%} / {ok_j:.1%} agreement).\n"
            f"Every motif built from it would be shifted, and the variance "
            f"decomposition would report a number that means nothing.\n"
            f"  structure files found in {args.structures}: {n_found}\n"
            f"  structures named in the table: {reg['source'].nunique()}\n"
            + ("  -> no structure files were matched at all; check the path.\n"
               if n_found == 0 else
               "  -> files are present but their residue numbering disagrees.\n")
            + "Pass --min-frame-agreement 0 to run anyway.",
            file=sys.stderr)
        return 2
    reg = add_motifs(reg, args.structures)

    # 2 -- aggregate repeats
    agg = aggregate_pairs(reg)
    print(f"\n{len(reg):,} rows -> {agg['pair_id'].nunique():,} distinct "
          f"structural pairs, {len(agg):,} (pair, probe) observations")

    # 3 -- leakage
    ev = overlap_report(agg)
    groups = merge_same_molecule(agg)
    agg["group"] = agg["family"].astype(str).map(groups)
    summary = leakage_summary(agg)
    print(f"\nsequence families {summary['families']} -> "
          f"distinct molecules {summary['molecules']} "
          f"(largest group holds {summary['largest_group']} families)")
    if len(ev):
        near = ev[(ev["jaccard"] > 0.5) & (ev["median_abs_distance_diff"] < 0.5)]
        print(f"  {len(near)} of {len(ev)} family pairs share >50% of their "
              f"residue pairs and agree on distance to under 0.5 A")
    _write(ev, out / "leakage_evidence.csv")
    _write(agg, out / "aggregated_pairs.parquet")

    # 4 -- variance the motif alone explains
    ve = variance_explained_by_motif(agg)
    mb = motif_baseline(agg)
    print("\nwhat the sequence motif alone buys:")
    print(f"  {'':<9} {'naive':>8} {'cross-validated':>16} {'MAE':>8} {'SD':>7}")
    for ap_name, v in sorted(ve.items()):
        b = mb.get(ap_name, {})
        print(f"  {ap_name:<9} {v['explained_by_motif']:>7.1%} "
              f"{b.get('cv_R2', float('nan')):>16.3f} "
              f"{b.get('MAE', float('nan')):>7.2f} A "
              f"{b.get('distance_sd', float('nan')):>5.2f} A")
    print("  naive counts a motif seen once as perfectly explained; "
          "cross-validated\n  predicts a held-out pair from the others "
          "sharing its motif.")

    # 5 -- the fits, by family and by molecule, each against its own control
    rows = []
    for atom_pair, d in agg.groupby("atom_pair"):
        d = d.copy()
        d["motif_code"] = pd.factorize(d["motif"])[0]
        rec = {"atom_pair": str(atom_pair), "n": len(d),
               "families": d["family"].nunique(), "molecules": d["group"].nunique()}
        by_fam = leave_one_group_out(d, FEATURES, group_col="family")
        by_mol = leave_one_group_out(d, FEATURES, group_col="group")
        ctrl = shuffled_control(d, FEATURES, group_col="group")
        motif_only = leave_one_group_out(d, ("motif_code",), group_col="group")
        both = leave_one_group_out(d, ("motif_code",) + FEATURES, group_col="group")
        rec.update({
            "R2_by_family": by_fam["pooled_R2"],
            "R2_by_molecule": by_mol["pooled_R2"],
            "shuffled_mean": ctrl["mean"], "shuffled_sd": ctrl["sd"],
            "R2_motif_only": motif_only["pooled_R2"],
            "R2_motif_plus_reactivity": both["pooled_R2"],
        })
        rows.append(rec)
        if str(atom_pair) == "P-P":
            _write(pd.DataFrame(by_fam["per_fold"]), out / "per_family_r2.csv")
    res = pd.DataFrame(rows).sort_values("n", ascending=False)
    pd.set_option("display.width", 220)
    print("\nleave-one-out R^2 (gradient boosting):")
    print(res.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    _write(res, out / "regression_results.csv")

    # 6 -- can a motif vocabulary transfer at all?
    tr = motif_transferability(agg)
    print(f"\nmotifs: {tr['motifs']}, of which {tr['in_one_molecule']} occur in "
          f"a single molecule; {tr['rows_with_transferable_motif']} of "
          f"{tr['rows_total']} rows carry a motif seen in more than one")
    (out / "summary.json").write_text(json.dumps(
        {"leakage": {k: v for k, v in summary.items() if k != "merged_groups"},
         "variance_explained_by_motif": ve, "motif_baseline": mb,
         "motif_transfer": tr}, indent=2))

    if not args.skip_figure:
        from rnareact.eval.figures import leakage_figure
        path = leakage_figure(agg, ev, res, Path(args.figure))
        print(f"\nfigure -> {path}")
    print(f"tables -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
