"""Transfer reactivity onto structure residues and emit the regression table.

Deenalattha et al. showed that chemical reactivity predicts specific
inter-atomic distances across a non-canonical pair: A-G from P-P (R^2 0.51,
n=122), C-A from O3'-C2' (0.51, n=48), C-C from O3'-OP2 (0.64, n=35). That is
the premise this project rests on, and it is testable at far larger n before
any structure module exists -- which is why it comes first.

Building it needs the correspondence between an RMDB construct and a structure
chain, not just the knowledge that they match. The construct carries synthesis
adapters, so position 37 of the construct is some residue of the chain and
which one depends on what the alignment skipped. ``align_mapping`` supplies
that correspondence; here it is used to put a reactivity value on each residue
and then on each end of every annotated pair.

Output: one row per (pair, trace), with the reactivity at both residues and in
a window around them, the atom-pair identity, and the measured distance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

WINDOW = 2


def as_array(value) -> np.ndarray:
    """Coerce a reactivity cell to floats.

    Parquet round-trips the list natively; CSV stores its repr, so a table
    written as CSV comes back with a string here. Both are valid outputs of
    the ingest step, so both have to parse.
    """
    if isinstance(value, np.ndarray):
        return value.astype(float, copy=False)
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=float)
    if isinstance(value, str):
        text = value.strip().strip("[]")
        if not text:
            return np.asarray([], dtype=float)
        out = []
        for tok in text.split(","):
            tok = tok.strip()
            try:
                out.append(float(tok))
            except ValueError:
                out.append(np.nan)
        return np.asarray(out, dtype=float)
    return np.asarray([], dtype=float)


def _read(p: Path):
    import pandas as pd
    if not p.exists():
        sys.exit(f"{p} not found")
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def residue_reactivity(construct: str, chain_seq: str,
                       values: np.ndarray) -> "dict[int, float]":
    """Reactivity per chain residue INDEX, through the local alignment."""
    from .join_benchmark import align_mapping

    mapping = align_mapping(construct, chain_seq)
    out: dict[int, float] = {}
    for qi, ti in mapping.items():
        if qi < len(values):
            v = values[qi]
            if np.isfinite(v):
                out[ti] = float(v)
    return out


def _window(react: "dict[int, float]", centre: int, width: int) -> list[float]:
    return [react.get(centre + d, np.nan)
            for d in range(-width, width + 1) if d != 0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", default="data/rmdb_structure_matches.parquet")
    ap.add_argument("--sequences", default="data/chain_sequences.parquet")
    ap.add_argument("--reactivity", default="data/reactivity.parquet")
    ap.add_argument("--pairs", default="data/pairs_curated.parquet")
    ap.add_argument("--clusters", default="data/match_clusters.parquet")
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--min-identity", type=float, default=0.98)
    ap.add_argument("--probes", default="dms,1m7,shape,bzcn,2a3,cmct,nmia",
                    help="probes to keep, comma separated")
    ap.add_argument("--deenalattha-only", action="store_true",
                    help="keep only pairs carrying one of the atom-pair "
                         "distances Deenalattha et al. regressed")
    ap.add_argument("--out", default="data/distance_regression.parquet")
    args = ap.parse_args(argv)

    import pandas as pd

    matches = _read(Path(args.matches))
    matches = matches[matches["identity"] >= args.min_identity]
    seqs = _read(Path(args.sequences))
    react = _read(Path(args.reactivity))
    pairs = _read(Path(args.pairs))

    probes = {p.strip().lower() for p in args.probes.split(",") if p.strip()}
    if "probe" in react:
        react = react[react["probe"].astype(str).str.lower().isin(probes)]
    print(f"matches {len(matches):,} | chains {len(seqs):,} | "
          f"traces {len(react):,} | pairs {len(pairs):,}")

    fam_of: dict[str, str] = {}
    cl = Path(args.clusters)
    if cl.exists():
        c = _read(cl)
        c = c[c["threshold"] == args.threshold]
        fam_of = dict(zip(c["source"].astype(str), c["family"].astype(str)))

    seq_by = {(str(r.source), str(r.chain)): r for r in seqs.itertuples()}
    react_by_entry: dict[str, list] = {}
    for r in react.itertuples():
        react_by_entry.setdefault(str(r.rmdb_id), []).append(r)

    pairs_by_chain: dict[tuple, "pd.DataFrame"] = {
        k: g for k, g in pairs.groupby(
            [pairs["source"].astype(str), pairs["i_chain"].astype(str)]
        )
    } if "i_chain" in pairs else {}
    if not pairs_by_chain:
        sys.exit("pair table lacks i_chain; re-run annotate_pairs")

    rows = []
    seen = 0
    for m in matches.itertuples():
        key = (str(m.source), str(m.chain))
        chain = seq_by.get(key)
        traces = react_by_entry.get(str(m.rmdb_id))
        chain_pairs = pairs_by_chain.get(key)
        if chain is None or not traces or chain_pairs is None:
            continue
        chain_seq = str(chain.sequence)
        resseq = [int(x) for x in str(chain.resseq).split(",") if x != ""]
        index_of = {rs: i for i, rs in enumerate(resseq)}

        for tr in traces:
            values = as_array(tr.reactivity)
            construct = str(tr.sequence).upper().replace("T", "U")
            if not len(values) or not construct:
                continue
            react_map = residue_reactivity(construct, chain_seq, values)
            if not react_map:
                continue
            seen += 1
            for pr in chain_pairs.itertuples():
                ii = index_of.get(int(pr.i_resseq))
                jj = index_of.get(int(pr.j_resseq))
                if ii is None or jj is None:
                    continue
                ri, rj = react_map.get(ii), react_map.get(jj)
                if ri is None or rj is None:
                    continue
                dpair = str(getattr(pr, "deenalattha_pair", "") or "")
                dist = getattr(pr, "deenalattha_distance", np.nan)
                if args.deenalattha_only and not dpair:
                    continue
                wi = _window(react_map, ii, WINDOW)
                wj = _window(react_map, jj, WINDOW)
                rows.append({
                    "source": str(pr.source), "chain": str(pr.i_chain),
                    "family": fam_of.get(str(pr.source), ""),
                    "rmdb_id": str(tr.rmdb_id), "trace": int(tr.trace),
                    "probe": str(tr.probe),
                    "i_resseq": int(pr.i_resseq), "j_resseq": int(pr.j_resseq),
                    "i_base": str(pr.i_base), "j_base": str(pr.j_base),
                    "lw": str(pr.lw or ""),
                    "react_i": ri, "react_j": rj,
                    "react_i_window": wi, "react_j_window": wj,
                    "atom_pair": dpair,
                    "distance": float(dist) if dist == dist else np.nan,
                    "P_P": float(getattr(pr, "P_P", np.nan)),
                    "C1p_C1p": float(getattr(pr, "C1p_C1p", np.nan)),
                })
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (df.to_parquet if out.suffix == ".parquet" else df.to_csv)(out, index=False)

    print(f"\n{len(df):,} rows from {seen:,} aligned traces -> {out}")
    if not len(df):
        print("nothing mapped: check --min-identity and that the reactivity "
              "table's rmdb_ids appear in the match table")
        return 0
    print(f"  structures {df['source'].nunique()}   "
          f"families {df['family'].nunique()}   "
          f"RMDB entries {df['rmdb_id'].nunique()}")
    have = df[df["atom_pair"].astype(str) != ""]
    print(f"\nDeenalattha pairs with a distance and both reactivities: "
          f"{len(have):,}")
    if len(have):
        print(have.groupby("atom_pair").agg(
            n=("distance", "size"),
            structures=("source", "nunique"),
            families=("family", "nunique"),
            median_distance=("distance", "median"),
        ).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
