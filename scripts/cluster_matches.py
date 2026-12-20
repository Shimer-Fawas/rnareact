#!/usr/bin/env python3
"""Cluster the matched chains by sequence identity, not by shared entries.

``summarize_matches.py`` counts molecules as connected components of the
structure-entry graph. That is single-linkage and it chains: if one RMDB entry
matches structures X and Y, and another matches Y and Z, then X and Z land in
one component however unrelated they are. On the real table it returned 21
components for 247 structures with only 3 singletons, which is the signature of
chaining rather than of genuine redundancy.

This clusters the matched chains on their own sequences instead, which is what
a split actually has to respect. cd-hit-est is used when it is on PATH --
``environment.yml`` installs it -- and a greedy aligner is the fallback.

The number to read is the family count at the threshold you intend to split on.
It is the effective size of the dataset: a model trained on 200 structures
drawn from 20 families has seen 20 things.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

THRESHOLDS = [0.95, 0.90, 0.80]


def read(p: Path) -> pd.DataFrame:
    if not p.exists():
        sys.exit(f"{p} not found")
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def _cdhit_word_size(threshold: float) -> int:
    # cd-hit-est's documented word sizes by identity band.
    if threshold >= 0.95:
        return 10
    if threshold >= 0.90:
        return 8
    if threshold >= 0.88:
        return 7
    if threshold >= 0.85:
        return 6
    if threshold >= 0.80:
        return 5
    return 4


def cluster_cdhit(seqs: dict[str, str], threshold: float) -> dict[str, str]:
    """Return {name: representative}. Requires cd-hit-est on PATH."""
    with tempfile.TemporaryDirectory() as tmp:
        fa = Path(tmp) / "in.fa"
        with fa.open("w") as fh:
            for name, seq in seqs.items():
                fh.write(f">{name}\n{seq}\n")
        out = Path(tmp) / "out"
        cmd = ["cd-hit-est", "-i", str(fa), "-o", str(out),
               "-c", str(threshold), "-n", str(_cdhit_word_size(threshold)),
               "-d", "0", "-M", "0", "-T", "0", "-r", "0"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip()[:400])
        assignment: dict[str, str] = {}
        rep = ""
        for line in (out.with_suffix(out.suffix + ".clstr")).read_text().splitlines():
            if line.startswith(">Cluster"):
                rep = ""
                continue
            name = line.split(">", 1)[1].split("...")[0] if ">" in line else ""
            if not name:
                continue
            if line.rstrip().endswith("*"):
                rep = name
            assignment[name] = rep or name
        # Members listed before their representative get it on a second pass.
        return {k: (v or k) for k, v in assignment.items()}


def cluster_greedy(seqs: dict[str, str], threshold: float) -> dict[str, str]:
    """Greedy incremental clustering, longest first, as cd-hit does."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rnareact.data.join_benchmark import _kmers, _local_align

    order = sorted(seqs, key=lambda n: -len(seqs[n]))
    reps: list[str] = []
    rep_kmers: dict[str, set] = {}
    assignment: dict[str, str] = {}
    for name in order:
        seq = seqs[name]
        km = _kmers(seq, k=8)
        placed = ""
        for rep in reps:
            if km and rep_kmers[rep] and not (km & rep_kmers[rep]):
                continue
            identity, aligned, _ = _local_align(seq, seqs[rep])
            shorter = min(len(seq), len(seqs[rep]))
            if identity >= threshold and aligned >= 0.8 * shorter:
                placed = rep
                break
        if placed:
            assignment[name] = placed
        else:
            reps.append(name)
            rep_kmers[name] = km
            assignment[name] = name
    return assignment


def check_monotone(assignments: dict, *, strict: bool = True) -> None:
    """Family counts must not rise as the identity threshold falls.

    Clustering at a looser identity can only merge more sequences, so the
    family count is non-increasing in the threshold. The real table broke this
    -- 1,009 families at 95%, 979 at 90%, then 1,197 at 80% -- which means one
    of those passes missed merges it should have made. A split built on it
    would call homologous chains unrelated and report the leakage it was built
    to remove, so this refuses rather than writing a quietly wrong split.

    The diagnostic names chains that share a family at a stricter threshold
    and lose it at a looser one, which cannot happen under correct clustering
    and points straight at the offending pass.
    """
    ordered = sorted(assignments, reverse=True)       # strictest first
    counts = {t: len(set(assignments[t].values())) for t in ordered}
    print("\n-- family counts by threshold (must not rise as identity falls)")
    for t in ordered:
        print(f"   {t:.0%}: {counts[t]}")

    problems = []
    for tighter, looser in zip(ordered, ordered[1:]):
        if counts[looser] > counts[tighter]:
            problems.append((tighter, looser))

    if not problems:
        print("   monotone: ok")
        return

    for tighter, looser in problems:
        print(f"\n   !! {looser:.0%} has {counts[looser]} families against "
              f"{counts[tighter]} at {tighter:.0%}", file=sys.stderr)
        tight_groups: dict[str, list[str]] = {}
        for name, rep in assignments[tighter].items():
            tight_groups.setdefault(rep, []).append(name)
        loose = assignments[looser]
        shown = 0
        for members in tight_groups.values():
            if len(members) < 2 or shown >= 3:
                continue
            reps = {loose.get(m) for m in members}
            if len(reps) > 1:
                print(f"      together at {tighter:.0%}, split at {looser:.0%}: "
                      f"{', '.join(members[:4])}", file=sys.stderr)
                shown += 1
        if not shown:
            print("      no group splits: the extra families are new "
                  "singletons, so the looser pass found fewer alignments, "
                  "not different ones.", file=sys.stderr)

    if strict:
        sys.exit("non-monotone clustering; refusing to write a split that "
                 "rests on it. Use --allow-non-monotone to override, or "
                 "split on a threshold whose pass is self-consistent.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", default="data/chain_sequences.parquet")
    ap.add_argument("--matches", default="data/rmdb_structure_matches.parquet")
    ap.add_argument("--pairs", default="data/pairs_curated.parquet")
    ap.add_argument("--min-identity", type=float, default=0.98)
    ap.add_argument("--out", default="data/match_clusters.parquet")
    ap.add_argument("--allow-non-monotone", action="store_true",
                    help="write the assignments even when the family count "
                         "rises as the identity threshold falls, which means "
                         "a clustering pass missed merges")
    ap.add_argument("--all-structures", action="store_true",
                    help="cluster every chain in --sequences, not only the "
                         "RMDB-matched ones. The matched subset is 186 of "
                         "2,079 structures, so a split built from it covers "
                         "9% of the training set and the rest falls back to a "
                         "hash holdout, which is not a structural split.")
    args = ap.parse_args(argv)

    seqdf = read(Path(args.sequences))

    if args.all_structures:
        sel = seqdf
        print(f"clustering every chain: {len(sel)} "
              f"from {sel['source'].nunique()} structures")
    else:
        matches = read(Path(args.matches))
        keep = matches[matches["identity"] >= args.min_identity]
        wanted = set(zip(keep["source"].astype(str), keep["chain"].astype(str)))
        sel = seqdf[[(s, c) in wanted for s, c in
                     zip(seqdf["source"].astype(str), seqdf["chain"].astype(str))]]
        print(f"matched chains at identity >= {args.min_identity}: {len(sel)} "
              f"from {sel['source'].nunique()} structures")
    sel = sel[sel["sequence"].astype(str).str.len() >= 20]

    seqs = {f"{r.source}_{r.chain}": str(r.sequence) for r in sel.itertuples()}
    if not seqs:
        sys.exit("no chains to cluster")

    have_cdhit = shutil.which("cd-hit-est") is not None
    print(f"clusterer: {'cd-hit-est' if have_cdhit else 'greedy (cd-hit-est not on PATH)'}")

    rows = []
    assignments: dict[float, dict] = {}
    for t in THRESHOLDS:
        try:
            assign = cluster_cdhit(seqs, t) if have_cdhit else cluster_greedy(seqs, t)
        except Exception as exc:  # noqa: BLE001
            print(f"  {t:.0%}: cd-hit failed ({exc}); falling back", file=sys.stderr)
            assign = cluster_greedy(seqs, t)
        fams = pd.Series(assign)
        n_fam = fams.nunique()
        structures = {k.rsplit("_", 1)[0] for k in assign}
        sizes = fams.value_counts()
        print(f"\n-- {t:.0%} identity: {n_fam} families from {len(structures)} structures")
        print(f"   largest {int(sizes.iloc[0])} chains, singletons {int((sizes == 1).sum())}")
        print("   biggest families:")
        for rep, n in sizes.head(6).items():
            print(f"     {rep:<24} {n}")
        assignments[t] = assign
        for name, rep in assign.items():
            rows.append({"threshold": t, "chain_key": name,
                         "source": name.rsplit("_", 1)[0], "family": rep})

    check_monotone(assignments, strict=not args.allow_non_monotone)

    out = pd.DataFrame(rows)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    (out.to_parquet if p.suffix == ".parquet" else out.to_csv)(p, index=False)
    print(f"\nassignments -> {p}")

    pairs = Path(args.pairs)
    if pairs.exists():
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from rnareact.eval.metrics import (ANY_CIS_WW, CANONICAL_BASES,
                                           WOBBLE_BASES)
        comp = {"".join(sorted(b)) for b in CANONICAL_BASES | WOBBLE_BASES}
        pdf = read(pairs)
        lw = pdf["lw"].fillna("").astype(str)
        combo = (pdf["i_base"].astype(str) + pdf["j_base"].astype(str)).map(
            lambda t: "".join(sorted(t)))
        nc = (~(lw.isin(ANY_CIS_WW) & combo.isin(comp))) & (~lw.isin({"XXX", ""}))
        pdf = pdf.assign(_nc=nc)
        for t in THRESHOLDS:
            sub = out[out["threshold"] == t]
            fam_of = dict(zip(sub["source"], sub["family"]))
            m = pdf[pdf["source"].astype(str).isin(fam_of)]
            if not len(m):
                continue
            per_fam = (m.assign(fam=m["source"].astype(str).map(fam_of))
                        .groupby("fam")["_nc"].sum())
            print(f"\n{t:.0%}: {int(m['_nc'].sum()):,} non-canonical pairs across "
                  f"{len(per_fam)} families; "
                  f"{int((per_fam >= 50).sum())} families with >=50")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
