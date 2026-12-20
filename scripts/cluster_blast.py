#!/usr/bin/env python3
"""Cluster chains by BLAST identity, because cd-hit misses exact duplicates.

``cluster_matches.py`` uses cd-hit-est, which is the field's usual homology
control for RNA structure benchmarks. On this dataset it failed: 84 of 148
test chains in the leaked bin matched a training chain of the SAME length with
every base identical -- 21 nt against 21 nt -- and cd-hit at 90% put them in
different families anyway. A further 42 were short chains wholly contained in
a longer training chain, which cd-hit declines to cluster by its own
definition (it scores identity against the longer sequence, so a 21-nt chain
inside a 70-nt one reads as 30% identical) even though the model has seen that
exact sequence.

Three over-crystallised oligos -- the bacterial 16S A-site construct among
them -- absorbed 81 of those 148 chains and carried roughly 80% of the
measured non-canonical recovery.

So identity here is counted over the query (nident / qlen) and two chains are
linked when EITHER covers the other at the threshold. That is deliberately
more aggressive than cd-hit: for leakage, a test sequence contained in a
training sequence is leaked whichever is longer.

    python3 scripts/cluster_blast.py --sequences data/chain_sequences.parquet \\
        --threshold 0.9 --out data/structure_clusters_blast.parquet

Writes the schema split_orphan.py reads, so it is a drop-in replacement:
threshold, chain_key, source, family.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def read(path: Path):
    import pandas as pd
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


class Union:
    """Union-find with a deterministic representative: the smallest label."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo

    def groups(self) -> dict[str, str]:
        return {name: self.find(name) for name in self.parent}


def blast_pairs(seqs: dict[str, str], threshold: float, *,
                word_size: int = 7, threads: int = 4) -> list[tuple[str, str]]:
    """Chain pairs where either sequence is >= threshold covered by the other.

    Identity is nident / qlen, so it is asymmetric; BLAST reports both
    directions in an all-against-all run and either one linking is enough.
    """
    for exe in ("makeblastdb", "blastn"):
        if shutil.which(exe) is None:
            sys.exit(f"{exe} is not on PATH: conda install -c bioconda blast")

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        fasta = d / "all.fa"
        with fasta.open("w") as fh:
            for name, seq in seqs.items():
                fh.write(f">{name}\n{seq.upper().replace('U', 'T')}\n")
        make = subprocess.run(
            ["makeblastdb", "-in", str(fasta), "-dbtype", "nucl",
             "-out", str(d / "db")], capture_output=True, text=True)
        if make.returncode != 0:
            sys.exit(f"makeblastdb failed: {make.stderr.strip()[:300]}")
        proc = subprocess.run(
            ["blastn", "-query", str(fasta), "-db", str(d / "db"),
             "-outfmt", "6 qseqid sseqid nident qlen", "-evalue", "10",
             "-word_size", str(word_size), "-dust", "no",
             "-max_target_seqs", "2000", "-num_threads", str(threads)],
            capture_output=True, text=True)
        if proc.returncode != 0:
            sys.exit(f"blastn failed: {proc.stderr.strip()[:300]}")

        pairs = []
        for line in proc.stdout.splitlines():
            fields = line.split("\t")
            if len(fields) < 4:
                continue
            query, subject, nident, qlen = fields[:4]
            if query == subject or query not in seqs or subject not in seqs:
                continue
            if int(qlen) and int(nident) / int(qlen) >= threshold:
                pairs.append((query, subject))
        return pairs


def cluster(seqs: dict[str, str], threshold: float, **kw) -> dict[str, str]:
    union = Union()
    for name in seqs:
        union.find(name)
    for a, b in blast_pairs(seqs, threshold, **kw):
        union.union(a, b)
    return union.groups()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", default="data/chain_sequences.parquet")
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--min-length", type=int, default=20)
    ap.add_argument("--word-size", type=int, default=7)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="data/structure_clusters_blast.parquet")
    args = ap.parse_args(argv)

    import pandas as pd

    frame = read(Path(args.sequences))
    frame = frame[frame["sequence"].astype(str).str.len() >= args.min_length]
    seqs = {f"{r.source}_{r.chain}": str(r.sequence)
            for r in frame.itertuples(index=False)}
    if not seqs:
        sys.exit("no chains to cluster")
    print(f"clustering {len(seqs)} chains from "
          f"{frame['source'].nunique()} structures at "
          f"{args.threshold:.0%} query-coverage identity", flush=True)

    assignment = cluster(seqs, args.threshold, word_size=args.word_size,
                         threads=args.threads)
    families = pd.Series(assignment)
    sizes = families.value_counts()
    print(f"families: {families.nunique()}   largest {int(sizes.iloc[0])} "
          f"chains   singletons {int((sizes == 1).sum())}")
    print("biggest families:")
    for rep, n in sizes.head(6).items():
        print(f"  {rep:<24} {n}")

    rows = [{"threshold": args.threshold, "chain_key": name,
             "source": name.rsplit("_", 1)[0], "family": rep}
            for name, rep in assignment.items()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame_out = pd.DataFrame(rows)
    (frame_out.to_parquet if out.suffix == ".parquet"
     else frame_out.to_csv)(out, index=False)
    print(f"\nassignments -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
