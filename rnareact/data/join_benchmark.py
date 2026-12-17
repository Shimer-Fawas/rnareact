"""Match RMDB reactivity entries to PDB structures.

This is the step that decides how much supervision the project actually has.
Phase 1 produced pairs for ~2,100 structures and phase 2 produced reactivity
for ~600 probed entries, but neither number bounds training: only sequences
present in both do.

Matching is local, not global. RMDB constructs are synthesised with flanking
adapters -- the archive's own offsets run to -37 -- so the structured RNA is a
substring of the construct rather than the whole of it. A global identity would
score a true match as poor simply because of the adapters.

Because 2,000 chains against 600 constructs is 1.2M alignments, candidates are
prefiltered on shared k-mers and only those are aligned.

Subcommands:

``sequences``  extract one sequence per structure chain (slow; cached)
``match``      align RMDB constructs against those sequences
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

KMER = 12
MIN_SHARED_KMERS = 2
MIN_ALIGNED = 20
MIN_IDENTITY = 0.90


def chain_sequences(structures: Path, *, limit: int = 0) -> "list[dict]":
    """One record per RNA chain: its sequence and author numbering."""
    from ..structure import load_rna_chains

    files = sorted(structures.glob("*.cif")) + sorted(structures.glob("*.pdb"))
    if limit:
        files = files[:limit]
    out, failures = [], []
    for n, f in enumerate(files, 1):
        try:
            for chain in load_rna_chains(f, min_length=1):
                seq = "".join(r.name for r in chain.residues)
                if not seq:
                    continue
                out.append({
                    "source": f.stem.upper(),
                    "chain": chain.chain_id,
                    "length": len(seq),
                    "sequence": seq,
                    # Author numbering, so a match can be mapped back onto the
                    # residues the pair table is keyed by.
                    "resseq": ",".join(str(r.resseq) for r in chain.residues),
                })
        except (Exception, SystemExit) as exc:  # noqa: BLE001
            failures.append((f.name, f"{type(exc).__name__}: {exc}"))
        if n % 200 == 0:
            print(f"  {n}/{len(files)} files, {len(out)} chains", flush=True)
    if failures:
        print(f"  {len(failures)} files failed", file=sys.stderr)
    return out


def _kmers(seq: str, k: int = KMER) -> set[str]:
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def align_mapping(query: str, target: str) -> "dict[int, int]":
    """Map query positions to target positions through a local alignment.

    Transferring reactivity needs the correspondence itself, not just a score:
    an RMDB construct's position 37 is some residue of the chain, and which one
    depends on the adapters the alignment skipped. Columns where either side is
    a gap are left out, so a mapped position always has a residue under it.
    """
    import biotite.sequence as seq_mod
    import biotite.sequence.align as align

    try:
        q = seq_mod.NucleotideSequence(query.replace("U", "T"))
        t = seq_mod.NucleotideSequence(target.replace("U", "T"))
    except Exception:  # noqa: BLE001 - non-standard letters such as X
        return {}
    matrix = align.SubstitutionMatrix.std_nucleotide_matrix()
    alignments = align.align_optimal(q, t, matrix, local=True, max_number=1)
    if not alignments:
        return {}
    trace = alignments[0].trace
    return {int(a): int(b) for a, b in trace if a >= 0 and b >= 0}


def _local_align(query: str, target: str):
    """Smith-Waterman. Returns (identity, aligned_length, target_start)."""
    import biotite.sequence as seq_mod
    import biotite.sequence.align as align

    try:
        q = seq_mod.NucleotideSequence(query.replace("T", "U").replace("U", "T"))
        t = seq_mod.NucleotideSequence(target.replace("T", "U").replace("U", "T"))
    except Exception:  # noqa: BLE001 - non-standard letters such as X
        return 0.0, 0, -1
    matrix = align.SubstitutionMatrix.std_nucleotide_matrix()
    alignments = align.align_optimal(q, t, matrix, local=True, max_number=1)
    if not alignments:
        return 0.0, 0, -1
    a = alignments[0]
    identity = align.get_sequence_identity(a)
    trace = a.trace
    aligned = int((trace[:, 0] >= 0).sum())
    tcol = trace[:, 1]
    tstart = int(tcol[tcol >= 0][0]) if (tcol >= 0).any() else -1
    return float(identity), aligned, tstart


def match(chains: "list[dict]", entries: "list[dict]", *,
          min_identity: float = MIN_IDENTITY,
          min_aligned: int = MIN_ALIGNED) -> "list[dict]":
    """Align each RMDB construct to the structure chains that share k-mers."""
    index: dict[str, set[int]] = defaultdict(set)
    for i, c in enumerate(chains):
        for km in _kmers(c["sequence"]):
            index[km].add(i)

    rows = []
    for n, e in enumerate(entries, 1):
        construct = (e.get("sequence") or "").upper().replace("T", "U")
        if len(construct) < min_aligned or set(construct) <= {"X"}:
            continue
        votes: dict[int, int] = defaultdict(int)
        for km in _kmers(construct):
            for i in index.get(km, ()):
                votes[i] += 1
        for i, shared in sorted(votes.items(), key=lambda kv: -kv[1]):
            if shared < MIN_SHARED_KMERS:
                continue
            c = chains[i]
            identity, aligned, tstart = _local_align(construct, c["sequence"])
            if aligned < min_aligned or identity < min_identity:
                continue
            rows.append({
                "rmdb_id": e["rmdb_id"],
                "rmdb_name": e.get("name", ""),
                "probe": e.get("modifiers", ""),
                "source": c["source"],
                "chain": c["chain"],
                "identity": round(identity, 4),
                "aligned": aligned,
                "chain_length": c["length"],
                "construct_length": len(construct),
                "chain_start": tstart,
                "shared_kmers": shared,
            })
        if n % 50 == 0:
            print(f"  {n}/{len(entries)} entries, {len(rows)} matches", flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sequences", help="extract chain sequences (cached)")
    s.add_argument("--structures", default="data/structures")
    s.add_argument("--out", default="data/chain_sequences.parquet")
    s.add_argument("--limit", type=int, default=0)

    m = sub.add_parser("match", help="align RMDB constructs to chains")
    m.add_argument("--sequences", default="data/chain_sequences.parquet")
    m.add_argument("--catalogue", default="data/rmdb_catalogue.parquet")
    m.add_argument("--out", default="data/rmdb_structure_matches.parquet")
    m.add_argument("--pairs", default="data/pairs_curated.parquet",
                   help="pair table, to report how much non-canonical "
                        "geometry the matched structures actually carry")
    m.add_argument("--one-dimensional", action="store_true", default=True)
    m.add_argument("--min-identity", type=float, default=MIN_IDENTITY)
    m.add_argument("--limit", type=int, default=0)

    args = ap.parse_args(argv)
    import pandas as pd

    def read(p: Path):
        return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)

    def write(df, p: Path):
        p.parent.mkdir(parents=True, exist_ok=True)
        (df.to_parquet if p.suffix == ".parquet" else df.to_csv)(p, index=False)

    if args.cmd == "sequences":
        recs = chain_sequences(Path(args.structures), limit=args.limit)
        df = pd.DataFrame(recs)
        write(df, Path(args.out))
        print(f"{len(df)} chains from {df['source'].nunique()} structures "
              f"-> {args.out}")
        print(df["length"].describe().to_string())
        return 0

    if args.cmd == "match":
        seqs = Path(args.sequences)
        cat = Path(args.catalogue)
        for p in (seqs, cat):
            if not p.exists():
                sys.exit(f"{p} not found")
        chains = read(seqs).to_dict("records")
        entries = read(cat)
        if args.one_dimensional and "one_dimensional" in entries:
            entries = entries[entries["one_dimensional"]]
        if args.limit:
            entries = entries.head(args.limit)
        print(f"matching {len(entries)} RMDB entries against {len(chains)} chains")
        rows = match(chains, entries.to_dict("records"),
                     min_identity=args.min_identity)
        df = pd.DataFrame(rows)
        write(df, Path(args.out))

        print(f"\n{len(df)} matches -> {args.out}")
        if not len(df):
            print("no matches: widen --min-identity or check the inputs")
            return 0
        print(f"  distinct RMDB entries matched: {df['rmdb_id'].nunique()}")
        print(f"  distinct structures matched:   {df['source'].nunique()}")
        print("\nidentity:")
        print(df["identity"].describe().to_string())
        print("\naligned length:")
        print(df["aligned"].describe().to_string())

        pairs = Path(args.pairs)
        if pairs.exists():
            pdf = read(pairs)
            matched = set(df["source"])
            sel = pdf[pdf["source"].isin(matched)]
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from rnareact.eval.metrics import ANY_CIS_WW, CANONICAL_BASES, WOBBLE_BASES

            complementary = {"".join(sorted(b))
                             for b in CANONICAL_BASES | WOBBLE_BASES}
            lw = sel["lw"].fillna("").astype(str)
            combo = (sel["i_base"].astype(str) + sel["j_base"].astype(str)).map(
                lambda t: "".join(sorted(t)))
            canon = lw.isin(ANY_CIS_WW) & combo.isin(complementary)
            nc = (~canon) & (~lw.isin({"XXX", ""}))
            print(f"\n-- geometry inside matched structures")
            print(f"pairs           {len(sel):,}")
            print(f"non-canonical   {int(nc.sum()):,}")
            print(f"structures with >=10 non-canonical: "
                  f"{int((sel.assign(_nc=nc).groupby('source')['_nc'].sum() >= 10).sum()):,}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
