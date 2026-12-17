"""Annotate base pairs in a set of RNA structures.

Emits one row per detected base pair with its Leontis-Westhof family and the
interatomic distances Deenalattha et al. 2026 regressed against DMS
reactivity. That table is the supervision target for the auxiliary geometric
heads and the input to INF-nwc scoring.

Leontis-Westhof typing comes from an external annotator, because classifying
the twelve families correctly is its own research problem and both available
tools do it well:

* ``--annotator dssr``    -- x3dna-dssr, the reference implementation
* ``--annotator barnaba`` -- Barnaba, pip-installable and open
* ``--annotator builtin`` -- geometry only: finds the pairs but leaves ``lw``
  empty. Enough for INF (which scores the network) but **not** for INF-nwc or
  LW recovery, which need the family. The CLI refuses to write an
  ``lw``-dependent table in this mode unless you pass ``--allow-untyped``.

    python -m rnareact.data.annotate_pairs \
        --structures data/structures --out data/pairs.parquet --annotator dssr
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from rnareact.structure import (
    RnaChain,
    detect_base_pairs,
    load_rna_chains,
    pair_atom_distances,
)

#: DSSR writes LW families as cWW/tHS/...; Barnaba writes WCc/GUc/... plus its
#: own two-letter codes. We keep whatever the tool emits and let
#: rnareact.eval.metrics reconcile the two vocabularies.
ANNOTATORS = ("dssr", "barnaba", "builtin")


def pair_key(chain_id: str, resseq: int, insertion: str = "") -> tuple[str, int, str]:
    """The one key format shared by every annotator and by ``annotate_chain``.

    Chain, author number and insertion code are all needed: the chain
    distinguishes residue 13 of chain A from residue 13 of chain B, and the
    insertion code distinguishes 20 from 20A. Both sides of the lookup must
    build this the same way -- a silent mismatch here types nothing at all,
    which is what ``test_pair_key_agrees_with_annotate_chain`` guards.
    """
    return (str(chain_id), int(resseq), str(insertion or "").strip())


def _dssr_pairs(cif: Path, exe: str) -> dict[tuple[tuple[str, int, str], tuple[str, int, str]], str]:
    """Run x3dna-dssr and return {(res_key_i, res_key_j): lw_family}."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "dssr.json"
        subprocess.run(
            [exe, f"--input={cif}", f"--output={out}", "--json", "--more"],
            check=True, capture_output=True, text=True,
        )
        data = json.loads(out.read_text())
    pairs: dict = {}
    for p in data.get("pairs", []):
        try:
            i = _parse_dssr_id(p["nt1"])
            j = _parse_dssr_id(p["nt2"])
        except (KeyError, ValueError):
            continue
        lw = p.get("LW") or p.get("lw") or ""
        pairs[tuple(sorted((i, j)))] = lw
    return pairs


def _parse_dssr_id(nt: str) -> tuple[str, int, str]:
    """DSSR nt ids look like ``A.G10``, ``A.PSU39`` or ``B.G20^A``.

    Returns a :func:`pair_key`, chain included -- dropping the chain would
    merge residue 10 of chain A with residue 10 of chain B.
    """
    chain, _, tail = nt.partition(".")
    if not tail:
        chain, tail = "", nt
    # DSSR writes an insertion code after a caret, or as a trailing letter.
    body, caret, after = tail.partition("^")
    digits = "".join(c for c in body if c.isdigit() or c == "-")
    if not digits:
        raise ValueError(f"cannot parse DSSR residue id: {nt!r}")
    if caret:
        insertion = after.strip()[:1]
    else:
        trailing = body[len(body.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")):]
        insertion = trailing if len(trailing) == 1 else ""
    return pair_key(chain, int(digits), insertion)


def _barnaba_pairs(cif: Path, log=None) -> dict[tuple[tuple[str, int, str], tuple[str, int, str]], str]:
    """Run Barnaba's annotator. Returns the same mapping as ``_dssr_pairs``.

    Barnaba goes through mdtraj, which cannot read mmCIF, so the structure is
    converted to PDB first and the identifiers are mapped back (see
    ``cif_to_pdb``). Barnaba reports residues as ``RESNAME_RESNUM_CHAININDEX``
    against the converted file, so both the number and the chain have to be
    translated -- keying on the number alone would merge residue 13 of chain A
    with residue 13 of chain B.
    """
    import contextlib
    import io
    import tempfile

    import barnaba as bb

    from .cif_to_pdb import cif_to_pdb

    # Barnaba narrates every file and every modified nucleotide to stderr. Over
    # 2169 structures that buries the progress lines, so it goes to a log.
    sink = log if log is not None else io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        pdb_path = Path(tmp) / f"{cif.stem}.pdb"
        mapping = cif_to_pdb(cif, pdb_path)
        sink.write(f"=== {cif.name}\n")
        with contextlib.redirect_stderr(sink):
            stackings, pairings, res = bb.annotate(str(pdb_path))

    out: dict = {}
    # barnaba returns one frame per model; take the first.
    idx_pairs, families = pairings[0]
    for (a, b), fam in zip(idx_pairs, families):
        key_a = _parse_barnaba_res(res[a], mapping)
        key_b = _parse_barnaba_res(res[b], mapping)
        if key_a is None or key_b is None:
            continue
        out[tuple(sorted((key_a, key_b)))] = fam
    return out


def _parse_barnaba_res(label: str, mapping=None) -> tuple[str, int, str] | None:
    """Translate a barnaba label (``G_10_0``) to a :func:`pair_key`.

    The trailing field is a chain INDEX into the converted PDB, not a chain id,
    and the residue number is the converted file's sequential numbering, so
    both are translated through ``mapping`` back to author identifiers.
    """
    parts = label.split("_")
    nums = [part for part in parts[1:] if part.lstrip("-").isdigit()]
    if not nums:
        raise ValueError(f"cannot parse barnaba residue label: {label!r}")

    resid = int(nums[0])
    if mapping is None:
        return pair_key("", resid, "")

    chain_index = int(nums[1]) if len(nums) > 1 else 0
    letter = mapping.chain_at(chain_index)
    if letter is None:
        return None
    original = mapping.original(letter, resid)
    if original is None:
        return None
    orig_chain, orig_resid, orig_ins, _name = original
    return pair_key(orig_chain, orig_resid, orig_ins)


def is_integrative(path: Path) -> bool:
    """True for an mmCIF carrying ``ihm_*`` categories.

    Checked by reading the categories only, without building coordinates, so
    it costs little per file.
    """
    if path.suffix.lower() not in {".cif", ".mmcif", ".bcif"}:
        return False
    try:
        import biotite.structure.io.pdbx as pdbx

        block = pdbx.CIFFile.read(str(path)).block
        return any(str(k).startswith("ihm_") for k in block.keys())
    except Exception:  # noqa: BLE001 - a parse problem is not our verdict here
        return False


def _write_table(df, path: Path) -> None:
    """Write parquet or CSV by the path's own suffix."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def annotate_structure(
    chains: list,
    *,
    lw_by_key: dict | None = None,
) -> list[dict]:
    """One row per detected pair across the whole structure.

    Detection pools every chain, because in a two-strand duplex every pair is
    inter-chain: running per chain finds nothing at all in entries like 157D,
    165D or 12AA, which is roughly a third of small RNA-only depositions.
    """
    from ..structure import detect_base_pairs, merge_chains, pair_atom_distances

    if not chains:
        return []
    pooled = merge_chains(chains)
    rows: list[dict] = []
    for i, j in detect_base_pairs(pooled):
        ri, rj = pooled.residues[i], pooled.residues[j]
        key = tuple(sorted((
            pair_key(ri.chain_id, ri.resseq, ri.insertion),
            pair_key(rj.chain_id, rj.resseq, rj.insertion),
        )))
        geom = pair_atom_distances(pooled, i, j)
        rows.append(
            {
                "source": Path(pooled.source).stem.upper(),
                "i_chain": ri.chain_id,
                "j_chain": rj.chain_id,
                "inter_chain": ri.chain_id != rj.chain_id,
                "i_index": ri.index,
                "j_index": rj.index,
                "i_resseq": ri.resseq,
                "j_resseq": rj.resseq,
                "i_base": ri.name,
                "j_base": rj.name,
                "i_original": ri.original_name,
                "j_original": rj.original_name,
                "lw": (lw_by_key or {}).get(key, ""),
                **geom,
            }
        )
    return rows


def annotate_chain(chain, *, lw_by_key: dict | None = None) -> list[dict]:
    """Annotate a single chain. Kept for tests and single-chain callers."""
    return annotate_structure([chain], lw_by_key=lw_by_key)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--structures", required=True,
                   help="directory of .cif/.pdb files, or a single file")
    p.add_argument("--out", required=True, help="output .parquet or .csv")
    p.add_argument("--annotator", choices=ANNOTATORS, default="dssr")
    p.add_argument("--dssr-exe", default="x3dna-dssr")
    p.add_argument("--min-length", type=int, default=15,
                   help="minimum nucleotides per STRUCTURE (summed over chains, "
                        "matching the RCSB search filter), not per chain")
    p.add_argument("--include-integrative", action="store_true",
                   help="keep integrative/hybrid (ihm_*) depositions. Off by "
                        "default: their coordinates are computed from restraints "
                        "that often include chemical probing, so training a "
                        "reactivity-conditioned model on them is circular.")
    p.add_argument("--checkpoint-every", type=int, default=200,
                   help="write a partial table every N structures (0 disables). "
                        "A full run takes hours; without this, a crash at file "
                        "2000 of 2169 loses everything.")
    p.add_argument("--resume", action="store_true",
                   help="skip structures already present in the partial table "
                        "from an interrupted run")
    p.add_argument("--limit", type=int, default=0,
                   help="annotate only the first N files (0 = all); use a small "
                        "value to smoke-test before committing to a full run")
    p.add_argument("--allow-untyped", action="store_true",
                   help="write rows with an empty lw column (builtin annotator)")
    args = p.parse_args(argv)

    if args.annotator == "builtin" and not args.allow_untyped:
        print(
            "refusing to write an untyped table: the builtin annotator finds pairs "
            "but not their Leontis-Westhof family, so INF-nwc and LW recovery "
            "cannot be computed from it. Install x3dna-dssr or barnaba, or pass "
            "--allow-untyped if you only need the interaction network.",
            file=sys.stderr,
        )
        return 2
    if args.annotator == "dssr" and shutil.which(args.dssr_exe) is None:
        print(f"{args.dssr_exe} not on PATH (see --dssr-exe)", file=sys.stderr)
        return 2
    if args.annotator == "barnaba":
        # Annotate the bundled tRNA before touching the real set. A bare
        # "import barnaba" is not enough: it succeeds even when mdtraj cannot
        # load the structure, which is how 2169 files once failed one by one
        # with the same error. This exercises the whole path -- import,
        # mmCIF->PDB conversion, annotation -- in about a second.
        probe = Path(__file__).resolve().parents[2] / "tests" / "data" / "1ehz.cif"
        if probe.exists():
            try:
                found = _barnaba_pairs(probe)
            except Exception as exc:  # noqa: BLE001
                print(f"barnaba cannot annotate the bundled test structure: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr)
                msg = str(exc)
                if "pkg_resources" in msg:
                    print(
                        "\nsetuptools 81+ removed pkg_resources, which barnaba and "
                        "mdtraj both need. Fix with:\n"
                        "  conda install -n rnareact -c conda-forge 'setuptools<81'",
                        file=sys.stderr,
                    )
                elif "openmm" in msg:
                    print(
                        "\nmdtraj is being handed an mmCIF file directly. The "
                        "conversion step should have prevented that -- please "
                        "report this, it is a bug rather than a setup problem.",
                        file=sys.stderr,
                    )
                else:
                    print("Run python scripts/doctor.py for a fuller check.",
                          file=sys.stderr)
                return 2
            if not found:
                print("barnaba returned no pairs for the bundled tRNA, which "
                      "should yield about 25. Something is wrong with the "
                      "annotator rather than with your structures.",
                      file=sys.stderr)
                return 2
            print(f"barnaba check: {len(found)} pairs on the bundled tRNA")
        else:
            try:
                import barnaba  # noqa: F401
            except Exception as exc:  # noqa: BLE001
                print(f"barnaba will not import: {type(exc).__name__}: {exc}",
                      file=sys.stderr)
                return 2

    root = Path(args.structures)
    files = (
        [root]
        if root.is_file()
        else sorted(f for f in root.iterdir() if f.suffix.lower() in {".cif", ".pdb"})
    )
    if not files:
        print(f"no structure files under {root}", file=sys.stderr)
        return 1
    if args.limit:
        files = files[: args.limit]
        print(f"--limit {args.limit}: annotating {len(files)} of the available files")

    log_path = Path(args.out).with_suffix(".annotator.log")
    annotator_log = log_path.open("w") if args.annotator == "barnaba" else None

    partial_path = Path(args.out).with_suffix(f".partial{Path(args.out).suffix}")

    rows: list[dict] = []
    done_sources: set[str] = set()
    if args.resume and partial_path.exists():
        prior = (pd.read_parquet(partial_path) if partial_path.suffix == ".parquet"
                 else pd.read_csv(partial_path))
        rows = prior.to_dict("records")
        done_sources = set(prior["source"].astype(str))
        before = len(files)
        files = [f for f in files if f.stem.upper() not in done_sources]
        print(f"--resume: {len(rows):,} pairs from {len(done_sources):,} structures "
              f"already done; {len(files)} of {before} files left")

    failures: list[tuple[str, str]] = []
    short: list[tuple[str, int]] = []
    unusable: list[tuple[str, int]] = []
    integrative: list[str] = []
    for n, f in enumerate(files, 1):
        try:
            # min_length is a property of the STRUCTURE, matching the RCSB
            # search filter on deposited_polymer_monomer_count. Applied per
            # chain it deletes every duplex: a 24-nt duplex passes the search
            # as one entry, then both 12-nt strands are dropped and the entry
            # vanishes from the table without appearing as a failure.
            if not args.include_integrative and is_integrative(f):
                integrative.append(f.name)
                continue
            chains = load_rna_chains(f, min_length=1)
            total = sum(len(c.residues) for c in chains)
            if total < args.min_length:
                short.append((f.name, total))
                continue
            # Some depositions are backbone or phosphate traces with no base
            # atoms at all -- 1QZA is 75 atoms, every one a P. No base pair can
            # be defined, and barnaba exits the process rather than returning.
            with_bases = sum(
                1 for c in chains for r in c.residues if r.base_centroid() is not None
            )
            if with_bases < 2:
                unusable.append((f.name, with_bases))
                continue
            lw_by_key = None
            if args.annotator == "dssr":
                lw_by_key = _dssr_pairs(f, args.dssr_exe)
            elif args.annotator == "barnaba":
                lw_by_key = _barnaba_pairs(f, log=annotator_log)
            rows.extend(annotate_structure(chains, lw_by_key=lw_by_key))
        except (Exception, SystemExit) as exc:    # noqa: BLE001 - keep going
            # SystemExit matters here: barnaba calls sys.exit(1) on roughly ten
            # different unusable-structure paths (nucleic.py:86 and friends).
            # SystemExit derives from BaseException, not Exception, so without
            # naming it one bad deposition kills a 2169-file run outright.
            # KeyboardInterrupt stays uncaught so Ctrl-C still works.
            failures.append((f.name, f"{type(exc).__name__}: {exc}"))
        if n % 100 == 0:
            print(f"  {n}/{len(files)} files, {len(rows)} pairs, {len(failures)} failed",
                  flush=True)
        if args.checkpoint_every and n % args.checkpoint_every == 0:
            _write_table(pd.DataFrame(rows), partial_path)
        if n == 25 and len(failures) == n:
            print(
                f"\nAborting: the first {n} files all failed, so this is a setup "
                f"problem rather than bad structures.\n"
                f"  first error: {failures[0][1]}\n"
                f"  run python scripts/doctor.py",
                file=sys.stderr,
            )
            return 2

    df = pd.DataFrame(rows)
    out = Path(args.out)
    _write_table(df, out)
    if partial_path.exists():
        partial_path.unlink()

    if annotator_log is not None:
        annotator_log.close()

    typed = int((df["lw"] != "").sum()) if len(df) else 0
    n_structures = int(df["source"].nunique()) if len(df) else 0
    print(f"{len(df)} pairs from {n_structures} structures -> {out}")
    print(f"  with an LW family: {typed} ({typed / max(len(df), 1):.1%})")
    if integrative:
        print(f"  {len(integrative)} integrative/hybrid depositions excluded "
              f"(computed coordinates, not measured; --include-integrative to keep)")
    if unusable:
        print(f"  {len(unusable)} structures skipped with no usable bases "
              f"(backbone-only or phosphate-trace depositions)")
    if annotator_log is not None:
        print(f"  annotator output logged to {log_path}")
    if short:
        print(f"  {len(short)} structures below --min-length {args.min_length} nt "
              f"(smallest {min(n for _, n in short)} nt)")

    if args.annotator in {"dssr", "barnaba"} and len(df) and typed == 0:
        print(
            f"\nERROR: {args.annotator} ran and returned pairs, but none of the "
            f"{len(df):,} detected pairs picked up a family.\n"
            "That is a key-matching failure between the annotator and the pair "
            "detector, not a property of your structures.\n"
            "The table has been written so it can be inspected, but it is not "
            "usable for the INF-nwc endpoint. Please report this.",
            file=sys.stderr,
        )
        return 3
    if failures:
        print(f"  {len(failures)} files failed; first few:", file=sys.stderr)
        for name, err in failures[:5]:
            print(f"    {name}: {err}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
