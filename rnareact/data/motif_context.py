"""Sequence context around an annotated pair, read from the structure itself.

Deenalattha et al. regressed reactivity against distance *within* a sequence
motif -- they name motifs on both strands, as in ``GGAC&GGAC``. Pooling across
contexts asks a different and much harder question, so testing their claim
needs the context, and the regression table carries only the two paired bases.

The context is read straight from the deposited mmCIF rather than from a cached
sequence, so the residue numbering is by construction the same numbering the
pair table uses. ``validate_against`` checks exactly that, and on the 2,074-row
table it agrees on 100% of both ends.
"""

from __future__ import annotations

from pathlib import Path

#: Residue names that need no mapping.
RNA_RESIDUES = frozenset({"A", "C", "G", "U"})


def residue_map(path: str | Path,
                modified_to_parent: "dict[str, str] | None" = None
                ) -> "dict[tuple[str, int], str]":
    """``{(auth_chain, auth_seq): parent_base}`` from an mmCIF ``atom_site``.

    Deliberately a small parser rather than a structure library: only the
    residue identity and its author numbering are needed, and keeping it here
    means the context and the pair table cannot drift apart through differing
    parser conventions.
    """
    from ..structure import MODIFIED_TO_PARENT

    mapping = MODIFIED_TO_PARENT if modified_to_parent is None else modified_to_parent
    cols: list[str] = []
    out: dict[tuple[str, int], str] = {}
    in_loop = head = False

    with open(path, "r", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("loop_"):
                cols, in_loop, head = [], False, True
                continue
            if line.startswith("_atom_site."):
                cols.append(line.split(".", 1)[1].split()[0])
                in_loop, head = True, True
                continue
            if in_loop and head and cols:
                if line.startswith("#") or not line:
                    continue
                head = False
            if not in_loop or head:
                continue
            if line.startswith(("#", "_", "loop_")) or not line:
                in_loop = False
                continue
            fields = line.split()
            if len(fields) < len(cols):
                continue
            row = dict(zip(cols, fields))
            if row.get("group_PDB") not in ("ATOM", "HETATM"):
                continue
            chain = row.get("auth_asym_id") or row.get("label_asym_id")
            seq = row.get("auth_seq_id") or row.get("label_seq_id")
            name = row.get("auth_comp_id") or row.get("label_comp_id")
            if not seq or seq in (".", "?"):
                continue
            base = name if name in RNA_RESIDUES else mapping.get(name)
            if base:
                out[(chain, int(seq))] = base
    return out


def context(residues: "dict[tuple[str, int], str]", chain: str, resseq: int,
            width: int = 1) -> str:
    """The ``2*width+1``-mer centred on a residue; ``.`` where none is modelled."""
    return "".join(residues.get((chain, int(resseq) + d), ".")
                   for d in range(-width, width + 1))


def motif(residues, chain_i: str, i_resseq: int,
          chain_j: str, j_resseq: int, width: int = 1) -> str:
    """A motif label for a pair, as ``AAC&GGU``.

    The two strands are sorted so that the same motif seen from either end is
    one label; otherwise every motif is silently split in two.
    """
    a = context(residues, chain_i, i_resseq, width)
    b = context(residues, chain_j, j_resseq, width)
    return "&".join(sorted((a, b)))


def structure_index(root: str | Path) -> "dict[str, Path]":
    """Map an upper-cased PDB id to its file, whatever case it is stored in.

    The fetcher writes ``1ehz.cif`` while the pair table carries ``1EHZ``, and
    on a case-sensitive filesystem a direct lookup misses every entry. It
    misses silently: the residue map comes back empty, every context becomes
    "...", and the variance decomposition reports 0.0% while looking like a
    result. Indexing the directory once removes the question.
    """
    index: dict[str, Path] = {}
    root = Path(root)
    if not root.is_dir():
        return index
    for suffix in (".cif", ".mmcif", ".pdb", ".ent"):
        for f in root.glob(f"*{suffix}"):
            index.setdefault(f.stem.upper(), f)
    return index


def add_motifs(table, structures: str | Path, width: int = 1):
    """Add ``ctx_i``, ``ctx_j`` and ``motif`` to a pair or regression table."""
    import pandas as pd  # noqa: F401 - the caller's frame type

    index = structure_index(structures)
    maps: dict[str, dict] = {}
    for source in sorted(set(table["source"].astype(str))):
        f = index.get(source.upper())
        maps[source] = residue_map(f) if f else {}

    chain_i = table["i_chain"] if "i_chain" in table else table["chain"]
    chain_j = table["j_chain"] if "j_chain" in table else table["chain"]
    out = table.copy()
    out["ctx_i"] = [context(maps.get(s, {}), c, r, width)
                    for s, c, r in zip(table["source"], chain_i, table["i_resseq"])]
    out["ctx_j"] = [context(maps.get(s, {}), c, r, width)
                    for s, c, r in zip(table["source"], chain_j, table["j_resseq"])]
    out["motif"] = ["&".join(sorted((a, b)))
                    for a, b in zip(out["ctx_i"], out["ctx_j"])]
    return out


def validate_against(table, structures: str | Path) -> "tuple[float, float]":
    """Fraction of rows whose parsed base matches the table's own ``i_base``/``j_base``.

    Anything below 1.0 means the context is numbered differently from the pair
    table, and every motif built from it would be shifted.
    """
    index = structure_index(structures)
    maps = {}
    for s in sorted(set(table["source"].astype(str))):
        f = index.get(s.upper())
        maps[s] = residue_map(f) if f else {}
    chain_i = table["i_chain"] if "i_chain" in table else table["chain"]
    chain_j = table["j_chain"] if "j_chain" in table else table["chain"]
    hit_i = [maps.get(s, {}).get((c, int(r))) == b
             for s, c, r, b in zip(table["source"], chain_i,
                                   table["i_resseq"], table["i_base"])]
    hit_j = [maps.get(s, {}).get((c, int(r))) == b
             for s, c, r, b in zip(table["source"], chain_j,
                                   table["j_resseq"], table["j_base"])]
    n = max(len(hit_i), 1)
    return sum(hit_i) / n, sum(hit_j) / n
