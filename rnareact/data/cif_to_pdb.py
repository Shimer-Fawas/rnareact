"""Convert mmCIF to PDB so mdtraj-based tools can read it.

Why this exists: mdtraj 1.9.9 cannot parse mmCIF natively -- it delegates to
OpenMM's PDBx reader, so ``import barnaba`` succeeds but every ``md.load()`` of
a .cif raises ``ModuleNotFoundError: No module named 'openmm'``. Rather than
pull in OpenMM (~180 MB) for a file format biotite already reads correctly, we
convert here and hand barnaba a PDB, which is mdtraj's best-supported format.

The conversion deliberately renumbers rather than copying identifiers through:

* PDB has four columns for the residue number, so any author numbering above
  9999 silently corrupts. Several RNA entries number from 1001.
* PDB has one column for the chain, while mmCIF chain ids can be multi-character.
* PDB has three columns for the residue name, while the extended chemical
  component dictionary now issues five-character codes.

So every chain becomes a single character and every residue is numbered from 1,
and ``ChainResidueMap`` carries the original identifiers back so the annotation
table still reports true author numbering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# 62 single-character chain ids, in the order PDB conventionally uses them.
_CHAIN_ALPHABET = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
)


@dataclass
class ChainResidueMap:
    """Maps the written PDB's identifiers back to the mmCIF's own."""

    # (chain_letter, new_resid) -> (orig_chain, orig_resid, orig_ins, orig_resname)
    residues: dict[tuple[str, int], tuple[str, int, str, str]] = field(default_factory=dict)
    # position in file order -> chain_letter, since barnaba reports a chain INDEX
    chain_order: list[str] = field(default_factory=list)
    renamed: dict[str, str] = field(default_factory=dict)

    def original(self, chain_letter: str, new_resid: int):
        return self.residues.get((chain_letter, new_resid))

    def chain_at(self, index: int) -> str | None:
        if 0 <= index < len(self.chain_order):
            return self.chain_order[index]
        return None


def cif_to_pdb(cif_path, pdb_path, *, model: int = 1) -> ChainResidueMap:
    """Write ``cif_path`` as a PDB and return the identifier mapping.

    Only nucleotides are written: barnaba ignores everything else anyway, and
    dropping ions keeps chains contiguous.
    """
    import biotite.structure as struc
    import biotite.structure.io.pdb as pdb

    from ..structure import MODIFIED_TO_PARENT, read_structure

    cif_path, pdb_path = Path(cif_path), Path(pdb_path)
    array, _integrative = read_structure(cif_path, model=model)
    array = array[struc.filter_nucleotides(array)]
    if len(array) == 0:
        raise ValueError(f"{cif_path.name}: no nucleotides in model {model}")

    # Chain ids are not unique in file order across biotite versions, so
    # deduplicate while preserving order (same fix as structure.load_rna_chains).
    orig_chains = list(dict.fromkeys(str(c) for c in array.chain_id))
    if len(orig_chains) > len(_CHAIN_ALPHABET):
        raise ValueError(
            f"{cif_path.name}: {len(orig_chains)} chains exceeds PDB's "
            f"{len(_CHAIN_ALPHABET)} single-character ids"
        )

    mapping = ChainResidueMap()
    new_chain_id = np.empty(len(array), dtype="U1")
    new_res_id = np.zeros(len(array), dtype=int)
    new_res_name = np.array(array.res_name, dtype="U3")

    for position, orig_chain in enumerate(orig_chains):
        letter = _CHAIN_ALPHABET[position]
        mapping.chain_order.append(letter)
        in_chain = array.chain_id == orig_chain

        # Residue identity is (res_id, ins_code): an insertion code makes two
        # residues share a number, and collapsing them would merge two bases.
        ins = array.ins_code[in_chain] if hasattr(array, "ins_code") else None
        keys = list(zip(array.res_id[in_chain],
                        ins if ins is not None else [""] * int(in_chain.sum())))
        ordered = list(dict.fromkeys(keys))
        renumber = {key: n for n, key in enumerate(ordered, start=1)}

        idx = np.flatnonzero(in_chain)
        for row, key in zip(idx, keys):
            n = renumber[key]
            new_chain_id[row] = letter
            new_res_id[row] = n
            name = str(array.res_name[row])
            if len(name) > 3:
                parent = MODIFIED_TO_PARENT.get(name)
                replacement = parent if parent else name[:3]
                mapping.renamed[name] = replacement
                new_res_name[row] = replacement
            mapping.residues[(letter, n)] = (
                orig_chain,
                int(key[0]),
                str(key[1]).strip(),
                name,
            )

    array.chain_id = new_chain_id
    array.res_id = new_res_id
    array.res_name = new_res_name
    if hasattr(array, "ins_code"):
        array.ins_code = np.array([""] * len(array), dtype="U1")

    out = pdb.PDBFile()
    out.set_structure(array)
    out.write(pdb_path)
    return mapping
