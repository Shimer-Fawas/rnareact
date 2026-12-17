"""The mmCIF->PDB conversion must not move an atom or lose a residue."""
from pathlib import Path

import pytest

biotite = pytest.importorskip("biotite")
import biotite.structure as struc  # noqa: E402
import biotite.structure.io.pdb as pdb  # noqa: E402
import biotite.structure.io.pdbx as pdbx  # noqa: E402

from rnareact.data.cif_to_pdb import cif_to_pdb  # noqa: E402

CIF = Path(__file__).parent / "data" / "1ehz.cif"
pytestmark = pytest.mark.skipif(not CIF.exists(), reason="run scripts/fetch_test_data.sh")


def _nucleotides(array):
    return array[struc.filter_nucleotides(array)]


def test_roundtrip_preserves_residues_and_pairs(tmp_path):
    out = tmp_path / "1ehz.pdb"
    cif_to_pdb(CIF, out)

    src = _nucleotides(pdbx.get_structure(pdbx.CIFFile.read(CIF), model=1))
    back = _nucleotides(pdb.PDBFile.read(out).get_structure(model=1))

    assert struc.get_residue_count(back) == struc.get_residue_count(src) == 76
    assert len(struc.base_pairs(back)) == len(struc.base_pairs(src))


def test_mapping_recovers_author_numbering(tmp_path):
    mapping = cif_to_pdb(CIF, tmp_path / "1ehz.pdb")

    assert len(mapping.chain_order) == 1
    assert len(mapping.residues) == 76
    # 1EHZ is numbered 1..76 with no gaps, so renumbering is the identity here;
    # the modified bases are what must survive.
    assert mapping.original("A", 1) == ("A", 1, "", "G")
    assert mapping.original("A", 26)[3] == "M2G"
    assert mapping.original("A", 76) == ("A", 76, "", "A")
    assert mapping.original("A", 999) is None


def test_chain_index_lookup(tmp_path):
    mapping = cif_to_pdb(CIF, tmp_path / "1ehz.pdb")
    assert mapping.chain_at(0) == "A"
    assert mapping.chain_at(1) is None
    assert mapping.chain_at(-1) is None


def test_mapping_carries_insertion_code_separately(tmp_path):
    """The insertion code must be its own field, not glued onto the name.

    ``_parse_barnaba_res`` builds a key from it, so a code hidden inside the
    residue name silently produces a key that never matches.
    """
    mapping = cif_to_pdb(CIF, tmp_path / "1ehz.pdb")
    entry = mapping.original("A", 26)
    assert len(entry) == 4, "expected (chain, resid, insertion, resname)"
    orig_chain, orig_resid, orig_ins, orig_name = entry
    assert (orig_chain, orig_resid, orig_ins) == ("A", 26, "")
    assert orig_name == "M2G"
