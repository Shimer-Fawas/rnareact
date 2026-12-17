"""A deposition missing optional mmCIF columns must still parse.

Integrative/hybrid entries (9A0V and relatives) omit ``pdbx_PDB_ins_code`` and
most ``auth_*`` fields. biotite reads the insertion code unconditionally, so
``get_structure`` raises ``KeyError`` and the entry is lost. The reader fills
absent optional columns and retries.
"""
from pathlib import Path

import pytest

biotite = pytest.importorskip("biotite")
import biotite.structure.io.pdbx as pdbx  # noqa: E402

from rnareact.data.annotate_pairs import is_integrative  # noqa: E402
from rnareact.structure import read_structure  # noqa: E402

DATA = Path(__file__).parent / "data"


def _write_sparse_cif(path: Path, *, integrative: bool) -> None:
    """An mmCIF with no pdbx_PDB_ins_code and no auth_* fields, as 9A0V has."""
    rows = [
        # id  type comp asym seq   x      y      z
        (1, "C", "G", "A", 1, 0.000, 0.000, 0.000),
        (2, "N", "G", "A", 1, 1.400, 0.000, 0.000),
        (3, "C", "C", "A", 2, 0.000, 5.000, 0.000),
        (4, "N", "C", "A", 2, 1.400, 5.000, 0.000),
    ]
    lines = [
        "data_TEST",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_PDB_model_num",
    ]
    for i, (aid, elem, comp, asym, seq, x, y, z) in enumerate(rows):
        name = "C1'" if i % 2 == 0 else "N1"
        lines.append(
            f"ATOM {aid} {elem} \"{name}\" {comp} {asym} 1 {seq} "
            f"{x:.3f} {y:.3f} {z:.3f} 1.00 20.00 1"
        )
    if integrative:
        lines += ["#", "loop_", "_ihm_dataset_list.id",
                  "_ihm_dataset_list.data_type", "1 'SAS data'"]
    lines.append("#")
    path.write_text("\n".join(lines) + "\n")


def test_missing_insertion_code_column_is_tolerated(tmp_path):
    cif = tmp_path / "sparse.cif"
    _write_sparse_cif(cif, integrative=False)

    # Confirm the column really is absent, or the test proves nothing. Whether
    # a bare get_structure raises on it depends on the biotite version --
    # 1.6 does, later ones fill it -- so the contract tested here is that
    # read_structure copes either way.
    block = pdbx.CIFFile.read(str(cif)).block
    assert "pdbx_PDB_ins_code" not in block["atom_site"].keys()

    array, integrative = read_structure(cif)
    assert len(array) == 4
    assert integrative is False


def test_integrative_entries_are_flagged(tmp_path):
    cif = tmp_path / "hybrid.cif"
    _write_sparse_cif(cif, integrative=True)

    array, integrative = read_structure(cif)
    assert len(array) == 4
    assert integrative is True
    assert is_integrative(cif) is True


def test_ordinary_entry_is_not_flagged():
    assert is_integrative(DATA / "1ehz.cif") is False


class TestStructureLookupIsCaseInsensitive:
    """The fetcher writes 1ehz.cif; the pair table says 1EHZ.

    On a case-sensitive filesystem a direct lookup misses every entry, and it
    misses in silence: the residue map comes back empty, every sequence context
    becomes "...", and the variance decomposition reports 0.0% while still
    printing a table. The frame check is what catches it, so both the lookup
    and the check are pinned here.
    """

    def _tree(self, tmp_path, name):
        import shutil
        d = tmp_path / "structures"
        d.mkdir()
        shutil.copy(DATA / "1ehz.cif", d / name)
        return d

    def test_lowercase_file_is_found_for_an_uppercase_id(self, tmp_path):
        from rnareact.data.motif_context import structure_index
        d = self._tree(tmp_path, "1ehz.cif")
        assert structure_index(d)["1EHZ"].name == "1ehz.cif"

    def test_uppercase_file_is_found_too(self, tmp_path):
        from rnareact.data.motif_context import structure_index
        d = self._tree(tmp_path, "1EHZ.cif")
        assert structure_index(d)["1EHZ"].name == "1EHZ.cif"

    def test_missing_directory_gives_an_empty_index(self, tmp_path):
        from rnareact.data.motif_context import structure_index
        assert structure_index(tmp_path / "nope") == {}

    def test_context_is_recovered_from_a_lowercase_file(self, tmp_path):
        import pandas as pd

        from rnareact.data.motif_context import add_motifs, validate_against

        d = self._tree(tmp_path, "1ehz.cif")
        # Real 1EHZ D-stem residues, in the table's own upper-cased naming.
        # G10 is deposited as 2MG and maps to its parent G.
        table = pd.DataFrame([
            {"source": "1EHZ", "chain": "A", "i_resseq": 10, "j_resseq": 25,
             "i_base": "G", "j_base": "C"},
            {"source": "1EHZ", "chain": "A", "i_resseq": 12, "j_resseq": 23,
             "i_base": "U", "j_base": "A"},
        ])
        ok_i, ok_j = validate_against(table, d)
        assert ok_i == 1.0 and ok_j == 1.0

        out = add_motifs(table, d)
        assert all(m != "...&..." for m in out["motif"]), (
            "an all-dots motif means no residue was found"
        )
        assert all(len(m) == 7 for m in out["motif"])
        # Both strands, sorted, from the real structure.
        assert out["motif"].iloc[0] == "&".join(sorted(("AGC", "GCG")))
        assert out["motif"].iloc[1] == "&".join(sorted(("CUC", "GAG")))

    def test_a_wrong_directory_is_detected_rather_than_silently_empty(self, tmp_path):
        import pandas as pd

        from rnareact.data.motif_context import validate_against

        table = pd.DataFrame([
            {"source": "1EHZ", "chain": "A", "i_resseq": 10, "j_resseq": 25,
             "i_base": "G", "j_base": "C"},
        ])
        empty = tmp_path / "empty"
        empty.mkdir()
        ok_i, ok_j = validate_against(table, empty)
        assert ok_i == 0.0 and ok_j == 0.0, (
            "the frame check must report zero, which is what makes the runner stop"
        )
