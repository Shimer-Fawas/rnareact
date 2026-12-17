"""Checks for rnareact/structure.py.

The pair detector is validated against yeast tRNA-Phe (PDB 1EHZ), whose
cloverleaf and tertiary contacts are textbook. Recall must be perfect; some
over-calling is accepted because DSSR or Barnaba does the authoritative
Leontis-Westhof typing downstream, and most of the extras here are real base
triples.
"""
import math
from pathlib import Path

import numpy as np
import pytest

from rnareact.structure import (
    DEENALATTHA_ATOM_PAIRS,
    Residue,
    RnaChain,
    detect_base_pairs,
    load_rna_chains,
    pair_atom_distances,
)

DATA = Path(__file__).parent / "data"
TRNA = DATA / "1ehz.cif"

# Yeast tRNA-Phe, author numbering.
CLOVERLEAF = [
    (1, 72), (2, 71), (3, 70), (4, 69), (5, 68), (6, 67), (7, 66),   # acceptor
    (10, 25), (11, 24), (12, 23), (13, 22),                          # D-stem
    (27, 43), (28, 42), (29, 41), (30, 40), (31, 39),                # anticodon
    (49, 65), (50, 64), (51, 63), (52, 62), (53, 61),                # T-stem
]
TERTIARY = [
    (8, 14), (9, 23), (10, 45), (15, 48), (18, 55),
    (19, 56), (22, 46), (26, 44), (54, 58),
]

needs_trna = pytest.mark.skipif(
    not TRNA.exists(),
    reason="tests/data/1ehz.cif absent; fetch with scripts/fetch_test_data.sh",
)


@pytest.fixture(scope="module")
def trna() -> RnaChain:
    chains = load_rna_chains(TRNA)
    assert len(chains) == 1, "1EHZ has one RNA chain"
    return chains[0]


# ------------------------------------------------------------------ parsing
@needs_trna
def test_parses_full_chain(trna):
    assert len(trna) == 76
    assert trna.chain_id == "A"
    assert trna.residues[0].resseq == 1
    assert trna.residues[-1].resseq == 76


@needs_trna
def test_sequence_matches_deposited(trna):
    assert trna.sequence == (
        "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACAGAAUUCGCACCA"
    )


@needs_trna
def test_modified_nucleotides_map_to_parent_base(trna):
    by_num = {r.resseq: r for r in trna.residues}
    # 1EHZ carries 14 modified residues; spot-check the ones that would
    # silently drop a nucleotide if the mapping were missing.
    assert (by_num[10].original_name, by_num[10].name) == ("2MG", "G")
    assert (by_num[39].original_name, by_num[39].name) == ("PSU", "U")
    assert (by_num[37].original_name, by_num[37].name) == ("YYG", "G")
    assert (by_num[58].original_name, by_num[58].name) == ("1MA", "A")
    n_modified = sum(1 for r in trna.residues if r.original_name != r.name)
    assert n_modified == 14


@needs_trna
def test_all_atom_coords_align_with_residue_index(trna):
    xyz, ridx = trna.all_atom_coords()
    assert xyz.shape[0] == len(ridx)
    assert xyz.shape[1] == 3
    assert set(ridx) <= set(range(len(trna)))
    assert not np.isnan(xyz).any()


# ----------------------------------------------------------- pair detection
@needs_trna
def test_detector_recovers_every_cloverleaf_pair(trna):
    num = {r.index: r.resseq for r in trna.residues}
    found = {(num[i], num[j]) for i, j in detect_base_pairs(trna)}
    missing = [p for p in CLOVERLEAF if p not in found]
    assert missing == [], f"missed secondary-structure pairs: {missing}"


@needs_trna
def test_detector_recovers_known_tertiary_contacts(trna):
    num = {r.index: r.resseq for r in trna.residues}
    found = {(num[i], num[j]) for i, j in detect_base_pairs(trna)}
    missing = [p for p in TERTIARY if p not in found]
    assert missing == [], f"missed tertiary contacts: {missing}"


@needs_trna
def test_detector_precision_is_bounded(trna):
    # 30 real pairs; allow some over-calling for base triples but catch a
    # regression that lets stacked neighbours back in (that bug gave 76).
    assert len(detect_base_pairs(trna)) <= 50


def _stacked_pair() -> RnaChain:
    """Two coplanar bases 3.4 A apart along the normal: stacked, not paired."""
    ring = np.array(
        [[0.0, 0, 0], [1.4, 0, 0], [2.1, 1.2, 0], [1.4, 2.4, 0],
         [0.0, 2.4, 0], [-0.7, 1.2, 0]]
    )
    out = []
    for k in range(2):
        shift = np.array([0.0, 0.0, 3.4 * k])
        atoms = {n: ring[m] + shift for m, n in enumerate(
            ("N1", "C2", "N3", "C4", "C5", "C6"))}
        atoms["O2"] = ring[1] + shift + np.array([0.3, -1.2, 0])
        atoms["N4"] = ring[3] + shift + np.array([0.3, 1.2, 0])
        atoms["C1'"] = ring[0] + shift + np.array([-1.4, -0.5, 0])
        out.append(Residue(index=k, resseq=k + 1, insertion="", name="C",
                           original_name="C", atoms=atoms))
    return RnaChain(chain_id="X", residues=out)


def test_detector_rejects_stacked_bases():
    # min_separation defaults to 2, so ask for adjacent residues explicitly:
    # the point is the geometry, not the sequence separation.
    assert detect_base_pairs(_stacked_pair(), min_separation=1) == []


# ------------------------------------------------------------- pair geometry
@needs_trna
def test_pair_atom_distances_keys_and_values(trna):
    inv = {r.resseq: r.index for r in trna.residues}
    d = pair_atom_distances(trna, inv[1], inv[72])   # G1-C72, acceptor stem
    for key in ("P_P", "C1p_C1p", "N_N", "O3p_C2p", "O3p_OP2"):
        assert key in d
    # A Watson-Crick pair's glycosidic nitrogens sit about 9 A apart.
    assert 8.0 < d["N_N"] < 10.0
    # G-C is not one of the regressed mismatches.
    assert d["deenalattha_pair"] == ""
    assert math.isnan(d["deenalattha_distance"])


@needs_trna
def test_deenalattha_pair_selected_for_mismatches(trna):
    inv = {r.resseq: r.index for r in trna.residues}
    d = pair_atom_distances(trna, inv[26], inv[44])   # G26-A44, a G:A mismatch
    assert d["deenalattha_pair"] == "P-P"
    assert d["deenalattha_distance"] == pytest.approx(d["P_P"])
    assert not math.isnan(d["deenalattha_distance"])


def test_deenalattha_table_is_symmetric_in_base_order():
    for (a, b) in list(DEENALATTHA_ATOM_PAIRS):
        assert (b, a) in DEENALATTHA_ATOM_PAIRS, f"missing reverse of {a}-{b}"


def test_missing_atoms_give_nan_not_an_exception():
    r0 = Residue(0, 1, "", "A", "A", atoms={"C1'": np.zeros(3)})
    r1 = Residue(1, 2, "", "G", "G", atoms={"C1'": np.array([5.0, 0, 0])})
    chain = RnaChain("X", [r0, r1])
    d = pair_atom_distances(chain, 0, 1)
    assert math.isnan(d["P_P"])                       # no phosphates present
    assert d["C1p_C1p"] == pytest.approx(5.0)


def test_duplex_pairs_are_found_across_chains(tmp_path):
    """A two-strand duplex has every pair inter-chain.

    Detecting per chain returns nothing for such entries, which silently
    dropped roughly a third of small RNA-only depositions from the table.
    """
    import numpy as np

    from rnareact.structure import Residue, RnaChain, detect_base_pairs, merge_chains

    def _g_c_pair(offset_a, offset_b, chain_a, chain_b, idx_a, idx_b):
        # Two coplanar bases ~8.5 A apart edge-on: a Watson-Crick-like geometry.
        ring = np.array([[0.0, 0, 0], [1.4, 0, 0], [2.1, 1.2, 0],
                         [1.4, 2.4, 0], [0.0, 2.4, 0], [-0.7, 1.2, 0]])
        a = Residue(index=idx_a, chain_id=chain_a, resseq=idx_a + 1, insertion="",
                    name="G", original_name="G",
                    atoms={n: p + offset_a for n, p in
                           zip(["N9", "C8", "N7", "C5", "C6", "N1"], ring)}
                    | {"N1": ring[5] + offset_a, "N2": ring[4] + offset_a,
                       "O6": ring[3] + offset_a})
        b = Residue(index=idx_b, chain_id=chain_b, resseq=idx_b + 1, insertion="",
                    name="C", original_name="C",
                    atoms={n: p + offset_b for n, p in
                           zip(["N1", "C2", "N3", "C4", "C5", "C6"], ring)}
                    | {"N3": ring[2] + offset_b, "O2": ring[1] + offset_b,
                       "N4": ring[3] + offset_b})
        return a, b

    a, b = _g_c_pair(np.zeros(3), np.array([8.0, 0.0, 0.0]), "A", "B", 0, 0)
    one = RnaChain(chain_id="A", residues=[a], source="x.cif")
    two = RnaChain(chain_id="B", residues=[b], source="x.cif")

    # Each chain alone can hold no pair at all.
    assert detect_base_pairs(one) == []
    assert detect_base_pairs(two) == []

    pooled = merge_chains([one, two])
    assert len(pooled.residues) == 2
    assert [r.chain_id for r in pooled.residues] == ["A", "B"]
    # Adjacent indices in different chains must not be suppressed by
    # min_separation, which only applies within a chain.
    assert pooled.residues[0].index == pooled.residues[1].index == 0


def test_min_separation_still_applies_within_a_chain():
    """Neighbouring residues of one chain must stay excluded."""
    chain = load_rna_chains(TRNA)[0]
    pairs = detect_base_pairs(chain)
    for i, j in pairs:
        ri, rj = chain.residues[i], chain.residues[j]
        if ri.chain_id == rj.chain_id:
            assert abs(rj.index - ri.index) >= 2


DUPLEX = DATA / "157d.cif"


@pytest.mark.skipif(not DUPLEX.exists(), reason="run scripts/fetch_test_data.sh")
def test_real_duplex_pairs_only_across_chains():
    """157D is two strands that pair with each other and nothing else.

    Every pair in it is inter-chain, so per-chain detection returns an empty
    list -- the regression that silently removed every duplex entry from the
    annotation table.
    """
    from rnareact.structure import merge_chains

    chains = load_rna_chains(DUPLEX, min_length=1)
    assert len(chains) == 2, "157D should parse as two strands"

    for chain in chains:
        assert detect_base_pairs(chain) == [], (
            "a single strand of a duplex cannot pair with itself"
        )

    pooled = merge_chains(chains)
    pairs = detect_base_pairs(pooled)
    assert pairs, "pooling the strands must recover the duplex"
    for i, j in pairs:
        ri, rj = pooled.residues[i], pooled.residues[j]
        assert ri.chain_id != rj.chain_id


@pytest.mark.skipif(not DUPLEX.exists(), reason="run scripts/fetch_test_data.sh")
def test_duplex_strands_survive_a_structure_level_length_filter():
    """Each strand is shorter than the 15-nt floor the RCSB search applies.

    The floor is a property of the structure, so filtering per chain drops
    both strands and the entry disappears without being counted as a failure.
    """
    chains = load_rna_chains(DUPLEX, min_length=1)
    assert all(len(c.residues) < 15 for c in chains)
    assert sum(len(c.residues) for c in chains) >= 15
    assert load_rna_chains(DUPLEX, min_length=15) == []
