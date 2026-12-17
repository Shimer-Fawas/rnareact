"""Matching RMDB constructs to structure chains.

The match must be local. RMDB constructs carry flanking synthesis adapters --
the archive's own offsets run to -37 -- so the structured RNA is a substring of
the construct. Scored globally, a perfect match looks poor: the real ADD140
entries are 128 nt constructs whose 70 nt aptamer matches PDB 1Y26 exactly.
"""
import pytest

from rnareact.data.join_benchmark import _kmers, _local_align, match

APTAMER = "CGCUUCAUAUAAUCCUAAUGAUAUGGUUUGGGAGUUUCUACCAAGAGCCUUAAACUCUUGAUUAUGAAGUG"


def test_kmers_cover_the_sequence():
    assert len(_kmers("ACGU" * 5, k=4)) <= 4
    assert _kmers("ACGUACGU", k=12) == set()   # shorter than k


def test_local_alignment_ignores_flanking_adapters():
    construct = "GGGAACGACUCGAGUAGAGUCGAAAA" + APTAMER + "AAAAGAAACAACAACAACAAC"
    identity, aligned, start = _local_align(construct, APTAMER)
    assert identity == pytest.approx(1.0)
    assert aligned == len(APTAMER)
    assert start == 0


def test_unrelated_sequences_do_not_match_well():
    other = "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUC"
    identity, aligned, _ = _local_align(APTAMER, other)
    assert not (identity >= 0.90 and aligned >= 20), (
        "tRNA and the adenine aptamer should not pass the match threshold"
    )


def test_match_finds_the_embedded_aptamer():
    chains = [
        {"source": "1Y26", "chain": "X", "length": len(APTAMER),
         "sequence": APTAMER, "resseq": ""},
        {"source": "1EHZ", "chain": "A", "length": 40,
         "sequence": "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUC", "resseq": ""},
    ]
    entries = [
        {"rmdb_id": "ADD140_1M7_0001", "name": "add Riboswitch",
         "modifiers": "1M7",
         "sequence": "GGGAACGACUCGAGUAGAGUCGAAAA" + APTAMER + "AAAAGAAACAAC"},
        {"rmdb_id": "NOTHING", "name": "unrelated", "modifiers": "DMS",
         "sequence": "AUAUAUAUAUAUAUAUAUAUAUAUAUAUAUAUAUAUAUAUAUAU"},
    ]
    rows = match(chains, entries)
    hits = [r for r in rows if r["rmdb_id"] == "ADD140_1M7_0001"]
    assert len(hits) == 1
    assert hits[0]["source"] == "1Y26"
    assert hits[0]["identity"] == pytest.approx(1.0)
    assert hits[0]["aligned"] == len(APTAMER)
    assert hits[0]["construct_length"] > hits[0]["chain_length"]


def test_placeholder_sequences_are_skipped():
    """Library entries write the sequence as all X."""
    chains = [{"source": "1Y26", "chain": "X", "length": len(APTAMER),
               "sequence": APTAMER, "resseq": ""}]
    rows = match(chains, [{"rmdb_id": "LIB", "name": "library",
                           "modifiers": "2A3", "sequence": "X" * 170}])
    assert rows == []
