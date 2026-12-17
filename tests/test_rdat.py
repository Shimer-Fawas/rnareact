"""Checks for the RDAT reactivity-format reader.

The download endpoint for RMDB may need adjusting; the file format will not.
These tests use a synthetic RDAT written inline, so they run anywhere.
"""
import math

import numpy as np
import pytest

from rnareact.data.rdat import parse_rdat

# A two-trace construct. SEQPOS deliberately covers only positions 3-8 of a
# 10-nucleotide sequence, with OFFSET 0, which is the usual RMDB shape: the
# primer-binding region is unmeasured.
SAMPLE = """\
RDAT_VERSION 0.34
NAME test_construct
SEQUENCE GGAAACCUUG
STRUCTURE ((((....))
OFFSET 0
SEQPOS 3 4 5 6 7 8
ANNOTATION experimentType:StandardState chemical:MgCl2:10mM
ANNOTATION_DATA:1 modifier:DMS temperature:24C
REACTIVITY:1 0.10 0.95 1.20 0.05 0.02 0.70
REACTIVITY_ERROR:1 0.01 0.05 0.06 0.01 0.01 0.04
ANNOTATION_DATA:2 modifier:2A3 temperature:24C
REACTIVITY:2 0.20 0.88 1.05 0.08 0.03 0.65
"""


@pytest.fixture()
def entry(tmp_path):
    p = tmp_path / "test.rdat"
    p.write_text(SAMPLE)
    return parse_rdat(p)


def test_header_fields(entry):
    assert entry.name == "test_construct"
    assert entry.sequence == "GGAAACCUUG"
    assert entry.structure == "((((....))"
    assert entry.offset == 0
    assert entry.seqpos == [3, 4, 5, 6, 7, 8]


def test_file_level_annotations(entry):
    assert entry.annotations["experimenttype"] == ["StandardState"]
    assert entry.annotations["chemical"] == ["MgCl2:10mM"]


def test_two_traces_with_probes(entry):
    assert len(entry.traces) == 2
    assert entry.traces[0].probe == "dms"
    assert entry.traces[1].probe == "2a3"


def test_reactivity_values(entry):
    np.testing.assert_allclose(
        entry.traces[0].reactivity, [0.10, 0.95, 1.20, 0.05, 0.02, 0.70]
    )
    np.testing.assert_allclose(
        entry.traces[0].errors, [0.01, 0.05, 0.06, 0.01, 0.01, 0.04]
    )
    assert entry.traces[1].errors is None


def test_mapping_onto_sequence_positions(entry):
    # SEQPOS 3..8 with OFFSET 0 means sequence indices 2..7 inclusive.
    mapped = entry.reactivity_on_sequence(entry.traces[0])
    assert len(mapped) == len(entry.sequence)
    assert math.isnan(mapped[0]) and math.isnan(mapped[1])   # unmeasured 5' end
    np.testing.assert_allclose(mapped[2:8], [0.10, 0.95, 1.20, 0.05, 0.02, 0.70])
    assert math.isnan(mapped[8]) and math.isnan(mapped[9])   # unmeasured 3' end


def test_offset_shifts_the_mapping(tmp_path):
    # OFFSET 10 means SEQPOS 13 is sequence index 2, not 12. Getting this wrong
    # silently shifts every reactivity value against the structure.
    p = tmp_path / "offset.rdat"
    p.write_text(SAMPLE.replace("OFFSET 0", "OFFSET 10")
                       .replace("SEQPOS 3 4 5 6 7 8", "SEQPOS 13 14 15 16 17 18"))
    e = parse_rdat(p)
    mapped = e.reactivity_on_sequence(e.traces[0])
    np.testing.assert_allclose(mapped[2:8], [0.10, 0.95, 1.20, 0.05, 0.02, 0.70])


def test_dna_sequence_is_converted_to_rna(tmp_path):
    p = tmp_path / "dna.rdat"
    p.write_text(SAMPLE.replace("SEQUENCE GGAAACCUUG", "SEQUENCE GGAAACCTTG"))
    assert parse_rdat(p).sequence == "GGAAACCUUG"


def test_missing_seqpos_defaults_to_whole_construct(tmp_path):
    p = tmp_path / "noseqpos.rdat"
    p.write_text("\n".join(
        line for line in SAMPLE.splitlines() if not line.startswith("SEQPOS")
    ))
    e = parse_rdat(p)
    assert e.seqpos == list(range(1, 11))


def test_non_numeric_reactivity_becomes_nan(tmp_path):
    p = tmp_path / "bad.rdat"
    p.write_text(SAMPLE.replace("0.10 0.95", "NA 0.95"))
    e = parse_rdat(p)
    assert math.isnan(e.traces[0].reactivity[0])
    assert e.traces[0].reactivity[1] == pytest.approx(0.95)
