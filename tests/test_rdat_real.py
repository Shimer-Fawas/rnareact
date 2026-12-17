"""Parse a real RDAT file from the archive.

The parser was originally written from the format specification alone and was
substantially wrong against real files: RDAT is TAB-delimited, so splitting on
a space put the first space of a multi-word value into the key and every header
field came back empty, while REACTIVITY lines still parsed. Half the sampled
entries also use the DATA / DATA_ANNOTATION dialect rather than
REACTIVITY / ANNOTATION_DATA, and were skipped entirely.

16SRRNA_H44_0001.rdat is a 2 KB published 1M7 entry for E. coli 16S h44.
"""
from pathlib import Path

import numpy as np
import pytest

from rnareact.data.rdat import RdatEntry, RdatTrace, parse_rdat

RDAT = Path(__file__).parent / "data" / "16SRRNA_H44_0001.rdat"
pytestmark = pytest.mark.skipif(not RDAT.exists(), reason="fixture missing")


def test_header_fields_parse():
    e = parse_rdat(RDAT)
    assert e.name == "16S rRNA, h44, E. coli"          # multi-word, comma'd
    assert e.offset == 1429
    assert e.sequence == "AAGAAGUAGGUAGCUUAACCUUCGGGAGGGCGCUUACCACU"
    assert len(e.sequence) == 41


def test_seqpos_tokens_carry_their_base():
    """SEQPOS is written "A1430", not "1430"."""
    e = parse_rdat(RDAT)
    assert len(e.seqpos) == 41
    assert e.seqpos[0] == 1430
    assert e.seqpos[-1] == 1470


def test_reactivity_maps_onto_every_sequence_position():
    e = parse_rdat(RDAT)
    (trace,) = e.traces
    values = e.reactivity_on_sequence(trace)
    assert len(values) == len(e.sequence)
    assert np.isfinite(values).all(), "this entry measures every position"
    assert values.max() == pytest.approx(0.0041, abs=1e-4)


def test_probe_is_found():
    e = parse_rdat(RDAT)
    (trace,) = e.traces
    assert e.probe_for(trace) == "1m7"


def test_comments_are_collected():
    e = parse_rdat(RDAT)
    assert len(e.annotations.get("comment", [])) == 7


def test_annotation_keys_are_lowercased():
    e = parse_rdat(RDAT)
    assert e.annotations.get("experimenttype") == ["StandardState"]


class TestTraceKind:
    """A DATA-dialect entry interleaves reactivity, read counts and errors."""

    def _trace(self, datatype="", modifier="", key="DATA"):
        ann = {}
        if datatype:
            ann["datatype"] = [datatype]
        if modifier:
            ann["modifier"] = [modifier]
        return RdatTrace(1, np.ones(3), annotations=ann, source_key=key)

    def test_reactivity_flavours_count_as_reactivity(self):
        for dt in ["REACTIVITY:rho", "REACTIVITY:theta", "REACTIVITY"]:
            assert self._trace(datatype=dt).kind == "reactivity"

    def test_reads_and_errors_are_separated(self):
        assert self._trace(datatype="READS").kind == "reads"
        assert self._trace(datatype="REACTIVITY_ERROR:rho").kind == "error"

    def test_error_is_not_mistaken_for_reactivity(self):
        """REACTIVITY_ERROR starts with REACTIVITY; order of tests matters."""
        assert self._trace(datatype="REACTIVITY_ERROR").kind != "reactivity"

    def test_line_key_is_the_fallback_without_a_datatype(self):
        assert self._trace(key="REACTIVITY:1").kind == "reactivity"
        assert self._trace(key="REACTIVITY_ERROR:1").kind == "error"

    def test_no_modifier_controls_are_flagged(self):
        assert self._trace(datatype="READS", modifier="none").is_background
        assert self._trace(datatype="REACTIVITY", modifier="nomod").is_background
        assert not self._trace(datatype="REACTIVITY", modifier="1M7").is_background


def test_entry_level_modifier_is_used_when_the_trace_has_none():
    entry = RdatEntry(sequence="ACGU", annotations={"modifier": ["DMS"]})
    trace = RdatTrace(1, np.ones(4))
    assert trace.probe == ""
    assert entry.probe_for(trace) == "dms"


class TestProbeIsNotTheBuffer:
    """``chemical`` holds the buffer and any ligand, never the probe.

    Reading it as the probe labelled 1,391 of 2,242 real traces (62%) with
    things like "mgcl2:10mm" and "nacl:1m".
    """

    def _trace(self, **ann):
        return RdatTrace(1, np.ones(3),
                         annotations={k: [v] for k, v in ann.items()})

    def test_buffer_is_never_the_probe(self):
        for chem in ["MgCl2:10mM", "NaCl:1M", "HEPES:50mM(pH8.0)", "FMN:200uM"]:
            t = self._trace(chemical=chem)
            assert t.probe == "", f"{chem} is a condition, not a probe"

    def test_modifier_is_the_probe(self):
        assert self._trace(modifier="1M7").probe == "1m7"
        assert self._trace(modifier="DMS", chemical="MgCl2:10mM").probe == "dms"

    def test_conditions_are_kept_separately(self):
        t = self._trace(modifier="SHAPE", chemical="FMN:200uM")
        assert t.probe == "shape"
        assert t.conditions == ["FMN:200uM"]

    def test_entry_falls_back_for_probe_but_not_onto_chemicals(self):
        entry = RdatEntry(sequence="ACGU",
                          annotations={"chemical": ["MgCl2:10mM"]})
        trace = RdatTrace(1, np.ones(4))
        assert entry.probe_for(trace) == ""
        assert entry.conditions_for(trace) == ["MgCl2:10mM"]

    def test_entry_conditions_reach_a_trace_that_has_none(self):
        entry = RdatEntry(sequence="ACGU",
                          annotations={"modifier": ["1M7"],
                                       "chemical": ["MgCl2:10mM", "HEPES:50mM"]})
        trace = RdatTrace(1, np.ones(4))
        assert entry.probe_for(trace) == "1m7"
        assert entry.conditions_for(trace) == ["MgCl2:10mM", "HEPES:50mM"]


def test_real_entry_probe_is_the_modifier_not_the_buffer():
    e = parse_rdat(RDAT)
    (trace,) = e.traces
    assert e.probe_for(trace) == "1m7"
    assert not any("mgcl2" in c.lower() for c in [e.probe_for(trace)])
