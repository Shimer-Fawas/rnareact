"""Reader for RDAT, the RNA Mapping Database's chemical-mapping format.

An RDAT file holds one construct's sequence and one or more reactivity traces,
each with its own annotations (probe, temperature, buffer). The format is
line-oriented with ``KEY value`` records and ``KEY:index value`` records for
the per-trace data.

This is the piece of the reactivity pipeline that is worth unit-testing: the
download endpoint changes, the format does not.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import re

import numpy as np

__all__ = ["RdatTrace", "RdatEntry", "parse_rdat"]


@dataclass
class RdatTrace:
    """One reactivity trace over the construct."""

    index: int
    reactivity: np.ndarray
    errors: np.ndarray | None = None
    annotations: dict[str, list[str]] = field(default_factory=dict)
    #: The line key this trace's values came from, for files that carry no
    #: ``datatype`` annotation.
    source_key: str = ""

    @property
    def datatype(self) -> str:
        """The ``datatype`` annotation, e.g. ``REACTIVITY:rho`` or ``READS``."""
        vals = self.annotations.get("datatype")
        return vals[0] if vals else ""

    @property
    def kind(self) -> str:
        """``reactivity``, ``error``, ``reads`` or ``unknown``.

        A single DATA-dialect entry interleaves all three: the reactivity
        itself (mean about 1), the raw sequencing read counts behind it (mean
        in the thousands) and the error bars, one set per replicate. Taking
        every trace as reactivity makes most of a reactivity table read counts.
        """
        dt = self.datatype.upper()
        if dt:
            if dt.startswith("REACTIVITY_ERROR"):
                return "error"
            if dt.startswith("REACTIVITY"):
                return "reactivity"
            if dt.startswith("READS") or dt.startswith("RAW"):
                return "reads"
            return "unknown"
        key = self.source_key.upper()
        if key.startswith("REACTIVITY_ERROR"):
            return "error"
        if key.startswith("REACTIVITY") or key.startswith("AREA_PEAK"):
            return "reactivity"
        if key.startswith("DATA"):
            # No datatype annotation to go on; DATA is the generic container.
            return "unknown"
        return "unknown"

    @property
    def is_background(self) -> bool:
        """True for a no-modifier control trace."""
        for key in ("modifier", "chemical", "probe"):
            vals = self.annotations.get(key)
            if vals and vals[0].strip().lower() in {"none", "nomod", "no mod"}:
                return True
        return False

    @property
    def probe(self) -> str:
        """Probe name from the trace's own annotations, lowercased.

        Only ``modifier`` and ``probe`` name the probe. ``chemical`` holds the
        buffer and any ligand -- MgCl2, NaCl, HEPES, FMN -- so including it
        here labelled 62% of a 2242-trace table with things like "mgcl2:10mm"
        and "nacl:1m" instead of the probe. Those conditions are real metadata
        and are exposed separately as ``conditions``.
        """
        return _split_probe(self._raw_probe())[0]

    def _raw_probe(self) -> str:
        for key in ("modifier", "probe"):
            vals = self.annotations.get(key)
            if vals and vals[0].strip():
                return vals[0].strip().lower()
        return ""

    @property
    def probe_qualifier(self) -> str:
        """Concentration or dilution carried in the modifier, if any.

        Dilution and concentration series write it into the modifier itself --
        ``1M7:1/2x``, ``DMS:0.125pct``. Left in place, each dilution becomes a
        separate probe category, so the reagent and its strength are split.
        """
        return _split_probe(self._raw_probe())[1]

    @property
    def conditions(self) -> list[str]:
        """Buffer and ligand annotations, e.g. ``MgCl2:10mM``, ``FMN:200uM``.

        For a riboswitch the ligand concentration distinguishes the bound from
        the free state, which changes the reactivity profile, so this is worth
        carrying rather than discarding.
        """
        return list(self.annotations.get("chemical", []))


@dataclass
class RdatEntry:
    """One RDAT construct: its sequence, its seqpos map and its traces."""

    name: str = ""
    sequence: str = ""
    structure: str = ""
    offset: int = 0
    seqpos: list[int] = field(default_factory=list)
    annotations: dict[str, list[str]] = field(default_factory=dict)
    traces: list[RdatTrace] = field(default_factory=list)
    source: str = ""

    def conditions_for(self, trace: RdatTrace) -> list[str]:
        """Trace conditions, falling back to the entry's own."""
        return trace.conditions or list(self.annotations.get("chemical", []))

    def probe_for(self, trace: RdatTrace) -> str:
        """The trace's probe, falling back to the entry's own modifier.

        Most entries declare the modifier once at entry level; only
        mutate-and-map style files repeat it per trace. Reading the trace alone
        leaves the probe empty for entries the catalogue plainly labels DMS or
        1M7.
        """
        if trace.probe:
            return trace.probe
        for key in ("modifier", "probe"):
            if key in self.annotations and self.annotations[key]:
                return _split_probe(self.annotations[key][0].lower())[0]
        return ""

    def probe_qualifier_for(self, trace: RdatTrace) -> str:
        """The trace's probe qualifier, falling back to the entry's."""
        if trace.probe_qualifier:
            return trace.probe_qualifier
        for key in ("modifier", "probe"):
            if key in self.annotations and self.annotations[key]:
                return _split_probe(self.annotations[key][0].lower())[1]
        return ""

    def reactivity_on_sequence(self, trace: RdatTrace) -> np.ndarray:
        """Map a trace onto full sequence positions, ``nan`` where unmeasured.

        RDAT indexes reactivity by ``SEQPOS``, which is in author numbering and
        usually covers only part of the construct. Joining to a structure needs
        one value per sequence position, so unmeasured positions become ``nan``
        rather than silently shifting the alignment.
        """
        out = np.full(len(self.sequence), np.nan)
        for value, pos in zip(trace.reactivity, self.seqpos):
            idx = pos - self.offset - 1
            if 0 <= idx < len(out):
                out[idx] = value
        return out


def _floats(tokens: list[str]) -> np.ndarray:
    vals = []
    for tok in tokens:
        try:
            vals.append(float(tok))
        except ValueError:
            vals.append(np.nan)
    return np.array(vals)


def _split_probe(raw: str) -> tuple[str, str]:
    """``"1m7:1/2x"`` -> ``("1m7", "1/2x")``; ``"dms"`` -> ``("dms", "")``."""
    base, _, qualifier = raw.partition(":")
    return base.strip(), qualifier.strip()


def _parse_annotation(tokens: list[str]) -> dict[str, list[str]]:
    """RDAT annotations are ``key:value`` tokens, repeated keys allowed."""
    out: dict[str, list[str]] = {}
    for tok in tokens:
        if ":" not in tok:
            continue
        key, _, value = tok.partition(":")
        out.setdefault(key.strip().lower(), []).append(value.strip())
    return out


def parse_rdat(path: str | Path) -> RdatEntry:
    """Parse one RDAT file."""
    path = Path(path)
    entry = RdatEntry(source=str(path))
    traces: dict[int, RdatTrace] = {}

    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # RDAT is TAB-delimited. Splitting on a space instead puts the first
        # space of a multi-word value into the key -- "NAME\t16S rRNA, h44,
        # E. coli" yields the key "NAME\t16S", which matches nothing, so every
        # header field comes back empty while REACTIVITY lines still parse
        # (their key is followed by spaces). Tabs first, whitespace as fallback
        # for the rare file that uses spaces throughout.
        if "\t" in line:
            key, _, rest = line.partition("\t")
        else:
            key, _, rest = line.partition(" ")
        key = key.strip()
        tokens = rest.split()
        upper = key.upper()

        if upper == "NAME":
            entry.name = rest.strip()
        elif upper == "SEQUENCE":
            entry.sequence = rest.strip().replace(" ", "").upper().replace("T", "U")
        elif upper == "STRUCTURE":
            entry.structure = rest.strip().replace(" ", "")
        elif upper == "OFFSET":
            entry.offset = int(float(tokens[0])) if tokens else 0
        elif upper == "SEQPOS":
            # SEQPOS tokens carry the base as a prefix: "A1430", "G1432".
            # Library entries use "X" for an unspecified base ("X281"), so the
            # prefix cannot be a fixed alphabet -- take the trailing number.
            entry.seqpos = [n for n in (_seqpos_number(t) for t in tokens)
                            if n is not None]
        elif upper == "ANNOTATION":
            # Several ANNOTATION lines per entry are normal; merge rather than
            # letting the last one win.
            for k, v in _parse_annotation(tokens).items():
                entry.annotations.setdefault(k, []).extend(v)
        elif upper == "COMMENT":
            entry.annotations.setdefault("comment", []).append(rest.strip())
        elif upper.startswith("DATA_ANNOTATION"):
            # Newer RDAT files write DATA_ANNOTATION:n / DATA:n where older
            # ones write ANNOTATION_DATA:n / REACTIVITY:n. Both dialects are
            # in the archive -- about half the entries sampled used this one,
            # and handling only the older spelling silently yields zero traces.
            idx = _trace_index(key)
            traces.setdefault(idx, RdatTrace(idx, np.array([])))
            for k, v in _parse_annotation(tokens).items():
                traces[idx].annotations.setdefault(k, []).extend(v)
        elif upper.startswith("ANNOTATION_DATA"):
            idx = _trace_index(key)
            traces.setdefault(idx, RdatTrace(idx, np.array([])))
            traces[idx].annotations = _parse_annotation(tokens)
        elif upper.startswith("REACTIVITY_ERROR"):
            idx = _trace_index(key)
            traces.setdefault(idx, RdatTrace(idx, np.array([])))
            traces[idx].errors = _floats(tokens)
            traces[idx].source_key = traces[idx].source_key or upper
        elif (upper.startswith("REACTIVITY") or upper.startswith("AREA_PEAK")
              or upper.startswith("DATA")):
            idx = _trace_index(key)
            traces.setdefault(idx, RdatTrace(idx, np.array([])))
            traces[idx].reactivity = _floats(tokens)
            traces[idx].source_key = upper

    entry.traces = [traces[i] for i in sorted(traces)]
    if entry.sequence and not entry.seqpos:
        # Some entries omit SEQPOS; assume the trace covers the construct.
        entry.seqpos = list(range(entry.offset + 1, entry.offset + 1 + len(entry.sequence)))
    return entry


def _seqpos_number(token: str) -> int | None:
    """The position from a SEQPOS token, or None if it holds no number."""
    m = re.search(r"-?\d+", token)
    return int(m.group()) if m else None


def _trace_index(key: str) -> int:
    _, _, suffix = key.partition(":")
    try:
        return int(suffix)
    except ValueError:
        return 1
