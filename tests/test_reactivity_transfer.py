"""Reactivity must land on the right residues.

The check that settles it is chemical rather than computational: 1M7 acylates
the flexible 2'-OH of an unconstrained nucleotide, so a paired and stacked
residue is protected and reads low. If the transfer is in the correct frame,
paired residues of a structure must be markedly less reactive than unpaired
ones; if it is off by even a few positions, that separation disappears.

The fixtures are PDB 1Y26 (the V. vulnificus add adenine riboswitch bound to
adenine) and RMDB ADDRSW_1M7_0006, whose 155 nt construct contains the 71 nt
aptamer. Measured here: paired median 0.061 against unpaired 0.254, a 4.2-fold
difference at p = 3.5e-4, collapsing to p = 0.33 under a 3-residue shift.
"""
from pathlib import Path

import numpy as np
import pytest

from rnareact.data.build_training_table import as_array, residue_reactivity
from rnareact.data.join_benchmark import align_mapping
from rnareact.data.rdat import parse_rdat
from rnareact.structure import detect_base_pairs, load_rna_chains

DATA = Path(__file__).parent / "data"
CIF = DATA / "1y26.cif"
RDAT = DATA / "ADDRSW_1M7_0006.rdat"
pytestmark = pytest.mark.skipif(
    not (CIF.exists() and RDAT.exists()), reason="run scripts/fetch_test_data.sh")


@pytest.fixture(scope="module")
def mapped():
    entry = parse_rdat(RDAT)
    traces = [t for t in entry.traces if len(t.reactivity) and t.kind == "reactivity"]
    assert traces, "the fixture should hold a reactivity trace"
    values = as_array(entry.reactivity_on_sequence(traces[0]))
    chain = load_rna_chains(CIF, min_length=1)[0]
    chain_seq = "".join(r.name for r in chain.residues)
    return chain, residue_reactivity(entry.sequence.upper().replace("T", "U"),
                                     chain_seq, values)


def test_the_aptamer_is_found_inside_the_construct(mapped):
    chain, react = mapped
    assert len(chain.residues) == 71
    # Nearly every residue of the aptamer should receive a value.
    assert len(react) >= 0.9 * len(chain.residues)


def test_alignment_is_monotonic_and_in_frame():
    entry = parse_rdat(RDAT)
    chain = load_rna_chains(CIF, min_length=1)[0]
    chain_seq = "".join(r.name for r in chain.residues)
    m = align_mapping(entry.sequence.upper().replace("T", "U"), chain_seq)
    assert m, "the construct should align to the chain"
    qs = sorted(m)
    assert all(m[a] < m[b] for a, b in zip(qs, qs[1:])), "alignment must not cross"
    # The construct carries adapters, so the match starts well into it.
    assert min(qs) > 0


def test_paired_residues_are_protected(mapped):
    chain, react = mapped
    paired_idx = {i for pair in detect_base_pairs(chain) for i in pair}
    paired = [v for i, v in react.items() if i in paired_idx]
    unpaired = [v for i, v in react.items() if i not in paired_idx]
    assert len(paired) > 10 and len(unpaired) >= 3

    assert np.median(unpaired) > np.median(paired), (
        "1M7 should read higher at unpaired positions"
    )
    assert np.median(unpaired) > 2 * np.median(paired), (
        "the separation should be large, not marginal"
    )


def test_a_shifted_transfer_loses_the_separation(mapped):
    """The negative control: a wrong frame must not look right."""
    chain, react = mapped
    paired_idx = {i for pair in detect_base_pairs(chain) for i in pair}

    def ratio(mapping):
        p = [v for i, v in mapping.items() if i in paired_idx]
        u = [v for i, v in mapping.items() if i not in paired_idx]
        if not p or not u or np.median(p) <= 0:
            return 1.0
        return float(np.median(u) / np.median(p))

    true_ratio = ratio(react)
    shifted_ratio = ratio({i + 3: v for i, v in react.items()})
    assert true_ratio > 2.0
    assert shifted_ratio < true_ratio / 2, (
        "shifting the frame should destroy the protection signal"
    )
