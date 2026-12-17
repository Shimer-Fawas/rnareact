"""A deposition the annotator refuses must not take the run down with it.

1QZA is a phosphate trace: 75 atoms, every one named P, no base atoms at all.
Barnaba responds by calling sys.exit(1) (nucleic.py:86), which raises
SystemExit -- a BaseException, not an Exception. A handler written as
``except Exception`` therefore misses it, and one such file ends a 2169-file
run at whatever point it is reached.
"""
from pathlib import Path

import pytest

biotite = pytest.importorskip("biotite")

from rnareact.data.annotate_pairs import annotate_structure, main  # noqa: E402
from rnareact.structure import load_rna_chains  # noqa: E402

DATA = Path(__file__).parent / "data"
TRACE = DATA / "1qza.cif"
pytestmark = pytest.mark.skipif(not TRACE.exists(), reason="run scripts/fetch_test_data.sh")


def test_phosphate_trace_has_no_usable_bases():
    chains = load_rna_chains(TRACE, min_length=1)
    assert chains, "the trace should still parse as a chain"
    with_bases = sum(
        1 for c in chains for r in c.residues if r.base_centroid() is not None
    )
    assert with_bases == 0


def test_annotation_of_a_trace_yields_no_pairs_and_does_not_raise():
    chains = load_rna_chains(TRACE, min_length=1)
    assert annotate_structure(chains) == []


def test_a_run_containing_a_trace_still_completes(tmp_path):
    """The whole point: a bad structure is counted, not fatal."""
    import shutil

    structures = tmp_path / "structures"
    structures.mkdir()
    shutil.copy(TRACE, structures / "1qza.cif")
    shutil.copy(DATA / "1ehz.cif", structures / "1ehz.cif")

    out = tmp_path / "pairs.csv"
    rc = main(["--structures", str(structures), "--out", str(out),
               "--annotator", "builtin", "--allow-untyped"])
    assert rc == 0
    assert out.exists()

    import pandas as pd
    df = pd.read_csv(out)
    # The usable structure is annotated; the trace contributes nothing.
    assert set(df["source"]) == {"1EHZ"}
    assert len(df) > 20


def test_system_exit_from_an_annotator_is_caught(tmp_path, monkeypatch):
    """Simulate barnaba's sys.exit on one file and require the run to finish."""
    import shutil

    import rnareact.data.annotate_pairs as ap

    structures = tmp_path / "structures"
    structures.mkdir()
    shutil.copy(DATA / "1ehz.cif", structures / "1ehz.cif")
    shutil.copy(DATA / "157d.cif", structures / "157d.cif")

    seen = []

    def exploding(cif, log=None):
        seen.append(cif.stem)
        if cif.stem == "157d":
            raise SystemExit(1)
        # Non-empty, or the end-to-end preflight on the bundled tRNA refuses.
        return {(("A", 1, ""), ("A", 72, "")): "WWc"}

    monkeypatch.setattr(ap, "_barnaba_pairs", exploding)

    out = tmp_path / "pairs.csv"
    rc = ap.main(["--structures", str(structures), "--out", str(out),
                  "--annotator", "barnaba"])
    # One call is the preflight probe, then both structures.
    assert seen.count("157d") == 1, "the exiting file should have been attempted"
    assert seen.count("1ehz") >= 1
    assert out.exists(), "the run must still write its table"
    assert rc != 2, "a single SystemExit must not abort the run"
