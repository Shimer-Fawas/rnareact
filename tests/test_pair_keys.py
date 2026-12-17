"""Both sides of the LW lookup must build identical keys.

This is the test whose absence let a whole annotation run finish with every
pair untyped: the annotators keyed on (resseq, chain) while ``annotate_chain``
keyed on (resseq, insertion), so no lookup ever matched and the output looked
merely empty rather than broken.
"""
from pathlib import Path

import pytest

biotite = pytest.importorskip("biotite")

from rnareact.data.annotate_pairs import (  # noqa: E402
    _parse_dssr_id,
    annotate_chain,
    pair_key,
)
from rnareact.structure import load_rna_chains  # noqa: E402

CIF = Path(__file__).parent / "data" / "1ehz.cif"
pytestmark = pytest.mark.skipif(not CIF.exists(), reason="run scripts/fetch_test_data.sh")


def test_pair_key_normalises_types():
    assert pair_key("A", 10) == ("A", 10, "")
    assert pair_key("A", "10", None) == ("A", 10, "")
    assert pair_key("A", 10, " B ") == ("A", 10, "B")


def test_dssr_ids_parse_to_pair_keys():
    assert _parse_dssr_id("A.G10") == ("A", 10, "")
    assert _parse_dssr_id("A.PSU39") == ("A", 39, "")
    assert _parse_dssr_id("B.G20^A") == ("B", 20, "A")
    with pytest.raises(ValueError):
        _parse_dssr_id("A.GGG")


def test_annotate_chain_finds_keys_built_by_pair_key():
    """Build the lookup the way an annotator does and require it to attach.

    If this fails, the annotators and the merge disagree and every run comes
    back 0.0% typed.
    """
    chain = load_rna_chains(CIF)[0]

    # Type every pair the detector finds, using the annotators' own key helper.
    untyped = annotate_chain(chain, lw_by_key=None)
    assert untyped, "detector found no pairs in 1EHZ"

    lw_by_key = {}
    for row in untyped:
        a = pair_key(row["i_chain"], row["i_resseq"])
        b = pair_key(row["j_chain"], row["j_resseq"])
        lw_by_key[tuple(sorted((a, b)))] = "cWW"

    typed = annotate_chain(chain, lw_by_key=lw_by_key)
    assert len(typed) == len(untyped)
    assert all(row["lw"] == "cWW" for row in typed), (
        "annotate_chain did not match keys built by pair_key -- "
        "the two sides of the LW lookup have diverged"
    )
