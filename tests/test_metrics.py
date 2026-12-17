"""Hand-computed checks for eval/metrics.py.

Every expected value here is worked out by hand in the comment above it. These
are the cheapest guard against a fake headline result: INF-nwc is the project's
primary endpoint, so a bug here would be invisible and fatal.
"""
import math

import numpy as np
import pytest

from rnareact.eval.metrics import (
    BasePair,
    inf,
    inf_by_class,
    is_canonical,
    lddt,
    lw_type_recovery,
)


# --------------------------------------------------------------- BasePair
def test_basepair_normalises_order():
    # Given (5, 2) the pair must store (2, 5) and swap the bases with it,
    # so that reference and model agree on identity regardless of input order.
    p = BasePair(5, 2, "cWW", ("G", "C"))
    assert (p.i, p.j) == (2, 5)
    assert p.bases == ("C", "G")
    assert p.key == (2, 5)


def test_basepair_equality_is_order_free():
    assert BasePair(2, 5, "cWW") == BasePair(5, 2, "cWW")


# ------------------------------------------------------------ is_canonical
@pytest.mark.parametrize(
    "lw,bases,expected",
    [
        ("cWW", ("A", "U"), True),    # canonical WC
        ("cWW", ("G", "C"), True),    # canonical WC
        ("cWW", ("G", "U"), True),    # wobble, canonical by default
        ("cWW", ("G", "A"), False),   # cis-WW but not complementary
        ("tHS", ("G", "A"), False),   # the sheared pair FARFAR over-predicts
        ("cSW", ("A", "C"), False),
        ("WCc", None, True),          # Barnaba vocabulary, no bases given
        ("GUc", None, True),
    ],
)
def test_is_canonical(lw, bases, expected):
    assert is_canonical(BasePair(1, 10, lw, bases)) is expected


def test_wobble_can_be_excluded():
    p = BasePair(1, 10, "cWW", ("G", "U"))
    assert is_canonical(p, wobble_is_canonical=False) is False


# --------------------------------------------------------------------- INF
def test_inf_perfect():
    ref = [BasePair(1, 10), BasePair(2, 9), BasePair(3, 8)]
    assert inf(ref, list(ref)) == pytest.approx(1.0)


def test_inf_two_of_three():
    # TP=2, FP=1, FN=1  ->  PPV=2/3, STY=2/3, INF=sqrt(4/9)=2/3
    ref = [BasePair(1, 10), BasePair(2, 9), BasePair(3, 8)]
    mod = [BasePair(1, 10), BasePair(2, 9), BasePair(4, 7)]
    assert inf(ref, mod) == pytest.approx(2 / 3)


def test_inf_no_overlap_is_zero():
    ref = [BasePair(1, 10)]
    mod = [BasePair(2, 9)]
    assert inf(ref, mod) == 0.0


def test_inf_both_empty_is_nan():
    # Undefined, not zero: a model correctly predicting no pairs of a class
    # must not be scored as if it had got them all wrong.
    assert math.isnan(inf([], []))


def test_inf_empty_reference_nonempty_model_is_zero():
    assert inf([], [BasePair(1, 10)]) == 0.0


def test_inf_ignores_lw_family():
    # INF scores the interaction network, not the geometry. A pair found with
    # the wrong family still counts as found; lw_type_recovery is what
    # penalises the wrong geometry.
    ref = [BasePair(1, 10, "cWW", ("G", "C"))]
    mod = [BasePair(1, 10, "tHS", ("G", "C"))]
    assert inf(ref, mod) == pytest.approx(1.0)


# ------------------------------------------------------------ inf_by_class
def test_inf_by_class_splits_wc_and_nwc():
    # Reference: 2 canonical + 2 non-canonical.
    # Model: both canonical correct, both non-canonical placed wrongly.
    # -> inf_wc == 1.0, inf_nwc == 0.0, which is the published orphan-RNA
    #    failure mode this project targets.
    ref = [
        BasePair(1, 20, "cWW", ("G", "C")),
        BasePair(2, 19, "cWW", ("A", "U")),
        BasePair(5, 15, "tHS", ("G", "A")),
        BasePair(6, 14, "cSW", ("A", "C")),
    ]
    mod = [
        BasePair(1, 20, "cWW", ("G", "C")),
        BasePair(2, 19, "cWW", ("A", "U")),
        BasePair(7, 13, "tHS", ("G", "A")),
        BasePair(8, 12, "cSW", ("A", "C")),
    ]
    out = inf_by_class(ref, mod)
    assert out["inf_wc"] == pytest.approx(1.0)
    assert out["inf_nwc"] == 0.0
    assert out["n_ref_wc"] == 2
    assert out["n_ref_nwc"] == 2
    # inf_all: TP=2, FP=2, FN=2 -> PPV=STY=1/2 -> 0.5
    assert out["inf_all"] == pytest.approx(0.5)


def test_inf_nwc_nan_when_no_noncanonical_anywhere():
    ref = [BasePair(1, 20, "cWW", ("G", "C"))]
    out = inf_by_class(ref, list(ref))
    assert math.isnan(out["inf_nwc"])
    assert out["inf_wc"] == pytest.approx(1.0)


# -------------------------------------------------------- lw_type_recovery
def test_lw_type_recovery():
    # 3 reference pairs. Model finds all 3 positions but mistypes one
    # (tHS where the native is cWW -- the exact GGAC&GGAC failure mode).
    ref = [
        BasePair(1, 20, "cWW", ("G", "C")),
        BasePair(5, 15, "tHS", ("G", "A")),
        BasePair(6, 14, "cWW", ("G", "C")),
    ]
    mod = [
        BasePair(1, 20, "cWW", ("G", "C")),
        BasePair(5, 15, "tHS", ("G", "A")),
        BasePair(6, 14, "tHS", ("G", "C")),
    ]
    out = lw_type_recovery(ref, mod)
    assert out["found"] == pytest.approx(1.0)
    assert out["typed"] == pytest.approx(2 / 3)
    assert out["n_ref"] == 3


def test_lw_type_recovery_non_canonical_only():
    ref = [
        BasePair(1, 20, "cWW", ("G", "C")),   # canonical, excluded
        BasePair(5, 15, "tHS", ("G", "A")),   # non-canonical, mistyped below
    ]
    mod = [
        BasePair(1, 20, "cWW", ("G", "C")),
        BasePair(5, 15, "cSW", ("G", "A")),
    ]
    out = lw_type_recovery(ref, mod, only_non_canonical=True)
    assert out["n_ref"] == 1
    assert out["found"] == pytest.approx(1.0)
    assert out["typed"] == 0.0


# -------------------------------------------------------------------- lDDT
def test_lddt_identical_is_one():
    xyz = np.array([[0.0, 0, 0], [3, 0, 0], [6, 0, 0]])
    assert lddt(xyz, xyz, residue_index=[0, 1, 2]) == pytest.approx(1.0)


def test_lddt_hand_computed():
    # ref:   atoms at x = 0, 3, 6      (one atom per residue)
    # model: atom 2 moved to x = 6.6
    # ref distances  d01=3, d02=6,   d12=3
    # model          d01=3, d02=6.6, d12=3.6
    # |diff|          0,     0.6,     0.6     (each counted twice, symmetric)
    # thresholds: 0.5 -> 2/6 = 1/3 ; 1.0, 2.0, 4.0 -> 6/6 = 1 each
    # lDDT = (1/3 + 1 + 1 + 1) / 4 = 0.833333...
    ref = np.array([[0.0, 0, 0], [3, 0, 0], [6, 0, 0]])
    mod = np.array([[0.0, 0, 0], [3, 0, 0], [6.6, 0, 0]])
    assert lddt(ref, mod, residue_index=[0, 1, 2]) == pytest.approx(1 / 3 / 4 + 0.75)


def test_lddt_excludes_intra_residue_pairs():
    # All three atoms in one residue -> no eligible pairs -> undefined.
    xyz = np.array([[0.0, 0, 0], [3, 0, 0], [6, 0, 0]])
    assert math.isnan(lddt(xyz, xyz, residue_index=[0, 0, 0]))


def test_lddt_inclusion_radius_filters_distant_pairs():
    # With a 4 A radius only the 3 A neighbours count; the 6 A pair drops out,
    # so moving atom 2 by 0.6 A only affects d12.
    ref = np.array([[0.0, 0, 0], [3, 0, 0], [6, 0, 0]])
    mod = np.array([[0.0, 0, 0], [3, 0, 0], [6.6, 0, 0]])
    # eligible: (0,1) diff 0, (1,2) diff 0.6, each twice -> 4 values
    # 0.5 -> 2/4 = 0.5 ; others -> 1.0  =>  (0.5 + 3) / 4 = 0.875
    got = lddt(ref, mod, residue_index=[0, 1, 2], inclusion_radius=4.0)
    assert got == pytest.approx(0.875)


def test_lddt_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        lddt(np.zeros((3, 3)), np.zeros((4, 3)), residue_index=[0, 1, 2])


class TestCanonicalClassification:
    """Canonical means cis-WW geometry AND complementary bases.

    Classifying on the label alone counted 6,970 demoted canonical pairs as
    non-canonical in a 2,081-structure table -- 27% of the apparent INF-nwc
    population.
    """

    def test_demoted_canonical_pairs_are_canonical(self):
        # barnaba leaves a C-G that shows only two H-bonds as "WWc".
        for bases in [("C", "G"), ("G", "C"), ("A", "U"), ("U", "A")]:
            p = BasePair(1, 10, lw="WWc", bases=bases)
            assert is_canonical(p), f"{bases} cis-WW should be canonical"

    def test_demoted_wobble_is_canonical_by_default(self):
        p = BasePair(1, 10, lw="WWc", bases=("G", "U"))
        assert is_canonical(p) is True
        assert is_canonical(p, wobble_is_canonical=False) is False

    def test_genuinely_non_canonical_cis_ww_is_not_canonical(self):
        for bases in [("A", "G"), ("A", "C"), ("A", "A"), ("G", "G"),
                      ("U", "U"), ("C", "U"), ("C", "C")]:
            p = BasePair(1, 10, lw="WWc", bases=bases)
            assert not is_canonical(p), f"{bases} cis-WW is non-canonical"

    def test_asserted_labels_still_work(self):
        assert is_canonical(BasePair(1, 10, lw="WCc", bases=("A", "U")))
        assert is_canonical(BasePair(1, 10, lw="GUc", bases=("G", "U")))
        assert is_canonical(BasePair(1, 10, lw="WCc"))
        assert is_canonical(BasePair(1, 10, lw="GUc"))

    def test_non_cis_ww_families_are_never_canonical(self):
        for lw in ["WHt", "SHc", "HSc", "SSt", "HWc", "WSc", "HHt"]:
            p = BasePair(1, 10, lw=lw, bases=("C", "G"))
            assert not is_canonical(p), f"{lw} is not cis-WW"

    def test_bare_family_without_bases_refuses_to_guess(self):
        """The ambiguity that caused the miscount must not resolve silently."""
        for lw in ["cWW", "WWc"]:
            with pytest.raises(ValueError, match="without bases"):
                is_canonical(BasePair(1, 10, lw=lw))

    def test_unassigned_contacts_are_not_canonical(self):
        assert not is_canonical(BasePair(1, 10, lw="XXX", bases=("C", "G")))
        assert not is_canonical(BasePair(1, 10, lw="", bases=("C", "G")))
