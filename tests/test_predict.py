"""Evaluation tests.

The scoring, not the loss, is what answers this project's question, so the
properties that make it honest are pinned here: detection scored over the whole
triangle rather than the training mask, distances decoded to Angstroms so they
compare against the motif baseline, and counts pooled before rates.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rnareact.eval.metrics import BasePair, inf_by_class
from rnareact.eval.predict import (
    aggregate,
    annotated_pairs,
    decode_distances,
    decode_pairs,
    family_counts,
    score_distances,
)
from rnareact.model.heads import LW_CLASSES, AuxDistHead

RANGES = {"P_P": (8.0, 24.0)}


class TestDecodeDistances:
    def test_a_concentrated_distribution_decodes_to_its_bin(self):
        head = AuxDistHead(c_in=8, atom_pairs=("P_P",), bin_ranges=RANGES, no_bins=36)
        centers = head.bin_centers("P_P")
        logits = torch.full((36, 3, 3), -20.0)
        logits[10] = 20.0
        decoded = decode_distances(logits, head, "P_P")
        assert np.allclose(decoded, float(centers[10]), atol=1e-3)

    def test_expectation_is_used_not_the_argmax(self):
        """With 36 bins the argmax quantises to the bin width, putting a floor
        under the MAE that has nothing to do with the model."""
        head = AuxDistHead(c_in=8, atom_pairs=("P_P",), bin_ranges=RANGES, no_bins=36)
        centers = head.bin_centers("P_P")
        logits = torch.full((36, 1, 1), -20.0)
        logits[10] = logits[11] = 20.0        # equal mass on two bins
        decoded = float(decode_distances(logits, head, "P_P")[0, 0])
        midpoint = float((centers[10] + centers[11]) / 2)
        assert abs(decoded - midpoint) < 1e-3
        assert abs(decoded - float(centers[10])) > 1e-3


class TestScoreDistances:
    def _mask(self, length=4, pairs=((0, 3), (1, 2))):
        mask = np.zeros((length, length), dtype=bool)
        for i, j in pairs:
            mask[i, j] = mask[j, i] = True
        return mask

    def test_perfect_prediction(self):
        target = np.zeros((4, 4))
        mask = self._mask()
        target[0, 3] = target[3, 0] = 18.0
        target[1, 2] = target[2, 1] = 12.0
        out = score_distances(target.copy(), target, mask)
        assert out["n"] == 2
        assert out["mae"] == pytest.approx(0.0)
        assert out["r2"] == pytest.approx(1.0)

    def test_predicting_the_mean_scores_zero_r2(self):
        target = np.zeros((4, 4))
        mask = self._mask()
        target[0, 3] = target[3, 0] = 18.0
        target[1, 2] = target[2, 1] = 12.0
        predicted = np.full((4, 4), 15.0)
        out = score_distances(predicted, target, mask)
        assert out["r2"] == pytest.approx(0.0, abs=1e-9)
        assert out["mae"] == pytest.approx(3.0)

    def test_nothing_measured_is_not_a_zero_score(self):
        out = score_distances(np.zeros((4, 4)), np.zeros((4, 4)),
                              np.zeros((4, 4), dtype=bool))
        assert out["n"] == 0 and np.isnan(out["mae"]) and np.isnan(out["r2"])

    def test_only_masked_positions_count(self):
        target = np.zeros((4, 4))
        target[0, 3] = target[3, 0] = 18.0
        predicted = np.full((4, 4), 99.0)
        predicted[0, 3] = predicted[3, 0] = 18.0
        out = score_distances(predicted, target, self._mask(pairs=((0, 3),)))
        assert out["mae"] == pytest.approx(0.0)


class TestDecodePairs:
    def _logits(self, length=12, paired=((0, 8),), family=1):
        logits = torch.zeros(len(LW_CLASSES), length, length)
        logits[0] = 10.0                       # default: no pair
        for i, j in paired:
            logits[0, i, j] = logits[0, j, i] = -10.0
            logits[family, i, j] = logits[family, j, i] = 10.0
        return logits

    def test_finds_the_predicted_pair(self):
        pairs = decode_pairs(self._logits(), classes=LW_CLASSES,
                             sequence="ACGU" * 3)
        assert len(pairs) == 1
        assert (pairs[0].i, pairs[0].j) == (0, 8)
        assert pairs[0].lw == LW_CLASSES[1]

    def test_scores_the_whole_triangle_not_a_mask(self):
        """Scoring only at annotated positions tells the model where to look."""
        logits = torch.zeros(len(LW_CLASSES), 12, 12)
        logits[1] = 10.0                       # everything called a pair
        pairs = decode_pairs(logits, classes=LW_CLASSES, sequence="A" * 12,
                             min_separation=4)
        expected = len(np.triu_indices(12, k=4)[0])
        assert len(pairs) == expected

    def test_minimum_separation_is_respected(self):
        logits = torch.zeros(len(LW_CLASSES), 10, 10)
        logits[1] = 10.0
        pairs = decode_pairs(logits, classes=LW_CLASSES, sequence="A" * 10,
                             min_separation=6)
        assert pairs and all(abs(p.j - p.i) >= 6 for p in pairs)

    def test_threshold_controls_calling(self):
        logits = torch.zeros(len(LW_CLASSES), 10, 10)
        logits[0] = 1.0                        # mild preference for "no pair"
        permissive = decode_pairs(logits, classes=LW_CLASSES, sequence="A" * 10,
                                  threshold=0.1)
        strict = decode_pairs(logits, classes=LW_CLASSES, sequence="A" * 10,
                              threshold=0.95)
        assert len(permissive) > len(strict)

    def test_bases_are_attached_for_canonicality(self):
        pairs = decode_pairs(self._logits(length=12, paired=((0, 8),)),
                             classes=LW_CLASSES, sequence="G" + "A" * 7 + "C" + "A" * 3)
        assert pairs[0].bases == ("G", "C")


class TestAnnotatedPairs:
    class Example:
        def __init__(self, labels, mask):
            self.lw_labels = labels
            self.lw_mask = mask

    def test_untypeable_pairs_are_not_reference_pairs(self):
        """lw == XXX is masked as a pair but carries no family, so it cannot be
        scored as a recovered family."""
        labels = np.zeros((6, 6), dtype=np.int64)
        mask = np.zeros((6, 6), dtype=bool)
        labels[0, 5] = labels[5, 0] = 1
        mask[0, 5] = mask[5, 0] = True
        mask[1, 4] = mask[4, 1] = True          # masked, label 0
        pairs = annotated_pairs(self.Example(labels, mask), LW_CLASSES, "ACGUAC")
        assert len(pairs) == 1 and (pairs[0].i, pairs[0].j) == (0, 5)


class TestFamilyCounts:
    def test_canonical_and_non_canonical_are_split(self):
        reference = [BasePair(0, 10, "cWW", ("G", "C")),
                     BasePair(2, 8, "tWH", ("A", "G"))]
        model = [BasePair(0, 10, "cWW", ("G", "C"))]
        out = family_counts(reference, model)
        assert out["canonical"]["hits"] == 1
        assert out["canonical"]["recall"] == pytest.approx(1.0)
        assert out["non_canonical"]["reference"] == 1
        assert out["non_canonical"]["hits"] == 0
        assert out["non_canonical"]["f1"] == 0.0

    def test_perfect_recovery(self):
        reference = [BasePair(0, 10, "tWH", ("A", "G"))]
        out = family_counts(reference, list(reference))
        assert out["non_canonical"]["f1"] == pytest.approx(1.0)

    def test_unknown_bases_are_not_asserted_canonical(self):
        out = family_counts([BasePair(0, 10, "cWW")], [])
        assert out["non_canonical"]["reference"] == 1
        assert out["canonical"]["reference"] == 0


class TestAggregate:
    def _structure(self, ref, hits, predicted, n, mae, r2, inf_nwc):
        return {
            "pairs": {name: {"reference": ref, "predicted": predicted, "hits": hits,
                             "precision": 0.0, "recall": 0.0, "f1": 0.0}
                      for name in ("canonical", "non_canonical", "all")},
            # The keys inf_by_class actually writes. This fixture used to
            # spell them "all"/"wc"/"nwc" -- the names aggregate was reading --
            # so it passed while the real pipeline reported nan over n = 0.
            "inf": {"inf_all": 0.5, "inf_wc": 0.9, "inf_nwc": inf_nwc},
            "distances": {"P_P": {"n": n, "mae": mae, "r2": r2}},
        }

    def test_counts_are_pooled_before_rates(self):
        """Averaging per-structure F1 would weight a 16-nt hairpin equally with
        a 120-nt ribozyme."""
        small = self._structure(ref=1, hits=1, predicted=1, n=1, mae=0.1, r2=1.0,
                                inf_nwc=1.0)
        large = self._structure(ref=99, hits=0, predicted=0, n=99, mae=5.0, r2=0.0,
                                inf_nwc=0.0)
        pooled = aggregate([small, large])
        assert pooled["non_canonical"]["reference"] == 100
        assert pooled["non_canonical"]["recall"] == pytest.approx(0.01)
        # A naive mean of the two per-structure recalls would be 0.5.
        assert pooled["non_canonical"]["recall"] < 0.1

    def test_distance_mae_is_weighted_by_pair_count(self):
        pooled = aggregate([
            self._structure(1, 1, 1, n=1, mae=0.0, r2=1.0, inf_nwc=1.0),
            self._structure(1, 1, 1, n=99, mae=10.0, r2=0.0, inf_nwc=1.0),
        ])
        assert pooled["distances"]["P_P"]["mae"] == pytest.approx(9.9)
        assert pooled["distances"]["P_P"]["n"] == 100

    def test_undefined_inf_is_excluded_not_counted_as_zero(self):
        pooled = aggregate([
            self._structure(1, 1, 1, 1, 0.1, 1.0, inf_nwc=float("nan")),
            self._structure(1, 1, 1, 1, 0.1, 1.0, inf_nwc=0.4),
        ])
        assert pooled["inf_n"]["nwc"] == 1
        assert pooled["inf_median"]["nwc"] == pytest.approx(0.4)


class TestInfSurvivesAggregation:
    """aggregate() read "all"/"wc"/"nwc"; inf_by_class writes inf_all/inf_wc/
    inf_nwc. Every lookup missed, .get(..., nan) dropped it, and INF-nwc came
    back nan over n = 0 while the reference held thousands of pairs."""

    def _structure(self, reference, model):
        return {
            "source": "1ABC", "length": 20,
            "pairs": family_counts(reference, model),
            "inf": inf_by_class(reference, model),
            "distances": {},
        }

    def test_aggregate_reports_finite_inf(self):
        reference = [BasePair(i=0, j=9, lw="cWW", bases=("G", "C")),
                     BasePair(i=2, j=7, lw="tHS", bases=("A", "G"))]
        model = list(reference)
        pooled = aggregate([self._structure(reference, model)])
        assert pooled["inf_n"]["nwc"] == 1, "the non-canonical pair was dropped"
        assert pooled["inf_median"]["nwc"] == pytest.approx(1.0)
        assert pooled["inf_median"]["wc"] == pytest.approx(1.0)

    def test_the_key_names_match_inf_by_class(self):
        reference = [BasePair(i=0, j=9, lw="tHS", bases=("A", "G"))]
        produced = inf_by_class(reference, reference)
        for name in ("all", "wc", "nwc"):
            assert f"inf_{name}" in produced, (
                f"aggregate() looks up inf_{name}; inf_by_class must write it"
            )

    def test_a_missed_non_canonical_pair_scores_zero_not_nan(self):
        reference = [BasePair(i=0, j=9, lw="tHS", bases=("A", "G"))]
        model = [BasePair(i=1, j=8, lw="tHS", bases=("A", "G"))]
        pooled = aggregate([self._structure(reference, model)])
        assert pooled["inf_n"]["nwc"] == 1
        assert pooled["inf_median"]["nwc"] == 0.0
