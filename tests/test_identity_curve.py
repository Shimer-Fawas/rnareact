"""The curve that separates homology from ordinary overfitting.

A train/test gap is produced by any overfit model on any split. Performance
rising with identity-to-training, measured on one held-out set with one
checkpoint, is produced only by homology.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rnareact.eval.identity_curve import (
    aggregate_bins,
    bin_label,
    by_structure,
    join_metrics,
    word_size,
)


class TestIdentityPerStructure:
    def test_a_structure_takes_its_closest_chain(self):
        """One chain homologous to training carries the whole prediction, so
        the max is the honest summary, not the mean."""
        assert by_structure({"1ABC_A": 0.80, "1ABC_B": 0.95}) == {"1ABC": 0.95}

    def test_an_unmatched_structure_is_zero_not_missing(self):
        assert by_structure({"2XYZ_A": 0.0}) == {"2XYZ": 0.0}

    def test_bins_are_continuous_and_cover_the_low_range(self):
        """The split cuts at 90%, so the informative range is below 80% --
        exactly where cd-hit-est refuses to run."""
        assert bin_label(0.0) == "<30%"
        assert bin_label(0.29) == "<30%"
        assert bin_label(0.30) == "30-50%"
        assert bin_label(0.85) == "80-90%"
        assert bin_label(0.95) == ">=90%"

    def test_word_sizes_follow_cd_hits_bands(self):
        assert [word_size(t) for t in (0.95, 0.90, 0.85, 0.80, 0.70)] \
            == [10, 8, 6, 5, 4]


class TestJoinAndAggregate:
    def _entry(self, source, r2, inf, ref, pred, hits):
        return {
            "source": source, "length": 40,
            "distances": {"C1p_C1p": {"n": 100, "mae": 0.5, "r2": r2}},
            "inf": {"inf_nwc": inf},
            "pairs": {"non_canonical": {"reference": ref, "predicted": pred,
                                        "hits": hits}},
        }

    def test_a_structure_absent_from_the_sequence_table_is_dropped(self):
        rows = join_metrics([self._entry("1ABC", 0.5, 0.1, 10, 10, 5),
                             self._entry("9ZZZ", 0.5, 0.1, 10, 10, 5)],
                            {"1ABC": 0.9})
        assert [r["source"] for r in rows] == ["1ABC"]

    def test_counts_are_pooled_before_rates(self):
        """A 20-nt hairpin must not weigh the same as a 200-nt ribozyme."""
        rows = join_metrics(
            [self._entry("1ABC", 0.9, 0.8, 1, 1, 1),
             self._entry("2ABC", 0.1, 0.0, 99, 99, 0)],
            {"1ABC": 0.9, "2ABC": 0.9},
        )
        summary = aggregate_bins(rows)
        assert len(summary) == 1
        row = summary[0]
        assert row["nwc_reference"] == 100 and row["nwc_hits"] == 1
        assert row["nwc_recall"] == pytest.approx(0.01)

    def test_bins_come_back_in_identity_order(self):
        rows = join_metrics(
            [self._entry("A", 0.5, 0.1, 1, 1, 1),
             self._entry("B", 0.5, 0.1, 1, 1, 1),
             self._entry("C", 0.5, 0.1, 1, 1, 1)],
            {"A": 0.95, "B": 0.0, "C": 0.75},
        )
        assert [r["bin"] for r in aggregate_bins(rows)] == [
            "<30%", "70-80%", ">=90%"]

    def test_every_bin_reports_its_structure_count(self):
        """A bin of three structures must not read as a trend."""
        rows = join_metrics([self._entry("A", 0.5, 0.1, 1, 1, 1)], {"A": 0.9})
        assert aggregate_bins(rows)[0]["structures"] == 1

    def test_a_nan_metric_is_excluded_not_counted_as_zero(self):
        rows = join_metrics(
            [self._entry("A", float("nan"), 0.4, 1, 1, 1),
             self._entry("B", 0.6, 0.4, 1, 1, 1)],
            {"A": 0.9, "B": 0.9},
        )
        assert aggregate_bins(rows)[0]["r2_median"] == pytest.approx(0.6)


class TestCdHitFloor:
    def test_cdhit_refuses_below_its_own_limit(self):
        """cd-hit-est halts with 'invalid clstr threshold, should >=0.8', so
        asking for 75% there silently cost a whole run."""
        from rnareact.eval.identity_curve import matches_at
        with pytest.raises(ValueError, match="will not run below"):
            matches_at({"a": "ACGU" * 10}, {"b": "ACGU" * 10}, 0.75)


class TestScoredStructuresMustBeUnseen:
    def test_overlap_with_the_training_part_is_refused(self, tmp_path):
        pd = pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
        import json
        from rnareact.eval import identity_curve

        splits = tmp_path / "splits.parquet"
        pd.DataFrame({"source": ["1ABC"], "family": ["F1"], "part": ["train"],
                      "fold": [0], "weight": [1.0]}).to_parquet(splits,
                                                                index=False)
        chains = tmp_path / "chains.parquet"
        pd.DataFrame({"source": ["1ABC"], "chain": ["A"], "length": [20],
                      "sequence": ["ACGUACGUACGUACGUACGU"],
                      "resseq": [",".join(str(i) for i in range(1, 21))],
                      }).to_parquet(chains, index=False)
        payload = tmp_path / "eval.json"
        payload.write_text(json.dumps({
            "checkpoint": "ck_1.pt",
            "per_structure": [{"source": "1ABC", "length": 20,
                               "distances": {}, "inf": {}, "pairs": {}}],
        }))

        with pytest.raises(SystemExit, match="are in the train part"):
            identity_curve.main([
                "--chains", str(chains), "--splits", str(splits),
                "--eval", str(payload), "--out", str(tmp_path / "curve"),
            ])
