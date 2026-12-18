"""Dataset tests. The property that matters is that a pair's target lands at
the right (i, j) after author numbering is mapped to sequence index: a constant
shift still trains and produces a plausible-looking wrong model."""

import numpy as np
import pytest

from rnareact.model.heads import ATOM_PAIRS, LW_CLASSES
from rnareact.train.dataset import (
    SchemaError,
    StructureExample,
    build_example,
    column_for,
    fit_bin_ranges,
    parse_resseq,
    tokenize,
)

SEQ = "GGCGAUUAGCUCAGUU"  # 16 nt


class TestTokenize:
    def test_standard_bases(self):
        assert tokenize("ACGU").tolist() == [0, 1, 2, 3]

    def test_thymine_reads_as_uracil(self):
        assert tokenize("ACGT").tolist() == tokenize("ACGU").tolist()

    def test_lowercase_and_unknown_map_sensibly(self):
        assert tokenize("acgu").tolist() == [0, 1, 2, 3]
        assert tokenize("X").tolist() == [4]


class TestParseResseq:
    def test_absent_resseq_assumes_one_based(self):
        mapping = parse_resseq("", 4)
        assert mapping == {1: 0, 2: 1, 3: 2, 4: 3}

    def test_explicit_numbering_wins(self):
        """Crystal constructs often do not start at 1."""
        mapping = parse_resseq("17,18,19,20", 4)
        assert mapping == {17: 0, 18: 1, 19: 2, 20: 3}

    def test_gaps_are_respected(self):
        mapping = parse_resseq("1,2,5,6", 4)
        assert mapping == {1: 0, 2: 1, 5: 2, 6: 3}
        assert 3 not in mapping

    def test_insertion_codes_collide_and_the_first_wins(self):
        """20 and 20A both reduce to 20. Letting the later one win would map a
        pair keyed on residue 20 to the wrong index."""
        assert parse_resseq("20,20A,21", 3) == {20: 0, 21: 2}

    def test_length_mismatch_falls_back(self):
        """Disagreeing tables must not silently produce a shifted mapping."""
        assert parse_resseq("1,2,3", 5) == {n + 1: n for n in range(5)}

    def test_nan_is_treated_as_absent(self):
        assert parse_resseq(float("nan"), 3) == {1: 0, 2: 1, 3: 2}


class TestBuildExample:
    def _rows(self):
        return [
            {"i_resseq": 1, "j_resseq": 16, "lw": "cWW", "P-P": 18.2, "O3'-C2'": 5.1},
            {"i_resseq": 2, "j_resseq": 15, "lw": "cWW", "P-P": 17.9},
            {"i_resseq": 3, "j_resseq": 10, "lw": "tWH", "P-P": 11.4, "O3'-C2'": 4.0},
        ]

    def _build(self, index_of=None, rows=None):
        return build_example(
            "1ABC", "A", SEQ,
            index_of if index_of is not None else parse_resseq("", len(SEQ)),
            rows if rows is not None else self._rows(),
            atom_pairs=ATOM_PAIRS, lw_classes=LW_CLASSES,
        )

    def test_targets_land_at_the_mapped_indices(self):
        example, counters = self._build()
        assert counters["kept"] == 3
        # author 1 and 16 -> indices 0 and 15
        assert example.distances["P-P"][0, 15] == pytest.approx(18.2)
        assert example.distance_mask["P-P"][0, 15]
        assert example.distances["P-P"][2, 9] == pytest.approx(11.4)

    def test_offset_numbering_shifts_the_targets_correspondingly(self):
        """The whole point of resseq: author 101 is index 0, not index 100."""
        index_of = parse_resseq(",".join(str(100 + n) for n in range(len(SEQ))), len(SEQ))
        rows = [{"i_resseq": 100, "j_resseq": 115, "lw": "cWW", "P-P": 18.2}]
        example, counters = self._build(index_of=index_of, rows=rows)
        assert counters["kept"] == 1
        assert example.distance_mask["P-P"][0, 15]
        assert not example.distance_mask["P-P"][100 % len(SEQ), 115 % len(SEQ)]

    def test_targets_are_symmetric(self):
        example, _ = self._build()
        for atom_pair in ATOM_PAIRS:
            assert np.array_equal(
                example.distances[atom_pair], example.distances[atom_pair].T
            )
            assert np.array_equal(
                example.distance_mask[atom_pair], example.distance_mask[atom_pair].T
            )
        assert np.array_equal(example.lw_labels, example.lw_labels.T)

    def test_unmeasured_atom_pairs_stay_masked_out(self):
        example, _ = self._build()
        # Only two rows carry O3'-C2'; nothing carries O3'-OP2.
        assert example.pairs_measured("O3'-C2'") == 2
        assert example.pairs_measured("O3'-OP2") == 0
        assert not example.distance_mask["O3'-OP2"].any()

    def test_lw_labels_use_the_class_order(self):
        example, _ = self._build()
        assert example.lw_labels[0, 15] == LW_CLASSES.index("cWW")
        assert example.lw_labels[2, 9] == LW_CLASSES.index("tWH")

    def test_untyped_pairs_are_masked_but_unlabelled(self):
        """XXX means the annotator found a pair but could not type it: it is a
        pair for the mask, and class 0 would wrongly assert 'no pair'."""
        rows = [{"i_resseq": 1, "j_resseq": 16, "lw": "XXX", "P-P": 18.0}]
        example, _ = self._build(rows=rows)
        assert example.lw_mask[0, 15]
        assert example.lw_labels[0, 15] == 0

    def test_residues_absent_from_the_chain_are_counted_not_crashed(self):
        rows = [{"i_resseq": 999, "j_resseq": 1, "lw": "cWW", "P-P": 10.0}]
        example, counters = self._build(rows=rows)
        assert counters["unknown_residue"] == 1 and counters["kept"] == 0
        assert not example.distance_mask["P-P"].any()

    def test_nonpositive_and_nan_distances_are_dropped(self):
        rows = [
            {"i_resseq": 1, "j_resseq": 16, "lw": "cWW", "P-P": 0.0},
            {"i_resseq": 2, "j_resseq": 15, "lw": "cWW", "P-P": float("nan")},
            {"i_resseq": 3, "j_resseq": 10, "lw": "cWW", "P-P": -1.0},
        ]
        example, counters = self._build(rows=rows)
        assert counters["kept"] == 3           # the pairs exist
        assert not example.distance_mask["P-P"].any()   # the distances do not

    def test_self_pairs_are_rejected(self):
        rows = [{"i_resseq": 5, "j_resseq": 5, "lw": "cWW", "P-P": 1.0}]
        _, counters = self._build(rows=rows)
        assert counters["kept"] == 0

    def test_unknown_lw_family_is_counted(self):
        rows = [{"i_resseq": 1, "j_resseq": 16, "lw": "zQQ", "P-P": 18.0}]
        _, counters = self._build(rows=rows)
        assert counters["unknown_lw"] == 1

    def test_example_reports_its_length(self):
        example, _ = self._build()
        assert example.length == len(SEQ)
        assert example.tokens.shape == (len(SEQ),)


class TestBinRanges:
    def test_ranges_come_from_percentiles_of_the_data(self):
        pd = pytest.importorskip("pandas")
        frame = pd.DataFrame({
            "P_P": list(np.linspace(8.0, 24.0, 200)) + [500.0],   # one outlier
            "O3p_C2p": list(np.linspace(2.0, 12.0, 201)),
        })
        ranges = fit_bin_ranges(frame, ("P-P", "O3'-C2'"))
        lo, hi = ranges["P-P"]
        assert 7.5 < lo < 9.0 and 23.0 < hi < 30.0, (lo, hi)
        assert "O3'-OP2" not in ranges  # no column, so no invented range

    def test_column_naming_matches_the_tables(self):
        assert column_for("P-P") == "P_P"
        assert column_for("O3'-C2'") == "O3p_C2p"
        assert column_for("C2'-O3'") == "C2p_O3p"


def test_schema_error_names_the_missing_columns():
    pd = pytest.importorskip("pandas")
    from rnareact.train.dataset import _require

    frame = pd.DataFrame({"source": ["1ABC"]})
    with pytest.raises(SchemaError, match="chain"):
        _require(frame, ("source", "chain", "sequence"), "chains table")
