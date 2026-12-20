"""A complete training run on synthetic tables carrying the real schema.

Everything except RhoFold+ itself is the production path: the parquet loader,
the index integrity check, bin fitting, collation, the forward hook, the losses,
checkpointing and the shutdown. Column names here are copied from the code that
writes the real files (join_benchmark.sequences and
annotate_pairs.annotate_structure), so a schema drift fails here rather than
after two checkpoints have loaded on a GPU box.
"""

import pytest

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

import numpy as np

from rnareact.train import entry
from rnareact.train.data import (
    TABLE_ATOM_PAIRS,
    IntegrityError,
    collate,
    fit_bin_ranges_from_table,
    load_structures,
    pooled_sequences,
)
from tests.test_entry import loader  # noqa: F401
from tests.test_step import StubRhoFold, make_heads  # noqa: F401

CHAIN_COLUMNS = ["source", "chain", "length", "sequence", "resseq"]
PAIR_COLUMNS = [
    "source", "i_chain", "j_chain", "inter_chain", "i_index", "j_index",
    "i_resseq", "j_resseq", "i_base", "j_base", "i_original", "j_original",
    "lw", "P_P", "C1p_C1p", "N_N", "O3p_C2p", "O3p_OP2",
    "deenalattha_pair", "deenalattha_distance",
]


def write_tables(tmp_path, *, structures=4, length=20, shift_indices=False,
                 scramble_chain_order=False, lw_style="suffix"):
    """Synthetic tables with the production schema, including a two-chain entry.

    lw_style defaults to "suffix" because that is what the curated table really
    writes ("WWc"). The fixture used to write the code's own spelling ("cWW"),
    which is why the whole suite passed while every label in the real table
    failed to map and the LW head trained against an all-"none" target.
    """
    def spell(family):
        return family if lw_style == "prefix" else family[1:] + family[0]

    rng = np.random.default_rng(0)
    chain_rows, pair_rows, split_rows = [], [], []

    for s in range(structures):
        source = f"{1000 + s}X"
        # Every other structure is two chains, so pooled indexing is exercised.
        if s % 2:
            parts = [("A", "".join(rng.choice(list("ACGU"), length // 2))),
                     ("B", "".join(rng.choice(list("ACGU"), length - length // 2)))]
        else:
            parts = [("A", "".join(rng.choice(list("ACGU"), length)))]
        for chain, seq in parts:
            chain_rows.append({
                "source": source, "chain": chain, "length": len(seq),
                "sequence": seq,
                "resseq": ",".join(str(n + 1) for n in range(len(seq))),
            })
        pooled = "".join(seq for _, seq in parts)

        def locate_in_chains(pooled_index):
            """(chain, author resseq) for a pooled index, numbering each chain
            from 1 -- which is how join_benchmark.sequences writes resseq."""
            cursor = 0
            for chain, seq in parts:
                if pooled_index < cursor + len(seq):
                    return chain, pooled_index - cursor + 1
                cursor += len(seq)
            raise AssertionError("index past the end of the structure")

        for i, j in ((0, len(pooled) - 1), (2, len(pooled) - 3), (4, 11)):
            i_chain, i_resseq = locate_in_chains(i)
            j_chain, j_resseq = locate_in_chains(j)
            if shift_indices:
                i_resseq += 3   # the tables disagree about numbering
                j_resseq += 3
            pair_rows.append({
                "source": source, "i_chain": i_chain, "j_chain": j_chain,
                "inter_chain": i_chain != j_chain,
                "i_index": i, "j_index": j,
                "i_resseq": i_resseq, "j_resseq": j_resseq,
                "i_base": pooled[i], "j_base": pooled[j],
                "i_original": pooled[i], "j_original": pooled[j],
                "lw": spell("cWW") if (i + j) % 2 else spell("tWH"),
                "P_P": float(rng.uniform(10, 22)),
                "C1p_C1p": float(rng.uniform(8, 14)),
                "N_N": float(rng.uniform(2, 10)),
                "O3p_C2p": float(rng.uniform(3, 11)),
                "O3p_OP2": float("nan"),       # routinely missing
                "deenalattha_pair": "", "deenalattha_distance": float("nan"),
            })
        split_rows.append({"fold": 0, "held_out_family": "", "family": source,
                           "source": source, "part": "train",
                           "non_canonical": 3, "weight": 1.0})

    paths = {}
    for name, rows, columns in (
        ("chain_sequences", chain_rows, CHAIN_COLUMNS),
        ("pairs_curated", pair_rows, PAIR_COLUMNS),
        ("splits", split_rows, None),
    ):
        frame = pd.DataFrame(rows)
        if columns:
            assert list(frame.columns) == columns, f"{name} schema drifted"
        paths[name] = tmp_path / f"{name}.parquet"
        frame.to_parquet(paths[name], index=False)
    return paths


class TestLoader:
    def test_chains_are_pooled_in_row_order(self, tmp_path):
        paths = write_tables(tmp_path)
        frame = pd.read_parquet(paths["chain_sequences"])
        pooled = pooled_sequences(frame)
        for source, entry in pooled.items():
            rows = frame[frame["source"] == source]
            assert entry["sequence"] == "".join(rows["sequence"])

    def test_indices_are_verified_against_the_bases(self, tmp_path):
        paths = write_tables(tmp_path)
        _, report = load_structures(paths["chain_sequences"], paths["pairs_curated"],
                                    paths["splits"], max_len=64)
        assert report["index_check"]["agreement"] == 1.0

    def test_disagreeing_residue_numbers_are_refused(self, tmp_path):
        """A constant offset still trains and produces a wrong model."""
        paths = write_tables(tmp_path, shift_indices=True)
        with pytest.raises(IntegrityError, match="match the pair table's bases"):
            load_structures(paths["chain_sequences"], paths["pairs_curated"],
                            paths["splits"], max_len=64)

    def test_pooled_order_no_longer_matters(self, tmp_path):
        """Residues are located by (chain, resseq), so the loader does not need
        to reproduce merge_chains' concatenation order -- the assumption that
        agreed only 91.8% of the time on the real tables."""
        paths = write_tables(tmp_path, structures=2, length=20)
        frame = pd.read_parquet(paths["chain_sequences"])
        # Reverse the chain rows within each structure.
        pieces = [frame[frame["source"] == src].iloc[::-1]
                  for src in frame["source"].unique()]
        pd.concat(pieces, ignore_index=True).to_parquet(
            paths["chain_sequences"], index=False
        )
        examples, report = load_structures(
            paths["chain_sequences"], paths["pairs_curated"], paths["splits"],
            max_len=64,
        )
        assert report["index_check"]["agreement"] == 1.0
        assert report["pairs_placed"] > 0 and report["pairs_unplaced"] == 0

    def test_examples_carry_targets_and_masks(self, tmp_path):
        paths = write_tables(tmp_path)
        examples, report = load_structures(
            paths["chain_sequences"], paths["pairs_curated"], paths["splits"],
            max_len=64, lw_negative_ratio=0.0,   # annotated pairs only
        )
        assert report["examples"] == 4 and len(examples) == 4
        example = examples[0]
        assert example.distance_mask["P_P"].sum() == 6     # 3 pairs, symmetric
        assert example.distance_mask["O3p_OP2"].sum() == 0  # all NaN
        assert example.lw_mask.sum() == 6
        for atom_pair in TABLE_ATOM_PAIRS:
            assert np.array_equal(example.distances[atom_pair],
                                  example.distances[atom_pair].T)

    def test_long_structures_are_skipped_and_counted(self, tmp_path):
        paths = write_tables(tmp_path, length=40)
        examples, report = load_structures(
            paths["chain_sequences"], paths["pairs_curated"], paths["splits"],
            max_len=20,
        )
        assert examples == [] and report["skipped"]["too_long"] == 4

    def test_missing_columns_name_themselves(self, tmp_path):
        paths = write_tables(tmp_path)
        frame = pd.read_parquet(paths["pairs_curated"]).drop(columns=["i_resseq"])
        frame.to_parquet(paths["pairs_curated"], index=False)
        with pytest.raises(IntegrityError, match="i_resseq"):
            load_structures(paths["chain_sequences"], paths["pairs_curated"],
                            paths["splits"])

    def test_bin_ranges_cover_only_populated_columns(self, tmp_path):
        paths = write_tables(tmp_path)
        ranges = fit_bin_ranges_from_table(pd.read_parquet(paths["pairs_curated"]))
        assert "P_P" in ranges and "O3p_OP2" not in ranges   # all NaN
        lo, hi = ranges["P_P"]
        assert 9 < lo < 13 and 19 < hi < 23, (lo, hi)


class TestCollate:
    def test_shapes_match_what_rhofold_expects(self, tmp_path):
        paths = write_tables(tmp_path)
        examples, _ = load_structures(paths["chain_sequences"],
                                      paths["pairs_curated"], paths["splits"],
                                      max_len=64)
        batch = collate(examples[:1])
        length = examples[0].length
        assert batch["tokens"].shape == (1, 1, length)   # [batch, msa_depth, L]
        assert batch["fm_tokens"].shape == (1, length)
        assert batch["lw_labels"].shape == (1, length, length)
        assert len(batch["sequence"]) == length

    def test_a_larger_batch_is_refused(self, tmp_path):
        paths = write_tables(tmp_path)
        examples, _ = load_structures(paths["chain_sequences"],
                                      paths["pairs_curated"], paths["splits"],
                                      max_len=64)
        with pytest.raises(ValueError, match="batch size must be 1"):
            collate(examples[:2])


class TestFullRun:
    def test_a_complete_run_trains_checkpoints_and_stops(self, tmp_path, monkeypatch):
        """The whole production path except RhoFold+ itself."""
        paths = write_tables(tmp_path, structures=4, length=16)
        stops = []
        monkeypatch.setattr(entry, "real_factories",
                            lambda args: (StubRhoFold, loader))
        monkeypatch.setattr(
            entry, "stop_when_done",
            lambda enabled, **kw: stops.append(kw.get("reason", "")) or {"stopped": True},
        )

        out = tmp_path / "runs"
        code = entry.main([
            "--arm", "a_baseline", "--epochs", "2", "--out", str(out),
            "--chains", str(paths["chain_sequences"]),
            "--pairs", str(paths["pairs_curated"]),
            "--splits", str(paths["splits"]),
            "--max-len", "64", "--precision", "fp32", "--checkpoint-every", "3",
            "--rhofold-ckpt", "/nonexistent/r.pt", "--rinalmo-ckpt", "/nonexistent/l.pt",
        ])
        assert code == 0

        run_dir = out / "a_baseline_fold0_seed0"
        checkpoints = sorted(run_dir.glob("ck_*.pt"))
        assert checkpoints, "no checkpoint was written"
        payload = torch.load(checkpoints[-1], map_location="cpu", weights_only=False)
        assert payload["state"]["step"] == 8, payload["state"]   # 4 structures x 2 epochs
        assert payload["state"]["epoch"] == 1
        assert stops and "completed at step 8" in stops[0]

    def test_a_resumed_run_continues_from_the_checkpoint(self, tmp_path, monkeypatch):
        paths = write_tables(tmp_path, structures=4, length=16)
        monkeypatch.setattr(entry, "real_factories",
                            lambda args: (StubRhoFold, loader))
        monkeypatch.setattr(entry, "stop_when_done", lambda enabled, **kw: {})

        out = tmp_path / "runs"
        common = [
            "--arm", "a_baseline", "--out", str(out),
            "--chains", str(paths["chain_sequences"]),
            "--pairs", str(paths["pairs_curated"]),
            "--splits", str(paths["splits"]),
            "--max-len", "64", "--precision", "fp32", "--checkpoint-every", "2",
            "--rhofold-ckpt", "/nonexistent/r.pt", "--rinalmo-ckpt", "/nonexistent/l.pt",
        ]
        entry.main([*common, "--epochs", "1"])
        entry.main([*common, "--epochs", "2", "--resume"])

        run_dir = out / "a_baseline_fold0_seed0"
        newest = max(run_dir.glob("ck_*.pt"), key=lambda p: p.stat().st_mtime)
        payload = torch.load(newest, map_location="cpu", weights_only=False)
        assert payload["state"]["step"] == 8, "the resumed run restarted from zero"

    def test_an_empty_split_fails_loudly(self, tmp_path, monkeypatch):
        paths = write_tables(tmp_path, length=40)
        monkeypatch.setattr(entry, "real_factories",
                            lambda args: (StubRhoFold, loader))
        monkeypatch.setattr(entry, "stop_when_done", lambda enabled, **kw: {})
        with pytest.raises(RuntimeError, match="no training structures"):
            entry.main([
                "--arm", "a_baseline", "--out", str(tmp_path / "runs"),
                "--chains", str(paths["chain_sequences"]),
                "--pairs", str(paths["pairs_curated"]),
                "--splits", str(paths["splits"]), "--max-len", "10",
                "--rhofold-ckpt", "/nonexistent/r.pt",
                "--rinalmo-ckpt", "/nonexistent/l.pt",
            ])

    def test_resuming_a_finished_run_does_nothing(self, tmp_path, monkeypatch):
        """Guards the off-by-one: state.epoch records the epoch that was
        running, so resuming from it re-ran a completed epoch."""
        paths = write_tables(tmp_path, structures=4, length=16)
        monkeypatch.setattr(entry, "real_factories",
                            lambda args: (StubRhoFold, loader))
        monkeypatch.setattr(entry, "stop_when_done", lambda enabled, **kw: {})

        out = tmp_path / "runs"
        common = [
            "--arm", "a_baseline", "--out", str(out), "--epochs", "1",
            "--chains", str(paths["chain_sequences"]),
            "--pairs", str(paths["pairs_curated"]),
            "--splits", str(paths["splits"]),
            "--max-len", "64", "--precision", "fp32", "--checkpoint-every", "100",
            "--rhofold-ckpt", "/nonexistent/r.pt", "--rinalmo-ckpt", "/nonexistent/l.pt",
        ]
        entry.main(common)
        entry.main([*common, "--resume"])

        run_dir = out / "a_baseline_fold0_seed0"
        newest = max(run_dir.glob("ck_*.pt"), key=lambda p: p.stat().st_mtime)
        payload = torch.load(newest, map_location="cpu", weights_only=False)
        assert payload["state"]["step"] == 4, "a finished run trained again"


class TestLeontisWesthofNegatives:
    """The LW head needs negatives.

    With the mask covering only annotated pairs, the first epoch drove that
    loss below 0.01 within 200 steps and then to zero: the head classifies
    pairs it is told are pairs, and RhoFold+'s pretrained pair track already
    encodes base pairing. Non-canonical recovery is a detection problem, so the
    head has to see position pairs that are not pairs.
    """

    def _load(self, tmp_path, **kwargs):
        paths = write_tables(tmp_path, structures=2, length=24)
        return load_structures(paths["chain_sequences"], paths["pairs_curated"],
                               paths["splits"], max_len=64, **kwargs)

    def test_negatives_are_added_at_the_requested_ratio(self, tmp_path):
        examples, report = self._load(tmp_path, lw_negative_ratio=10.0)
        example = examples[0]
        positives = int((example.lw_labels > 0).sum()) // 2
        masked = int(example.lw_mask.sum()) // 2
        assert positives == 3
        assert masked == pytest.approx(positives * 11, abs=1)
        assert report["lw_negatives"] == report["lw_positives"] * 10

    def test_negatives_are_labelled_no_pair(self, tmp_path):
        examples, _ = self._load(tmp_path, lw_negative_ratio=10.0)
        example = examples[0]
        negatives = example.lw_mask & (example.lw_labels == 0)
        assert negatives.sum() > 0
        # Every annotated pair in this fixture carries a real family.
        assert int((example.lw_labels > 0).sum()) == 6

    def test_negatives_never_land_on_an_annotated_pair(self, tmp_path):
        bare, _ = self._load(tmp_path, lw_negative_ratio=0.0)
        withneg, _ = self._load(tmp_path, lw_negative_ratio=10.0)
        annotated = bare[0].lw_mask
        added = withneg[0].lw_mask & ~annotated
        assert not (added & annotated).any()
        assert (withneg[0].lw_labels[annotated] == bare[0].lw_labels[annotated]).all()

    def test_minimum_separation_is_respected(self, tmp_path):
        examples, _ = self._load(tmp_path, lw_negative_ratio=20.0,
                                 lw_min_separation=6)
        bare, _ = self._load(tmp_path, lw_negative_ratio=0.0)
        added = examples[0].lw_mask & ~bare[0].lw_mask
        rows, cols = np.where(added)
        assert rows.size > 0
        assert np.all(np.abs(rows - cols) >= 6)

    def test_the_mask_stays_symmetric(self, tmp_path):
        examples, _ = self._load(tmp_path, lw_negative_ratio=10.0)
        assert np.array_equal(examples[0].lw_mask, examples[0].lw_mask.T)

    def test_sampling_is_reproducible_across_processes(self, tmp_path):
        """Python randomises string hashing per process, so hash() would draw
        different negatives on every run and on every DDP rank."""
        first, _ = self._load(tmp_path, lw_negative_ratio=10.0, seed=7)
        second, _ = self._load(tmp_path, lw_negative_ratio=10.0, seed=7)
        assert np.array_equal(first[0].lw_mask, second[0].lw_mask)

        other, _ = self._load(tmp_path, lw_negative_ratio=10.0, seed=8)
        assert not np.array_equal(first[0].lw_mask, other[0].lw_mask)

    def test_ratio_zero_restores_classify_only(self, tmp_path):
        examples, report = self._load(tmp_path, lw_negative_ratio=0.0)
        assert report["lw_negatives"] == 0
        assert int(examples[0].lw_mask.sum()) == int((examples[0].lw_labels > 0).sum())

    def test_the_loss_is_no_longer_trivially_zero(self, tmp_path):
        """A head that only sees pairs reaches zero loss; with negatives it has
        to discriminate, so an untrained head cannot be near zero."""
        import torch.nn as nn

        from rnareact.model.heads import AuxDistHead, LWTypeHead
        from rnareact.train.step import compute_losses

        examples, _ = self._load(tmp_path, lw_negative_ratio=10.0)
        batch = collate(examples[:1])
        # Heads keyed on the table's own atom-pair names, not the older set.
        heads = nn.ModuleDict({
            "distance": AuxDistHead(
                c_in=128, atom_pairs=TABLE_ATOM_PAIRS,
                bin_ranges={p: (2.0, 40.0) for p in TABLE_ATOM_PAIRS},
                dropout=0.0,
            ),
            "lw": LWTypeHead(c_in=128, dropout=0.0),
        }).eval()
        length = examples[0].length
        with torch.no_grad():
            _, logged = compute_losses(
                torch.randn(1, length, length, 128), heads, batch
            )
        assert logged["lw"] > 0.1, logged


class TestTrainThenEvaluate:
    """Train, then score the checkpoint the training wrote.

    This is the path that caught the missing head weights: the checkpoint
    loaded cleanly and the evaluation would have reported randomly initialised
    heads as a result.
    """

    def test_a_checkpoint_can_be_scored(self, tmp_path, monkeypatch):
        from rnareact.eval import run_eval
        from rnareact.train.loop import load_checkpoint

        paths = write_tables(tmp_path, structures=6, length=20)
        monkeypatch.setattr(entry, "real_factories",
                            lambda args: (StubRhoFold, loader))
        monkeypatch.setattr(entry, "stop_when_done", lambda enabled, **kw: {})

        out = tmp_path / "runs"
        entry.main([
            "--arm", "a_baseline", "--out", str(out), "--epochs", "1",
            "--chains", str(paths["chain_sequences"]),
            "--pairs", str(paths["pairs_curated"]),
            "--max-len", "64", "--precision", "fp32", "--checkpoint-every", "100",
            "--holdout", "0.4",
            "--rhofold-ckpt", "/nonexistent/r.pt", "--rinalmo-ckpt", "/nonexistent/l.pt",
        ])

        checkpoint = max((out / "a_baseline_fold0_seed0").glob("ck_*.pt"),
                        key=lambda p: p.stat().st_mtime)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert payload["heads"] is not None, "head weights were not saved"

        # Rebuild the heads the way entry.py does, then load the saved weights.
        import torch.nn as nn

        from rnareact.model.heads import AuxDistHead, LWTypeHead
        from rnareact.train.data import fit_bin_ranges_from_table

        bin_ranges = fit_bin_ranges_from_table(pd.read_parquet(paths["pairs_curated"]))
        heads = nn.ModuleDict({
            "distance": AuxDistHead(c_in=128, atom_pairs=tuple(bin_ranges),
                                    bin_ranges=bin_ranges),
            "lw": LWTypeHead(c_in=128),
        })
        with torch.no_grad():
            for p in heads.parameters():
                p.zero_()
        state, config = load_checkpoint(checkpoint, heads=heads)
        assert config["arm"] == "a_baseline" and state.step > 0
        assert any(p.abs().sum() > 0 for p in heads.parameters()), \
            "head weights did not load"

    def test_scoring_runs_over_the_holdout_not_the_training_set(self, tmp_path):
        """holdout_invert selects the complement, so evaluation never scores a
        structure the model was trained on."""
        paths = write_tables(tmp_path, structures=10, length=20)
        train, _ = load_structures(paths["chain_sequences"], paths["pairs_curated"],
                                   None, max_len=64, holdout=0.4)
        held, _ = load_structures(paths["chain_sequences"], paths["pairs_curated"],
                                  None, max_len=64, holdout=0.4,
                                  holdout_invert=True)
        train_sources = {e.source for e in train}
        held_sources = {e.source for e in held}
        assert held_sources and not (train_sources & held_sources)
        assert train_sources | held_sources == {f"{1000 + s}X" for s in range(10)}


class TestLeontisWesthofLabelsSurviveTheTable:
    """The bug that made the LW head's loss 0.0000 for three training runs.

    The curated table writes "WWc"; LW_CLASSES writes "cWW". lw_index.get()
    returned None for every row and the label was left at 0, so every masked
    position -- positive and negative alike -- carried target class "none".
    """

    def test_the_tables_own_spelling_produces_labels(self, tmp_path):
        pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
        paths = write_tables(tmp_path, structures=4, length=20,
                             lw_style="suffix")
        examples, report = load_structures(
            paths["chain_sequences"], paths["pairs_curated"], None,
            max_len=64, atom_pairs=("P_P",), lw_negative_ratio=0.0,
        )
        assert examples
        labelled = sum(int((e.lw_labels != 0).sum() // 2) for e in examples)
        assert labelled == report["lw_positives"] > 0, (
            "every annotated pair should carry a Leontis-Westhof class"
        )
        assert report["lw_unmapped"] == 0

    def test_both_spellings_give_the_same_labels(self, tmp_path):
        pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
        out = {}
        for style in ("prefix", "suffix"):
            folder = tmp_path / style
            folder.mkdir()
            paths = write_tables(folder, structures=4, length=20,
                                 lw_style=style)
            examples, _ = load_structures(
                paths["chain_sequences"], paths["pairs_curated"], None,
                max_len=64, atom_pairs=("P_P",), lw_negative_ratio=0.0,
            )
            out[style] = [e.lw_labels.tolist() for e in examples]
        assert out["prefix"] == out["suffix"]

    def test_an_unmappable_vocabulary_is_refused(self, tmp_path):
        pytest.importorskip("pandas")
        pd = pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
        paths = write_tables(tmp_path, structures=4, length=20)
        frame = pd.read_parquet(paths["pairs_curated"])
        frame["lw"] = "WATSON-CRICK"          # a vocabulary nothing maps
        frame.to_parquet(paths["pairs_curated"], index=False)
        with pytest.raises(IntegrityError, match="do not map onto LW_CLASSES"):
            load_structures(
                paths["chain_sequences"], paths["pairs_curated"], None,
                max_len=64, atom_pairs=("P_P",), lw_negative_ratio=0.0,
            )

    def test_barnaba_canonical_labels_become_cis_ww(self, tmp_path):
        """WCc and GUc assert canonicality on top of the cis-WW family.

        They were 15,015 of 23,294 typed labels in the real table -- 64.5% --
        so dropping them leaves the head with almost no canonical signal.
        """
        pytest.importorskip("pandas")
        pd = pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
        from rnareact.model.heads import LW_CLASSES
        cww = LW_CLASSES.index("cWW")
        for label in ("WCc", "GUc"):
            folder = tmp_path / label
            folder.mkdir()
            paths = write_tables(folder, structures=4, length=20)
            frame = pd.read_parquet(paths["pairs_curated"])
            frame["lw"] = label
            frame.to_parquet(paths["pairs_curated"], index=False)
            examples, report = load_structures(
                paths["chain_sequences"], paths["pairs_curated"], None,
                max_len=64, atom_pairs=("P_P",), lw_negative_ratio=0.0,
            )
            assert report["lw_unmapped"] == 0, label
            assert report["lw_labelled"] == report["lw_positives"] > 0, label
            assert set(np.unique(examples[0].lw_labels)) <= {0, cww}, label

    def test_untyped_pairs_are_not_counted_as_a_mismatch(self, tmp_path):
        pytest.importorskip("pandas")
        pd = pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
        paths = write_tables(tmp_path, structures=4, length=20)
        frame = pd.read_parquet(paths["pairs_curated"])
        frame["lw"] = "XXX"            # 22.8% of the real table is untyped
        frame.to_parquet(paths["pairs_curated"], index=False)
        examples, report = load_structures(
            paths["chain_sequences"], paths["pairs_curated"], None,
            max_len=64, atom_pairs=("P_P",), lw_negative_ratio=0.0,
        )
        assert report["lw_typed"] == 0 and report["lw_unmapped"] == 0
        assert report["lw_positives"] > 0      # still annotated pairs
        assert all(int((e.lw_labels != 0).sum()) == 0 for e in examples)


class TestEvalScoresTheStructuralSplit:
    """run_eval passed None for splits, so --holdout cut a hash slice of every
    structure -- including the ones the structural split had trained on."""

    def test_the_split_part_reaches_the_loader(self, tmp_path, monkeypatch):
        pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
        from rnareact.eval import run_eval

        paths = write_tables(tmp_path, structures=6, length=20)
        ckpt = tmp_path / "ck.pt"
        torch.save({"config": {"arm": "a_baseline"}, "state": {"step": 1}}, ckpt)
        seen = {}

        def fake_load(chains, pairs, splits, **kw):
            seen["splits"] = splits
            seen["part"] = kw.get("part")
            raise SystemExit("stop before the model is built")

        monkeypatch.setattr(run_eval, "load_structures", fake_load)
        with pytest.raises(SystemExit):
            run_eval.main([
                "--checkpoint", str(ckpt),
                "--chains", str(paths["chain_sequences"]),
                "--pairs", str(paths["pairs_curated"]),
                "--splits", str(paths["splits"]), "--part", "test",
            ])
        assert str(seen["splits"]) == str(paths["splits"])
        assert seen["part"] == "test"
