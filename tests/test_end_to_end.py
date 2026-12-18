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
                 scramble_chain_order=False):
    """Synthetic tables with the production schema, including a two-chain entry."""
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
                "lw": "cWW" if (i + j) % 2 else "tWH",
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
            max_len=64,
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
