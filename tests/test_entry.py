"""Entry-point tests: assembly order, refusals, and that the instance always
gets stopped. CPU only, stubs in place of the real networks."""

import json
import os

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from rnareact.train import entry
from rnareact.train.entry import build_model, parse_args

RANGES = {"P-P": (8.0, 24.0), "O3'-C2'": (2.0, 12.0),
          "C2'-O3'": (2.0, 12.0), "O3'-OP2": (2.0, 16.0)}


class StubEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.rna_fm = nn.Linear(1, 1)
        self.rna_fm_dim = 640
        self.rna_fm_reduction = nn.Linear(640 + 256, 256)


class StubRhoFold(nn.Module):
    def __init__(self):
        super().__init__()
        self.msa_embedder = StubEmbedder()
        self.body = nn.Linear(8, 8)


class StubRinalmo(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1280))

    def forward(self, tokens, need_attn_weights=False):
        return {"representation": torch.zeros(1, 5, 1280)}


def loader(ckpt):
    return StubRinalmo(), {"embed_dim": 1280, "use_flash_attn": False}


class TestArgs:
    def test_stop_when_done_is_the_default(self):
        """Four A100s left running overnight cost more than the run."""
        assert parse_args(["--arm", "a_baseline"]).no_stop_when_done is False

    def test_opt_out_is_explicit(self):
        assert parse_args(["--arm", "a_baseline", "--no-stop-when-done"]).no_stop_when_done

    def test_defaults(self):
        args = parse_args(["--arm", "d_learned"])
        assert args.precision == "bf16" and args.batch_size == 1 and args.fold == 0


class TestAssembly:
    def test_baseline_has_no_swap_and_no_conditioner(self):
        model, heads, meta = build_model(
            "a_baseline", rhofold_factory=StubRhoFold, bin_ranges=RANGES
        )
        assert "language_model_swap" not in meta
        assert not hasattr(model, "encoder")
        assert set(heads) == {"distance", "lw"}

    def test_rinalmo_arms_report_the_confound(self):
        """d_learned vs a_baseline measures the swap and the conditioning
        together; e_rinalmo_only is what separates them."""
        for arm in ("d_learned", "e_rinalmo_only"):
            _, _, meta = build_model(
                arm, rhofold_factory=StubRhoFold, rinalmo_loader=loader,
                bin_ranges=RANGES,
            )
            swap = meta["language_model_swap"]
            assert swap["confounded_with_pretrained"] is True
            assert any("rna_fm_reduction" in entry
                       for entry in swap["reinitialised"])

    def test_learned_arm_wraps_and_trains_the_encoder_alongside_the_model(self):
        """It must train the encoder *and* the structure network. Training only
        the encoder was the 32x handicap the dry run exposed."""
        model, _, meta = build_model(
            "d_learned", rhofold_factory=StubRhoFold, rinalmo_loader=loader,
            bin_ranges=RANGES,
        )
        assert hasattr(model, "encoder")
        assert meta["conditioning"].startswith("learned")
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        assert any(n.startswith("encoder.") for n in names)
        assert any(not n.startswith("encoder.") for n in names)

    def test_rinalmo_arm_without_a_loader_raises(self):
        with pytest.raises(ValueError, match="needs RiNALMo"):
            build_model("d_learned", rhofold_factory=StubRhoFold, bin_ranges=RANGES)

    def test_unknown_arm_fails_before_anything_expensive(self):
        with pytest.raises(ValueError, match="unknown arm"):
            build_model("typo", rhofold_factory=StubRhoFold)

    def test_weights_load_while_the_names_still_match(self, tmp_path):
        """Step 2 before steps 3 and 4. Loading after the wrap matches nothing."""
        reference = StubRhoFold()
        with torch.no_grad():
            reference.body.weight.fill_(0.5)
        ckpt = tmp_path / "rhofold.pt"
        torch.save({"model": reference.state_dict()}, ckpt)

        model, _, _ = build_model(
            "a_baseline", rhofold_factory=StubRhoFold, rhofold_ckpt=ckpt,
            bin_ranges=RANGES,
        )
        assert torch.allclose(model.body.weight, reference.body.weight)

    def test_a_partially_loading_checkpoint_is_refused(self, tmp_path):
        """strict=False plus a mismatched checkpoint trains a random network."""
        ckpt = tmp_path / "wrong.pt"
        torch.save({"model": {"body.weight": torch.zeros(8, 8)}}, ckpt)
        with pytest.raises(RuntimeError, match="refusing to train"):
            build_model("a_baseline", rhofold_factory=StubRhoFold,
                        rhofold_ckpt=ckpt, bin_ranges=RANGES)

    def test_wrapped_model_renames_the_embedder(self, tmp_path):
        """Why the order is enforced: after wrapping, the checkpoint's keys are
        gone, so a load at that point would silently match nothing."""
        model, _, _ = build_model(
            "d_learned", rhofold_factory=StubRhoFold, rinalmo_loader=loader,
            bin_ranges=RANGES,
        )
        keys = set(model.state_dict())
        assert not any(k.startswith("msa_embedder.") for k in keys)
        assert any(k.startswith("rhofold.msa_embedder.embedder.") for k in keys)


class TestMainAlwaysStops:
    def _patch_stop(self, monkeypatch):
        calls = []

        def fake_stop(enabled, **kwargs):
            calls.append({"enabled": enabled, **kwargs})
            return {"stopped": bool(enabled), "why": "test"}

        monkeypatch.setattr(entry, "stop_when_done", fake_stop)
        # The real factories import rhofold, which is only present on the GPU box.
        monkeypatch.setattr(entry, "real_factories",
                            lambda args: (StubRhoFold, loader))
        return calls

    # The stub factories cannot load the real checkpoints, and pretrained/ is
    # populated on the GPU box, so point these runs at paths that do not exist.
    NO_WEIGHTS = ["--rhofold-ckpt", "/nonexistent/rhofold.pt",
                  "--rinalmo-ckpt", "/nonexistent/rinalmo.pt"]

    def test_dry_run_stops_the_instance(self, monkeypatch, tmp_path):
        calls = self._patch_stop(monkeypatch)
        code = entry.main(["--arm", "a_baseline", "--dry-run",
                           "--out", str(tmp_path), *self.NO_WEIGHTS])
        assert code == 0
        assert len(calls) == 1 and calls[0]["enabled"] is True

    def test_a_crash_still_stops_the_instance(self, monkeypatch, tmp_path):
        """The expensive case: a run dies at 2am and leaves four A100s up."""
        calls = self._patch_stop(monkeypatch)
        monkeypatch.setattr(
            entry, "build_model",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA OOM")),
        )
        with pytest.raises(RuntimeError, match="CUDA OOM"):
            entry.main(["--arm", "a_baseline", "--dry-run",
                        "--out", str(tmp_path), *self.NO_WEIGHTS])
        assert len(calls) == 1 and calls[0]["enabled"] is True

    def test_a_bad_arm_still_stops_the_instance(self, monkeypatch, tmp_path):
        calls = self._patch_stop(monkeypatch)
        with pytest.raises(ValueError, match="unknown arm"):
            entry.main(["--arm", "nope", "--dry-run", "--out", str(tmp_path)])
        assert len(calls) == 1

    def test_opt_out_is_passed_through(self, monkeypatch, tmp_path):
        calls = self._patch_stop(monkeypatch)
        entry.main(["--arm", "a_baseline", "--dry-run", "--no-stop-when-done",
                    "--out", str(tmp_path), *self.NO_WEIGHTS])
        assert calls[0]["enabled"] is False

    def test_run_metadata_is_written(self, monkeypatch, tmp_path):
        self._patch_stop(monkeypatch)
        entry.main(["--arm", "a_baseline", "--dry-run",
                    "--out", str(tmp_path), *self.NO_WEIGHTS])
        run = tmp_path / "a_baseline_fold0_seed0" / "run.json"
        assert run.exists()
        assert json.loads(run.read_text())["arm"] == "a_baseline"


class TestArmsAreComparable:
    """Every arm must fine-tune the same RhoFold+ parameters.

    The first version froze everything outside "encoder.", so the baseline
    trained 27.9M parameters and the learned-conditioning arm 0.87M. A null
    result from that arm would have measured the 32x handicap, not reactivity.
    """

    def _counts(self, arm):
        _, _, meta = build_model(
            arm, rhofold_factory=StubRhoFold, rinalmo_loader=loader,
            bin_ranges=RANGES,
        )
        return meta["trainable_breakdown"]

    def test_every_arm_trains_the_structure_network(self):
        for arm in ("a_baseline", "d_learned", "e_rinalmo_only"):
            assert self._counts(arm)["rhofold"] > 0, f"{arm} froze RhoFold"

    def test_learned_arm_adds_the_encoder_rather_than_replacing_the_model(self):
        base = self._counts("a_baseline")
        learned = self._counts("d_learned")
        assert learned["reactivity_encoder"] > 0
        assert learned["rhofold"] >= base["rhofold"], \
            "the learned arm must not train fewer structure parameters"
        assert learned["heads"] == base["heads"]

    def test_baseline_has_no_encoder_parameters(self):
        assert self._counts("a_baseline")["reactivity_encoder"] == 0

    def test_the_language_model_is_frozen_on_rinalmo_arms(self):
        """651M parameters must not be fine-tuned on a few hundred structures."""
        assert self._counts("e_rinalmo_only")["frozen_language_model"] > 0

    def test_counts_are_within_an_order_of_magnitude(self):
        counts = {a: self._counts(a)["rhofold"] + self._counts(a)["heads"]
                  for a in ("a_baseline", "d_learned", "e_rinalmo_only")}
        smallest, largest = min(counts.values()), max(counts.values())
        assert largest / smallest < 2, f"arms are not comparable: {counts}"

    def test_frozen_language_model_is_counted_through_the_conditioner(self):
        """The conditioner nests the embedder, so a fixed lookup path reports
        zero frozen parameters while 651M are actually frozen."""
        learned = self._counts("d_learned")
        rinalmo_only = self._counts("e_rinalmo_only")
        assert learned["frozen_language_model"] == rinalmo_only["frozen_language_model"]
        assert learned["frozen_language_model"] > 0


def test_a_present_but_mismatched_checkpoint_is_refused(tmp_path, monkeypatch):
    """Regression: the three shutdown tests passed in CI and failed on the GPU
    box, because pretrained/ exists there and build_model correctly refused to
    load the real checkpoint into a stub. The guard was right; the tests were
    not isolated from the filesystem."""
    ckpt = tmp_path / "real.pt"
    torch.save({"model": {"msa_embedder.rna_fm_reduction.weight": torch.zeros(256, 896)}},
               ckpt)
    with pytest.raises(RuntimeError, match="refusing to train"):
        build_model("a_baseline", rhofold_factory=StubRhoFold,
                    rhofold_ckpt=ckpt, bin_ranges=RANGES)


class TestInterruptedRunsKeepTheInstance:
    # test_step's stub has a working embedder and E2Eformer, which the trunk
    # forward needs; this module's stub only models the language-model slot.
    """Regression: sending SIGTERM to restart a job stopped the whole instance.

    The guard broke the loop, main() returned 0, and the finally block read
    that as a finished run and shut the box down -- taking the SSH session and
    the replacement run with it.
    """

    def test_an_interrupted_run_does_not_stop_the_instance(self, monkeypatch, tmp_path):
        import signal

        calls = []
        monkeypatch.setattr(
            entry, "stop_when_done",
            lambda enabled, **kw: calls.append({"enabled": enabled, **kw}) or {},
        )
        pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
        from tests.test_end_to_end import write_tables
        from tests.test_step import StubRhoFold as TrunkStub

        monkeypatch.setattr(entry, "real_factories",
                            lambda args: (TrunkStub, loader))

        paths = write_tables(tmp_path, structures=6, length=16)

        real_step = entry.train_step

        def step_then_signal(*args, **kwargs):
            result = real_step(*args, **kwargs)
            os.kill(os.getpid(), signal.SIGTERM)
            return result

        monkeypatch.setattr(entry, "train_step", step_then_signal)
        code = entry.main([
            "--arm", "a_baseline", "--out", str(tmp_path / "runs"), "--epochs", "2",
            "--chains", str(paths["chain_sequences"]),
            "--pairs", str(paths["pairs_curated"]),
            "--max-len", "64", "--precision", "fp32",
            "--rhofold-ckpt", "/nonexistent/r.pt", "--rinalmo-ckpt", "/nonexistent/l.pt",
        ])
        assert code == 0
        assert len(calls) == 1
        assert calls[0]["enabled"] is False, "an interrupted run stopped the instance"
        assert "interrupted by SIGTERM" in calls[0]["reason"]

    def test_a_completed_run_still_stops_the_instance(self, monkeypatch, tmp_path):
        calls = []
        monkeypatch.setattr(
            entry, "stop_when_done",
            lambda enabled, **kw: calls.append({"enabled": enabled, **kw}) or {},
        )
        pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
        from tests.test_end_to_end import write_tables
        from tests.test_step import StubRhoFold as TrunkStub

        monkeypatch.setattr(entry, "real_factories",
                            lambda args: (TrunkStub, loader))

        paths = write_tables(tmp_path, structures=4, length=16)
        entry.main([
            "--arm", "a_baseline", "--out", str(tmp_path / "runs"), "--epochs", "1",
            "--chains", str(paths["chain_sequences"]),
            "--pairs", str(paths["pairs_curated"]),
            "--max-len", "64", "--precision", "fp32",
            "--rhofold-ckpt", "/nonexistent/r.pt", "--rinalmo-ckpt", "/nonexistent/l.pt",
        ])
        assert calls[0]["enabled"] is True
        assert "completed at step" in calls[0]["reason"]
