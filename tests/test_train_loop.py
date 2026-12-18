"""Training-loop tests. CPU only, no weights needed.

The expensive failure mode is a run that dies on a spot preemption and cannot
resume, or resumes from a checkpoint that was half-written. Both are tested
here rather than discovered after an A100-hour.
"""

import json
import os
import signal
import threading
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from rnareact.train.loop import (
    ARMS,
    PreemptionGuard,
    TrainState,
    arm_config,
    latest_checkpoint,
    load_checkpoint,
    masked_distance_loss,
    save_checkpoint,
    write_run_metadata,
)


class TestArms:
    def test_every_arm_declares_the_same_switches(self):
        keys = {frozenset(cfg) for cfg in ARMS.values()}
        assert len(keys) == 1, "arms must be comparable on the same switches"

    def test_a_rinalmo_only_arm_exists(self):
        """Swapping RiNALMo reinitialises rna_fm_reduction, so without this arm
        the language-model swap is confounded with the reactivity effect."""
        assert ARMS["e_rinalmo_only"]["rinalmo"] is True
        assert ARMS["e_rinalmo_only"]["reactivity"] is False
        assert ARMS["d_learned"]["rinalmo"] is True

    def test_baseline_uses_neither(self):
        assert ARMS["a_baseline"] == {
            "reactivity": False, "rinalmo": False, "aux_heads": True
        }

    def test_unknown_arm_raises(self):
        with pytest.raises(ValueError, match="unknown arm"):
            arm_config("f_wishful")

    def test_arm_config_is_a_copy(self):
        cfg = arm_config("a_baseline")
        cfg["reactivity"] = "tampered"
        assert ARMS["a_baseline"]["reactivity"] is False


class TestCheckpointing:
    def _model_and_opt(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(6, 6), nn.ReLU(), nn.Linear(6, 2))
        return model, torch.optim.Adam(model.parameters(), lr=1e-3)

    def test_round_trip_restores_weights_and_optimizer(self, tmp_path):
        model, opt = self._model_and_opt()
        model(torch.randn(3, 6)).sum().backward()
        opt.step()  # give the optimizer real state to restore

        state = TrainState(step=77, epoch=2, samples_seen=1540, best_metric=0.31)
        path = save_checkpoint(
            tmp_path / "ck.pt", model=model, optimizer=opt, state=state,
            config={"arm": "d_learned", "seed": 1},
        )

        fresh, fresh_opt = self._model_and_opt()
        with torch.no_grad():
            for p in fresh.parameters():
                p.zero_()
        restored, config = load_checkpoint(path, model=fresh, optimizer=fresh_opt)

        assert restored.step == 77 and restored.epoch == 2
        assert config["arm"] == "d_learned"
        for a, b in zip(model.parameters(), fresh.parameters()):
            assert torch.equal(a, b)
        assert fresh_opt.state_dict()["state"], "optimizer moments were not restored"

    def test_write_is_atomic(self, tmp_path):
        """A checkpoint truncated by a preemption is worse than none."""
        model, opt = self._model_and_opt()
        save_checkpoint(tmp_path / "ck.pt", model=model, optimizer=opt,
                        state=TrainState(), config={})
        assert not list(tmp_path.glob("*.tmp"))
        assert (tmp_path / "ck.pt").exists()

    def test_latest_ignores_partial_writes(self, tmp_path):
        model, opt = self._model_and_opt()
        save_checkpoint(tmp_path / "ck_1.pt", model=model, optimizer=opt,
                        state=TrainState(step=1), config={})
        (tmp_path / "ck_2.pt.tmp").write_bytes(b"truncated")
        found = latest_checkpoint(tmp_path)
        assert found is not None and found.name == "ck_1.pt"

    def test_latest_on_empty_directory(self, tmp_path):
        assert latest_checkpoint(tmp_path) is None
        assert latest_checkpoint(tmp_path / "nope") is None

    def test_state_ignores_unknown_fields(self):
        """An older checkpoint must still load after a field is added."""
        state = TrainState.from_dict({"step": 5, "from_a_future_version": 1})
        assert state.step == 5

    def test_unwraps_ddp_module(self, tmp_path):
        model, opt = self._model_and_opt()

        class FakeDDP(nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

        save_checkpoint(tmp_path / "ck.pt", model=FakeDDP(model), optimizer=opt,
                        state=TrainState(), config={})
        payload = torch.load(tmp_path / "ck.pt", weights_only=False)
        assert not any(k.startswith("module.") for k in payload["model"]), \
            "DDP prefix would make the checkpoint unloadable for single-GPU eval"


class TestPreemption:
    def test_sigterm_sets_the_flag_without_killing_the_process(self):
        with PreemptionGuard() as guard:
            assert not guard.triggered
            os.kill(os.getpid(), signal.SIGTERM)
            assert guard.triggered
            assert guard.signal_name == "SIGTERM"

    def test_handlers_are_restored_on_exit(self):
        before = signal.getsignal(signal.SIGTERM)
        with PreemptionGuard():
            pass
        assert signal.getsignal(signal.SIGTERM) is before

    def test_off_main_thread_does_not_raise(self):
        """Signal handlers can only be installed on the main thread."""
        errors = []

        def run():
            try:
                with PreemptionGuard() as guard:
                    assert not guard.triggered
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        assert not errors

    def test_a_preempted_run_resumes_and_continues(self, tmp_path):
        """Train, take a SIGTERM mid-run, save, resume, finish.

        The resumed half must continue the same trajectory rather than
        restarting -- that is the whole point of the checkpoint.
        """
        torch.manual_seed(0)
        data = torch.randn(32, 6)
        target = torch.randn(32, 2)

        def build():
            torch.manual_seed(0)
            model = nn.Sequential(nn.Linear(6, 6), nn.ReLU(), nn.Linear(6, 2))
            return model, torch.optim.Adam(model.parameters(), lr=5e-2)

        # Uninterrupted reference run of 10 steps.
        model, opt = build()
        reference = []
        for _ in range(10):
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(data), target)
            loss.backward()
            opt.step()
            reference.append(float(loss))

        # Interrupted run: 5 steps, SIGTERM, checkpoint, rebuild, resume.
        model, opt = build()
        state = TrainState()
        interrupted = []
        with PreemptionGuard() as guard:
            for step in range(10):
                if guard.triggered:
                    save_checkpoint(tmp_path / f"ck_{state.step}.pt", model=model,
                                    optimizer=opt, state=state, config={})
                    break
                opt.zero_grad()
                loss = nn.functional.mse_loss(model(data), target)
                loss.backward()
                opt.step()
                interrupted.append(float(loss))
                state.step += 1
                if step == 4:
                    os.kill(os.getpid(), signal.SIGTERM)

        assert len(interrupted) == 5, "should have stopped after the signal"
        found = latest_checkpoint(tmp_path)
        assert found is not None

        resumed_model, resumed_opt = build()
        with torch.no_grad():
            for p in resumed_model.parameters():
                p.zero_()
        state, _ = load_checkpoint(found, model=resumed_model, optimizer=resumed_opt)
        assert state.step == 5

        for _ in range(5):
            resumed_opt.zero_grad()
            loss = nn.functional.mse_loss(resumed_model(data), target)
            loss.backward()
            resumed_opt.step()
            interrupted.append(float(loss))

        assert len(interrupted) == 10
        for i, (a, b) in enumerate(zip(reference, interrupted)):
            assert abs(a - b) < 1e-5, f"trajectory diverged at step {i}: {a} vs {b}"


class TestMaskedDistanceLoss:
    def _batch(self, names=("P-P", "O3'-C2'"), bins=8, length=5):
        torch.manual_seed(0)
        logits = {n: torch.randn(1, bins, length, length) for n in names}
        targets = {n: torch.randint(0, bins, (1, length, length)) for n in names}
        masks = {n: torch.zeros(1, length, length) for n in names}
        return logits, targets, masks

    def test_nothing_measured_gives_zero_not_nan(self):
        """Most structures have no reactivity-paired distances at all."""
        logits, targets, masks = self._batch()
        total, parts = masked_distance_loss(logits, targets, masks)
        assert torch.isfinite(total) and float(total) == 0.0
        assert set(parts) == set(logits)

    def test_only_masked_pairs_contribute(self):
        logits, targets, masks = self._batch()
        masks["P-P"][0, 1, 3] = 1.0
        total, parts = masked_distance_loss(logits, targets, masks)
        expected = torch.nn.functional.cross_entropy(
            logits["P-P"][:, :, 1, 3], targets["P-P"][:, 1, 3]
        )
        assert abs(parts["P-P"] - float(expected)) < 1e-6
        assert parts["O3'-C2'"] == 0.0

    def test_weights_are_applied(self):
        logits, targets, masks = self._batch()
        for name in masks:
            masks[name][0, 0, 1] = 1.0
        plain, _ = masked_distance_loss(logits, targets, masks)
        scaled, _ = masked_distance_loss(
            logits, targets, masks, weights={"P-P": 2.0, "O3'-C2'": 2.0}
        )
        assert abs(float(scaled) - 2 * float(plain)) < 1e-5

    def test_gradient_flows_from_a_single_measured_pair(self):
        logits, targets, masks = self._batch()
        logits["P-P"].requires_grad_(True)
        masks["P-P"][0, 2, 4] = 1.0
        total, _ = masked_distance_loss(logits, targets, masks)
        total.backward()
        assert torch.count_nonzero(logits["P-P"].grad) > 0

    def test_missing_targets_raise_rather_than_train_on_nothing(self):
        logits, _, _ = self._batch()
        with pytest.raises(ValueError, match="no atom pair"):
            masked_distance_loss(logits, {}, {})


def test_run_metadata_records_what_ran(tmp_path):
    path = write_run_metadata(
        tmp_path, {"arm": "d_learned", "reinitialised": ["msa_embedder.rna_fm_reduction"]}
    )
    data = json.loads(Path(path).read_text())
    assert data["arm"] == "d_learned"
    assert "msa_embedder.rna_fm_reduction" in data["reinitialised"]


class TestHeadsAreCheckpointed:
    """Regression: the auxiliary heads are a separate ModuleDict, so they were
    not in the model's state dict. The checkpoints loaded cleanly and scoring
    them would have reported randomly initialised heads."""

    def _heads(self):
        torch.manual_seed(0)
        return nn.ModuleDict({"distance": nn.Linear(8, 4), "lw": nn.Linear(8, 3)})

    def test_heads_round_trip(self, tmp_path):
        model, heads = nn.Linear(4, 4), self._heads()
        opt = torch.optim.Adam(list(model.parameters()) + list(heads.parameters()))
        save_checkpoint(tmp_path / "ck.pt", model=model, optimizer=opt,
                        state=TrainState(step=3), config={}, heads=heads)

        fresh = self._heads()
        with torch.no_grad():
            for p in fresh.parameters():
                p.zero_()
        load_checkpoint(tmp_path / "ck.pt", model=nn.Linear(4, 4), heads=fresh)
        for a, b in zip(heads.parameters(), fresh.parameters()):
            assert torch.equal(a, b)

    def test_a_checkpoint_without_heads_is_refused(self, tmp_path):
        """Scoring one would report randomly initialised heads as a result."""
        model = nn.Linear(4, 4)
        opt = torch.optim.Adam(model.parameters())
        save_checkpoint(tmp_path / "old.pt", model=model, optimizer=opt,
                        state=TrainState(), config={})      # no heads=
        with pytest.raises(RuntimeError, match="no head weights"):
            load_checkpoint(tmp_path / "old.pt", model=nn.Linear(4, 4),
                            heads=self._heads())

    def test_loading_without_asking_for_heads_still_works(self, tmp_path):
        model = nn.Linear(4, 4)
        opt = torch.optim.Adam(model.parameters())
        save_checkpoint(tmp_path / "ck.pt", model=model, optimizer=opt,
                        state=TrainState(step=9), config={})
        state, _ = load_checkpoint(tmp_path / "ck.pt", model=nn.Linear(4, 4))
        assert state.step == 9
