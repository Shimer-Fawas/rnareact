"""Training-loop machinery: arms, checkpointing, preemption, loss composition.

Split from the entry point so every piece is testable on CPU without weights.

The ablation arms. Arm E exists because swapping RiNALMo for RNA-FM
reinitialises msa_embedder.rna_fm_reduction (see model/language_model.py), so a
RiNALMo+reactivity arm compared against pretrained RhoFold+ confounds the
language-model swap with the reactivity conditioning. Without arm E the
headline comparison is uninterpretable.
"""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ARMS: dict[str, dict] = {
    "a_baseline":      {"reactivity": False, "rinalmo": False, "aux_heads": True},
    "b_2d_prior":      {"reactivity": "prior", "rinalmo": False, "aux_heads": True},
    "c_tabulated":     {"reactivity": "restraint", "rinalmo": False, "aux_heads": True},
    "d_learned":       {"reactivity": "learned", "rinalmo": True, "aux_heads": True},
    "e_rinalmo_only":  {"reactivity": False, "rinalmo": True, "aux_heads": True},
}


@dataclasses.dataclass
class TrainState:
    """Everything needed to resume a run exactly where it stopped."""

    step: int = 0
    epoch: int = 0
    samples_seen: int = 0
    best_metric: float = float("-inf")
    wall_seconds: float = 0.0

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TrainState":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


class PreemptionGuard:
    """Catch SIGTERM so a spot preemption saves instead of losing the run.

    GCP sends SIGTERM roughly 30 seconds before reclaiming a spot instance. The
    handler only sets a flag; the training loop checks it between steps and
    saves, because writing a checkpoint from inside a signal handler can land
    mid-write and produce a file that will not load.
    """

    def __init__(self, signals=(signal.SIGTERM, signal.SIGINT)) -> None:
        self.triggered = False
        self.signal_name: str | None = None
        self._signals = signals
        self._previous: dict = {}

    def _handle(self, signum, _frame) -> None:
        self.triggered = True
        self.signal_name = signal.Signals(signum).name

    def __enter__(self) -> "PreemptionGuard":
        for sig in self._signals:
            try:
                self._previous[sig] = signal.signal(sig, self._handle)
            except ValueError:
                pass  # not on the main thread; tests may run off-thread
        return self

    def __exit__(self, *exc) -> None:
        for sig, handler in self._previous.items():
            try:
                signal.signal(sig, handler)
            except ValueError:
                pass
        return None


def save_checkpoint(
    path: str | Path,
    *,
    model,
    optimizer,
    state: TrainState,
    config: dict,
    scheduler=None,
    heads=None,
) -> Path:
    """Write a checkpoint atomically.

    A checkpoint half-written when the instance is reclaimed is worse than no
    checkpoint, so write to a temporary name and rename -- rename is atomic
    within a filesystem, so the visible file is always complete.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The auxiliary heads are a separate ModuleDict, so they are NOT in the
    # model's state dict. Omitting them produced checkpoints that loaded
    # cleanly and scored randomly initialised heads.
    payload = {
        "model": (model.module if hasattr(model, "module") else model).state_dict(),
        "heads": heads.state_dict() if heads is not None else None,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "state": state.to_dict(),
        "config": config,
        "saved_at": time.time(),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(
    path: str | Path, *, model=None, optimizer=None, scheduler=None,
    heads=None, map_location="cpu",
) -> tuple[TrainState, dict]:
    """Restore a checkpoint. Returns (state, config)."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if model is not None:
        target = model.module if hasattr(model, "module") else model
        target.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if heads is not None:
        if payload.get("heads") is None:
            raise RuntimeError(
                f"{Path(path).name} carries no head weights, so scoring it "
                "would report randomly initialised heads. It predates the fix; "
                "retrain or evaluate a newer checkpoint."
            )
        heads.load_state_dict(payload["heads"])
    return TrainState.from_dict(payload["state"]), payload.get("config", {})


def latest_checkpoint(directory: str | Path) -> Path | None:
    """Newest complete checkpoint in a run directory, ignoring partial writes."""
    directory = Path(directory)
    if not directory.is_dir():
        return None
    candidates = [p for p in directory.glob("*.pt") if not p.name.endswith(".tmp")]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def masked_distance_loss(
    logits: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
    weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Cross entropy per atom pair over measured pairs only.

    Returns (total, per-atom-pair values for logging). Atom pairs with nothing
    measured in the batch contribute zero rather than NaN: most structures have
    no reactivity-paired distances at all, so an unmasked mean would poison the
    gradient for every batch.
    """
    total = None
    parts: dict[str, float] = {}
    for name, logit in logits.items():
        if name not in targets or name not in masks:
            continue
        mask = masks[name]
        mask = mask > 0 if mask.dtype != torch.bool else mask
        per_pair = F.cross_entropy(logit, targets[name].clamp_min(0), reduction="none")
        denom = mask.sum()
        loss = (per_pair * mask).sum() / denom if denom > 0 else (per_pair * 0.0).sum()
        weight = (weights or {}).get(name, 1.0)
        total = loss * weight if total is None else total + loss * weight
        parts[name] = float(loss.detach())
    if total is None:
        raise ValueError("no atom pair had both targets and a mask")
    return total, parts


def arm_config(name: str) -> dict:
    if name not in ARMS:
        raise ValueError(f"unknown arm {name!r}; expected one of {sorted(ARMS)}")
    return dict(ARMS[name])


def write_run_metadata(directory: str | Path, metadata: dict) -> Path:
    """Record what actually ran, next to the checkpoints.

    Includes whether the language model was swapped and what that reinitialised,
    so an arm cannot later be mistaken for a clean comparison.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run.json"
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str))
    return path
