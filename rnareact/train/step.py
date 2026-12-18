"""The per-batch forward and loss.

The auxiliary heads read RhoFold+'s pair representation, but RhoFold.forward()
returns only its per-cycle output dicts -- pair_fea stays inside
forward_one_cycle. Rather than reimplement the recycling loop (which would
silently drift from upstream, the same reason conditioning.py wraps the
embedder instead), a forward hook on the E2Eformer captures the pair tensor it
returns. With recycling the hook fires once per cycle; the last capture is the
one the heads are trained on, matching the coordinates RhoFold+ finally emits.
"""

from __future__ import annotations

import contextlib

import torch

from ..model.heads import masked_cross_entropy
from .loop import masked_distance_loss


class PairFeatureTap:
    """Capture the pair representation that the E2Eformer returns.

    E2EformerStack.forward returns (msa_fea, pair_fea, single_fea), so the
    tensor wanted is output[1].
    """

    def __init__(self, e2eformer) -> None:
        self.module = e2eformer
        self.pair_fea: torch.Tensor | None = None
        self.calls = 0
        self._handle = None

    def _hook(self, _module, _inputs, output):
        if not isinstance(output, (tuple, list)) or len(output) < 2:
            raise RuntimeError(
                "E2Eformer returned an unexpected shape; expected "
                f"(msa, pair, single), got {type(output).__name__} "
                f"of length {len(output) if hasattr(output, '__len__') else '?'}"
            )
        self.pair_fea = output[1]
        self.calls += 1

    def __enter__(self) -> "PairFeatureTap":
        self._handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return None

    def require(self) -> torch.Tensor:
        if self.pair_fea is None:
            raise RuntimeError(
                "the E2Eformer hook never fired; the auxiliary heads have no "
                "pair representation to read, so this batch would train nothing"
            )
        return self.pair_fea


def find_e2eformer(model):
    """Locate the E2Eformer through however many wrappers are in the way."""
    node = getattr(model, "module", model)          # DDP
    node = getattr(node, "rhofold", node)           # reactivity conditioning
    e2eformer = getattr(node, "e2eformer", None)
    if e2eformer is None:
        raise TypeError(
            "expected a RhoFold model exposing .e2eformer; got "
            f"{type(node).__name__}"
        )
    return e2eformer


def compute_losses(
    pair_fea: torch.Tensor,
    heads,
    batch: dict,
    *,
    weights: dict[str, float] | None = None,
    lw_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Auxiliary distance and Leontis-Westhof losses from the pair track.

    Returns (total, per-term values for logging). Both terms are masked: most
    structures have no reactivity-paired distances at all, so an unmasked mean
    would be dominated by positions where nothing was measured.
    """
    logged: dict[str, float] = {}

    dist_head = heads["distance"]
    dist_logits = dist_head(pair_fea)

    # The loader stores distances in Angstroms; the head needs bin indices, and
    # the bin ranges live on the head so there is one source of truth for them.
    targets = {}
    for name, value in batch["distance_targets"].items():
        targets[name] = (
            dist_head.bin_targets(name, value)
            if value.dtype.is_floating_point else value
        )

    dist_total, dist_parts = masked_distance_loss(
        dist_logits, targets, batch["distance_masks"], weights
    )
    logged.update({f"dist/{k}": v for k, v in dist_parts.items()})

    lw_logits = heads["lw"](pair_fea)
    lw_loss = masked_cross_entropy(lw_logits, batch["lw_labels"], batch["lw_mask"])
    logged["lw"] = float(lw_loss.detach())

    total = dist_total + lw_weight * lw_loss
    logged["total"] = float(total.detach())
    return total, logged


def train_step(
    model,
    heads,
    batch: dict,
    optimizer,
    *,
    arm: dict,
    precision: str = "bf16",
    grad_clip: float = 1.0,
    device: str = "cpu",
) -> dict[str, float]:
    """One optimisation step. Returns the logged losses.

    The reactivity is set on the conditioner before the forward pass; a learned
    arm whose reactivity was never set raises rather than quietly predicting an
    unconditioned structure, which would make it the control arm.
    """
    model.train()
    heads.train()
    optimizer.zero_grad(set_to_none=True)

    if arm.get("reactivity") == "learned":
        target = getattr(model, "module", model)
        target.set_reactivity(
            reactivity=batch["reactivity"].to(device),
            mask=batch.get("reactivity_mask", None),
            probe=batch.get("probe", None),
        )

    use_amp = precision == "bf16" and torch.cuda.is_available()
    autocast = (
        torch.autocast("cuda", dtype=torch.bfloat16) if use_amp
        else contextlib.nullcontext()
    )

    with PairFeatureTap(find_e2eformer(model)) as tap, autocast:
        model(batch["tokens"].to(device), batch["fm_tokens"].to(device),
              batch["sequence"])
        # bf16 autocast leaves the pair track in bf16; the heads' cross entropy
        # is computed in fp32 so a 36-way softmax does not lose resolution.
        loss, logged = compute_losses(tap.require().float(), heads, batch)

    loss.backward()
    if grad_clip:
        trainable = [p for p in list(model.parameters()) + list(heads.parameters())
                     if p.requires_grad and p.grad is not None]
        if trainable:
            logged["grad_norm"] = float(
                torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            )
    optimizer.step()
    logged["recycles"] = tap.calls
    return logged
