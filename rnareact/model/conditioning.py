"""Inject reactivity-derived features into RhoFold+'s pair and single tracks.

RhoFold+ builds its pair representation inside ``forward_one_cycle``:

    msa_fea, pair_fea = self.msa_embedder.forward(tokens=..., rna_fm_tokens=...)
    ... recycling adds to msa_fea[..., 0, :, :] and pair_fea ...
    msa_fea, pair_fea, single_fea = self.e2eformer(m=msa_fea, z=pair_fea, ...)

Rather than reimplement that loop, which would silently drift from upstream, we
wrap the embedder so the tensors it returns already carry the reactivity bias.
Recycling, the E2Eformer, the structure module and every head are untouched.

Reactivity is set per batch before the forward pass:

    conditioned.set_reactivity(reactivity=r, mask=m, probe=p)
    outputs = model(tokens, rna_fm_tokens, seq)

Calling the model without setting reactivity first raises, rather than silently
predicting an unconditioned structure, which would make an ablation arm quietly
identical to the control.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .reactivity_encoder import ReactivityEncoder, ReactivityEncoderConfig


class _ConditionedEmbedder(nn.Module):
    """Stands in for RhoFold+'s MSAEmbedder, adding the reactivity bias."""

    def __init__(self, embedder: nn.Module, encoder: ReactivityEncoder) -> None:
        super().__init__()
        self.embedder = embedder
        # Held in a list so nn.Module does not register the encoder here as
        # well as on the wrapper. Registered twice, PyTorch reports it under
        # whichever name it reaches first -- which was rhofold.msa_embedder.
        # encoder, so freeze_except(model, ("encoder.",)) froze the encoder and
        # left nothing trainable.
        self._encoder = [encoder]
        self._batch: dict | None = None
        self._require = True

    @property
    def encoder(self) -> ReactivityEncoder:
        return self._encoder[0]

    def set_reactivity(self, **batch) -> None:
        self._batch = batch

    def clear_reactivity(self) -> None:
        self._batch = None

    def forward(self, tokens, rna_fm_tokens=None, is_BKL=True, **kwargs):
        msa_fea, pair_fea = self.embedder.forward(
            tokens=tokens, rna_fm_tokens=rna_fm_tokens, is_BKL=is_BKL, **kwargs
        )
        if self._batch is None:
            if self._require:
                raise RuntimeError(
                    "reactivity conditioning is attached but no reactivity was set; "
                    "call set_reactivity(...) before forward, or detach the conditioner"
                )
            return msa_fea, pair_fea

        single_up, pair_up = self.encoder(**self._batch)

        length = pair_fea.shape[-2]
        if single_up.shape[-2] != length:
            raise ValueError(
                f"reactivity length {single_up.shape[-2]} does not match "
                f"sequence length {length}; the join is misaligned"
            )

        # msa_fea is [*, depth, L, c_m]; recycling updates row 0, so do the same.
        msa_fea = msa_fea.clone()
        msa_fea[..., 0, :, :] = msa_fea[..., 0, :, :] + single_up
        pair_fea = pair_fea + pair_up
        return msa_fea, pair_fea


class ReactivityConditionedRhoFold(nn.Module):
    """RhoFold+ with a reactivity encoder attached to its embedder.

    The wrapped model keeps RhoFold+'s own forward signature, so existing
    inference and training code needs no change beyond set_reactivity.

    Load pretrained RhoFold+ weights into the bare model *before* wrapping.
    Wrapping renames the embedder's parameters (msa_embedder.x becomes
    rhofold.msa_embedder.embedder.x), so a checkpoint loaded afterwards will
    not match. train/train.py enforces this order.
    """

    def __init__(
        self,
        rhofold: nn.Module,
        encoder: ReactivityEncoder | None = None,
        *,
        config: ReactivityEncoderConfig | None = None,
        require_reactivity: bool = True,
    ) -> None:
        super().__init__()
        if not hasattr(rhofold, "msa_embedder"):
            raise TypeError("expected a RhoFold model exposing .msa_embedder")
        # Registered before rhofold so the encoder's canonical parameter name is
        # "encoder.*", which is what freeze_except and the training log expect.
        self.encoder = encoder or ReactivityEncoder(config)
        self.rhofold = rhofold
        self._conditioned = _ConditionedEmbedder(rhofold.msa_embedder, self.encoder)
        self._conditioned._require = require_reactivity
        rhofold.msa_embedder = self._conditioned

    def set_reactivity(self, **batch) -> None:
        self._conditioned.set_reactivity(**batch)

    def clear_reactivity(self) -> None:
        self._conditioned.clear_reactivity()

    def detach_conditioner(self) -> nn.Module:
        """Restore the original embedder and return the bare RhoFold model."""
        self.rhofold.msa_embedder = self._conditioned.embedder
        return self.rhofold

    def forward(self, *args, **kwargs):
        return self.rhofold(*args, **kwargs)


def freeze_except(model: nn.Module, trainable_prefixes: tuple[str, ...]) -> dict[str, int]:
    """Freeze every parameter whose name starts with none of the prefixes.

    Returns the trainable and frozen parameter counts, which the training log
    records: an arm that accidentally trains the whole 650M-parameter language
    model is otherwise hard to distinguish from one that does not.
    """
    trainable = frozen = 0
    for name, param in model.named_parameters():
        if any(name.startswith(prefix) for prefix in trainable_prefixes):
            param.requires_grad_(True)
            trainable += param.numel()
        else:
            param.requires_grad_(False)
            frozen += param.numel()
    return {"trainable": trainable, "frozen": frozen}
