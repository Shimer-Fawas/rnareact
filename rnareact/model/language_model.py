"""Swap RiNALMo in for RhoFold+'s built-in RNA-FM language model.

RhoFold+'s MSAEmbedder holds RNA-FM (640-dim) and fuses it into the MSA track:

    self.rna_fm_dim = 640
    self.rna_fm_reduction = nn.Linear(self.rna_fm_dim + c_m, c_m)
    ...
    msa_fea = self.rna_fm_reduction(torch.cat([token_representations, msa_fea], -1))

RiNALMo-giga emits 1280-dim representations, so rna_fm_reduction changes shape
from Linear(896, 256) to Linear(1408, 256). That layer therefore CANNOT inherit
its pretrained weights.

This has a consequence for the ablation design: substituting RiNALMo perturbs
the pretrained model on its own, independently of any reactivity conditioning.
An arm that swaps the language model *and* adds reactivity cannot be compared
against pretrained RhoFold+ with RNA-FM, because the two differences are
confounded. Run a RiNALMo-without-reactivity arm as well; swap_language_model
records what it reinitialised so the training log makes this auditable.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

RINALMO_DIMS: dict[str, int] = {
    "giga": 1280,   # 650M params, 33 blocks
    "mega": 640,    # 150M
    "micro": 480,   # 35M
    "nano": 320,
}


@dataclass
class SwapReport:
    """What changed, for the training log."""

    language_model: str
    embed_dim: int
    previous_dim: int
    reinitialised: tuple[str, ...]
    frozen_params: int

    def confounded_with_pretrained(self) -> bool:
        """True when the swap alone changes predictions at initialisation."""
        return bool(self.reinitialised)


class _RiNALMoAsRnaFm(nn.Module):
    """Adapts RiNALMo's forward to the call RhoFold+ makes on RNA-FM.

    RhoFold+ calls:
        results = self.rna_fm(tokens, need_head_weights=False,
                              repr_layers=[12], return_contacts=False)
        token_representations = results["representations"][12]

    RiNALMo returns a dict with a "representation" key from
    forward(tokens, need_attn_weights=False). We present RiNALMo's final-layer
    representation under whatever layer index RhoFold+ asks for, since there is
    no correspondence between the two models' layer numbering.
    """

    def __init__(self, rinalmo: nn.Module) -> None:
        super().__init__()
        self.rinalmo = rinalmo

    def forward(self, tokens, need_head_weights=False, repr_layers=(12,), return_contacts=False):
        out = self.rinalmo(tokens, need_attn_weights=False)
        if isinstance(out, dict):
            rep = out.get("representation", out.get("representations"))
            if isinstance(rep, dict):
                rep = rep[max(rep)]
        else:
            rep = out
        if rep is None:
            raise RuntimeError(
                "RiNALMo returned no representation; its forward signature has changed"
            )
        layers = list(repr_layers) or [12]
        return {"representations": {layer: rep for layer in layers}}


def swap_language_model(
    rhofold: nn.Module,
    rinalmo: nn.Module,
    *,
    variant: str = "giga",
    freeze: bool = True,
    c_m: int = 256,
) -> SwapReport:
    """Replace RNA-FM with RiNALMo inside rhofold.msa_embedder, in place.

    Call this on the bare model after loading RhoFold+ weights and before
    attaching reactivity conditioning. RiNALMo is frozen by default: a full
    fine-tune of 650M parameters on a few hundred structures overfits.
    """
    if variant not in RINALMO_DIMS:
        raise ValueError(f"unknown RiNALMo variant {variant!r}; expected one of {sorted(RINALMO_DIMS)}")

    embedder = getattr(rhofold, "msa_embedder", None)
    if embedder is None or not hasattr(embedder, "rna_fm_reduction"):
        raise TypeError(
            "expected rhofold.msa_embedder with rna_fm_reduction; attach the "
            "language model before wrapping with reactivity conditioning"
        )
    if getattr(embedder, "rna_fm", None) is None:
        raise ValueError(
            "this RhoFold model was built with rna_fm disabled; enable it in the "
            "config so there is a language-model slot to fill"
        )

    embed_dim = RINALMO_DIMS[variant]
    previous_dim = int(getattr(embedder, "rna_fm_dim", 640))

    embedder.rna_fm = _RiNALMoAsRnaFm(rinalmo)
    embedder.rna_fm_dim = embed_dim

    reinitialised: tuple[str, ...] = ()
    if embed_dim != previous_dim:
        old = embedder.rna_fm_reduction
        embedder.rna_fm_reduction = nn.Linear(embed_dim + c_m, c_m).to(
            device=old.weight.device, dtype=old.weight.dtype
        )
        reinitialised = ("msa_embedder.rna_fm_reduction",)

    frozen = 0
    if freeze:
        embedder.rna_fm.eval()
        for param in embedder.rna_fm.parameters():
            param.requires_grad_(False)
            frozen += param.numel()

    return SwapReport(
        language_model=f"rinalmo-{variant}",
        embed_dim=embed_dim,
        previous_dim=previous_dim,
        reinitialised=reinitialised,
        frozen_params=frozen,
    )
