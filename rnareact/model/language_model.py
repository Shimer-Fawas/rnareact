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


# ---------------------------------------------------------------------------
# flash-attn is an unconditional top-level import in RiNALMo, but optional in use
# ---------------------------------------------------------------------------
#
# rinalmo/model/attention.py imports at module scope:
#
#     from flash_attn import flash_attn_varlen_qkvpacked_func, flash_attn_qkvpacked_func
#     from flash_attn.layers.rotary import RotaryEmbedding
#     from flash_attn.bert_padding import unpad_input, pad_input
#
# so `import rinalmo.model` fails outright without the package, even though every
# one of those symbols is used only inside FlashSelfAttention and
# FlashMultiHeadSelfAttention, which modules.py instantiates only when
# use_flash_attn is True. With it False, RiNALMo uses a pure-torch
# MultiHeadSelfAttention and no flash symbol is ever touched.
#
# flash-attn needs a CUDA toolchain to build and does not always have a wheel for
# a given torch/CUDA pair. Since RiNALMo is frozen here -- no backward pass
# through its attention -- the speed difference does not justify blocking on the
# build. install_flash_attn_stub() satisfies the imports with objects that raise
# if anything actually calls them, so a silent fall-through to a stub is
# impossible.

import importlib
import sys
import types


def _unavailable(name: str):
    def _raise(*args, **kwargs):
        raise RuntimeError(
            f"flash_attn.{name} was called, but flash-attn is not installed and "
            "this model was built with use_flash_attn=False. Build flash-attn, or "
            "check that load_rinalmo() set use_flash_attn=False."
        )
    return _raise


_STUB_MARKER = "__rnareact_flash_attn_stub__"


def flash_attn_is_real() -> bool:
    """True only when a genuine flash-attn is importable.

    Checking importability alone is not enough: once the stub is registered it
    is itself importable, so a second call would report the real package as
    present and re-enable the flash path on a box that cannot build it.
    """
    try:
        module = importlib.import_module("flash_attn")
    except ImportError:
        return False
    return not getattr(module, _STUB_MARKER, False)


def install_flash_attn_stub(*, force: bool = False) -> bool:
    """Register a stub flash_attn in sys.modules. Returns True if a stub is in
    place (whether installed now or earlier in the process).

    No-op when the real flash-attn is importable, unless force is set.
    """
    if not force:
        if flash_attn_is_real():
            return False
        if getattr(sys.modules.get("flash_attn"), _STUB_MARKER, False):
            return True  # already stubbed by an earlier call

    root = types.ModuleType("flash_attn")
    root.__path__ = []  # mark as a package so submodule imports resolve
    setattr(root, _STUB_MARKER, True)
    root.flash_attn_qkvpacked_func = _unavailable("flash_attn_qkvpacked_func")
    root.flash_attn_varlen_qkvpacked_func = _unavailable("flash_attn_varlen_qkvpacked_func")

    layers = types.ModuleType("flash_attn.layers")
    layers.__path__ = []
    rotary = types.ModuleType("flash_attn.layers.rotary")

    class RotaryEmbedding:  # instantiated only on the flash path
        def __init__(self, *args, **kwargs):
            _unavailable("layers.rotary.RotaryEmbedding")()

    rotary.RotaryEmbedding = RotaryEmbedding
    layers.rotary = rotary

    bert_padding = types.ModuleType("flash_attn.bert_padding")
    bert_padding.unpad_input = _unavailable("bert_padding.unpad_input")
    bert_padding.pad_input = _unavailable("bert_padding.pad_input")

    root.layers = layers
    root.bert_padding = bert_padding

    sys.modules.update({
        "flash_attn": root,
        "flash_attn.layers": layers,
        "flash_attn.layers.rotary": rotary,
        "flash_attn.bert_padding": bert_padding,
    })
    return True


def load_rinalmo(
    checkpoint: str | None = None,
    *,
    variant: str = "giga",
    use_flash_attn: bool | None = None,
    device: str = "cpu",
):
    """Build RiNALMo, stubbing flash-attn when it is not installed.

    use_flash_attn defaults to True when the real package is importable and
    False otherwise, so a box with a working build keeps the fast path.
    Returns (model, info) where info records what was decided.
    """
    stubbed = install_flash_attn_stub()
    if use_flash_attn is None:
        use_flash_attn = flash_attn_is_real()
    if use_flash_attn and not flash_attn_is_real():
        raise RuntimeError(
            "use_flash_attn=True but flash-attn is not installed (a stub is in place)"
        )

    import torch  # noqa: F811  (kept local so the stub is in place first)

    config_mod = importlib.import_module("rinalmo.config")
    model_mod = importlib.import_module("rinalmo.model.model")

    cfg = config_mod.model_config(variant)
    cfg.model.transformer.use_flash_attn = use_flash_attn
    model = model_mod.RiNALMo(cfg)

    missing: list[str] = []
    unexpected: list[str] = []
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt.get("model", ckpt))
        state = {k[len("model."):] if k.startswith("model.") else k: v for k, v in state.items()}
        result = model.load_state_dict(state, strict=False)
        missing, unexpected = list(result.missing_keys), list(result.unexpected_keys)

    model.eval().to(device)
    for param in model.parameters():
        param.requires_grad_(False)

    info = {
        "variant": variant,
        "embed_dim": RINALMO_DIMS[variant],
        "use_flash_attn": use_flash_attn,
        "flash_attn_stubbed": stubbed,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }
    return model, info
