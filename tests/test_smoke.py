"""Smoke tests that need the real weights. Run on the GPU box, not in CI.

    bash env/fetch_weights.sh
    python -m pytest tests/test_smoke.py -v

Every test skips when the weights or the upstream packages are absent, so the
suite stays green in the analysis container. The point of this file is to check
the assumptions tests/test_model.py makes against stubs:

  * RhoFold+'s msa_embedder.forward(tokens, rna_fm_tokens, is_BKL) returns
    (msa_fea [B, K, L, 256], pair_fea [B, L, L, 128]).
  * RiNALMo-giga emits 1280-dimensional representations.

If upstream changes either, the stub-based tests keep passing and only this
file catches it.
"""

import os
import pathlib

import pytest

torch = pytest.importorskip("torch")

WEIGHTS = pathlib.Path(os.environ.get("RNAREACT_WEIGHTS", "pretrained"))
RHOFOLD_CKPT = WEIGHTS / "RhoFold_pretrained.pt"
RINALMO_CKPT = WEIGHTS / "rinalmo_giga_pretrained.pt"

C_M, C_Z, RINALMO_DIM = 256, 128, 1280

needs_rhofold = pytest.mark.skipif(
    not RHOFOLD_CKPT.exists(), reason=f"no RhoFold+ weights at {RHOFOLD_CKPT}"
)
needs_rinalmo = pytest.mark.skipif(
    not RINALMO_CKPT.exists(), reason=f"no RiNALMo weights at {RINALMO_CKPT}"
)


def _load_rhofold():
    rhofold_mod = pytest.importorskip("rhofold.rhofold")
    config_mod = pytest.importorskip("rhofold.config")
    model = rhofold_mod.RhoFold(config_mod.rhofold_config)
    ckpt = torch.load(RHOFOLD_CKPT, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    return model, missing, unexpected


@needs_rhofold
def test_rhofold_weights_load_cleanly():
    """A silently partial load produces a model that runs and predicts noise."""
    _, missing, unexpected = _load_rhofold()
    # RNA-FM ships inside the package and may be absent from the checkpoint.
    missing = [k for k in missing if not k.startswith("msa_embedder.rna_fm.")]
    assert not missing, f"missing keys: {missing[:10]}"
    assert not unexpected, f"unexpected keys: {list(unexpected)[:10]}"


@needs_rhofold
def test_embedder_contract_matches_the_stub():
    """tests/test_model.py mimics this signature and these shapes."""
    model, _, _ = _load_rhofold()
    model.eval()
    length, depth = 24, 2
    tokens = torch.zeros(1, depth, length, dtype=torch.long)
    fm_tokens = torch.zeros(1, length, dtype=torch.long)
    with torch.no_grad():
        msa_fea, pair_fea = model.msa_embedder.forward(
            tokens=tokens, rna_fm_tokens=fm_tokens, is_BKL=True
        )
    assert msa_fea.shape == (1, depth, length, C_M), msa_fea.shape
    assert pair_fea.shape == (1, length, length, C_Z), pair_fea.shape


@needs_rhofold
def test_conditioning_leaves_pretrained_predictions_unchanged():
    """The zero-init guarantee, on the real model rather than a stub."""
    from rnareact.model.conditioning import ReactivityConditionedRhoFold

    model, _, _ = _load_rhofold()
    model.eval()
    length, depth = 24, 2
    tokens = torch.zeros(1, depth, length, dtype=torch.long)
    fm_tokens = torch.zeros(1, length, dtype=torch.long)
    with torch.no_grad():
        before = model.msa_embedder.forward(
            tokens=tokens, rna_fm_tokens=fm_tokens, is_BKL=True
        )[1]

    wrapped = ReactivityConditionedRhoFold(model).eval()
    wrapped.set_reactivity(reactivity=torch.rand(1, length))
    with torch.no_grad():
        after = model.msa_embedder.forward(
            tokens=tokens, rna_fm_tokens=fm_tokens, is_BKL=True
        )[1]
    assert torch.allclose(before, after, atol=1e-6)


@needs_rinalmo
def test_rinalmo_emits_1280_dimensional_embeddings():
    """Works with or without a flash-attn build; load_rinalmo stubs it if absent."""
    pytest.importorskip("rinalmo.config")
    from rnareact.model.language_model import load_rinalmo

    model, info = load_rinalmo(str(RINALMO_CKPT), variant="giga")
    print(f"flash_attn stubbed: {info['flash_attn_stubbed']}, "
          f"use_flash_attn: {info['use_flash_attn']}")
    assert info["embed_dim"] == RINALMO_DIM
    # A checkpoint that matches should leave no unexpected keys; missing keys
    # for the LM head are fine, we only use representations.
    assert not info["unexpected_keys"], info["unexpected_keys"][:10]

    with torch.no_grad():
        out = model(torch.zeros(1, 16, dtype=torch.long), need_attn_weights=False)
    rep = out["representation"] if isinstance(out, dict) else out
    assert rep.shape[-1] == RINALMO_DIM, rep.shape


@needs_rhofold
@needs_rinalmo
def test_language_model_swap_reports_its_confound():
    """Swapping RiNALMo for RNA-FM reinitialises rna_fm_reduction.

    This is why the ablation needs a RiNALMo-without-reactivity arm.
    """
    from rnareact.model.language_model import swap_language_model

    pytest.importorskip("rinalmo.config")

    from rnareact.model.language_model import load_rinalmo

    rhofold, _, _ = _load_rhofold()
    rinalmo, _ = load_rinalmo(str(RINALMO_CKPT), variant="giga")
    report = swap_language_model(rhofold, rinalmo, variant="giga")

    assert report.embed_dim == RINALMO_DIM
    assert report.previous_dim == 640
    assert report.confounded_with_pretrained()
    assert rhofold.msa_embedder.rna_fm_reduction.in_features == RINALMO_DIM + C_M
    assert report.frozen_params > 1e8, "RiNALMo should be frozen"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_is_visible_and_reports_memory():
    n = torch.cuda.device_count()
    assert n > 0
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        print(f"cuda:{i} {props.name} {props.total_memory / 1e9:.1f} GB")


@needs_rhofold
def test_e2eformer_returns_pair_features_where_the_tap_expects_them():
    """train/step.py taps output[1] of E2EformerStack.forward.

    tests/test_step.py mimics the (msa, pair, single) contract with a stub, so
    only this test catches an upstream change to it.
    """
    from rnareact.train.step import PairFeatureTap, find_e2eformer

    model, _, _ = _load_rhofold()
    model.eval()
    length, depth = 24, 2
    tokens = torch.zeros(1, depth, length, dtype=torch.long)
    fm_tokens = torch.zeros(1, length, dtype=torch.long)

    with PairFeatureTap(find_e2eformer(model)) as tap:
        with torch.no_grad():
            model(tokens, fm_tokens, "A" * length)

    assert tap.calls > 0, "the E2Eformer hook never fired"
    pair = tap.require()
    assert pair.shape == (1, length, length, C_Z), pair.shape
    print(f"pair features {tuple(pair.shape)} captured over {tap.calls} recycles")
