"""Model tests that run on CPU without RhoFold+ weights.

The conditioning path is tested against a stub that mimics RhoFold+'s embedder
contract -- msa_embedder.forward(tokens, rna_fm_tokens, is_BKL) returning
(msa_fea [*, depth, L, c_m], pair_fea [*, L, L, c_z]). tests/test_smoke.py
checks the real model against the same contract on the GPU box, so a change
upstream fails there rather than silently here.
"""

import types

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from rnareact.model.conditioning import (
    ReactivityConditionedRhoFold,
    freeze_except,
)
from rnareact.model.heads import (
    ATOM_PAIRS,
    LW_CLASSES,
    AuxDistHead,
    LWTypeHead,
    masked_cross_entropy,
)
from rnareact.model.reactivity_encoder import (
    PROBES,
    ReactivityEncoder,
    ReactivityEncoderConfig,
    probe_ids,
)

C_M, C_Z, DEPTH = 256, 128, 3
RANGES = {"P-P": (8.0, 24.0), "O3'-C2'": (2.0, 12.0),
          "C2'-O3'": (2.0, 12.0), "O3'-OP2": (2.0, 16.0)}


class StubEmbedder(nn.Module):
    """Mimics RhoFold+'s MSAEmbedder interface."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, tokens, rna_fm_tokens=None, is_BKL=True, **kwargs):
        b, length = tokens.shape[0], tokens.shape[-1]
        g = torch.Generator().manual_seed(0)
        msa = torch.randn(b, DEPTH, length, C_M, generator=g) * self.scale
        pair = torch.randn(b, length, length, C_Z, generator=g) * self.scale
        return msa, pair


class StubRhoFold(nn.Module):
    """Consumes the embedder the way forward_one_cycle does."""

    def __init__(self):
        super().__init__()
        self.msa_embedder = StubEmbedder()
        self.readout = nn.Linear(C_Z, 1)

    def forward(self, tokens, rna_fm_tokens=None, seq=None, **kwargs):
        _, pair = self.msa_embedder.forward(tokens, rna_fm_tokens, True)
        return self.readout(pair).squeeze(-1)


def _inputs(b=2, length=17):
    tokens = torch.zeros(b, DEPTH, length, dtype=torch.long)
    react = torch.rand(b, length)
    return tokens, react


class TestReactivityEncoder:
    def test_shapes(self):
        enc = ReactivityEncoder()
        single, pair = enc(torch.rand(2, 23))
        assert single.shape == (2, 23, C_M)
        assert pair.shape == (2, 23, 23, C_Z)

    def test_contributes_nothing_at_initialisation(self):
        """Fine-tuning must start from the pretrained model's own predictions."""
        single, pair = ReactivityEncoder()(torch.rand(4, 11))
        assert torch.count_nonzero(single) == 0
        assert torch.count_nonzero(pair) == 0

    def test_pair_output_is_symmetric(self):
        enc = ReactivityEncoder().eval()
        with torch.no_grad():
            enc.pair_out.weight.normal_()
            _, pair = enc(torch.rand(2, 13))
        assert torch.allclose(pair, pair.transpose(1, 2), atol=1e-6)

    def test_unmeasured_positions_do_not_leak(self):
        """NaN primer regions must not reach the convolution as a value."""
        enc = ReactivityEncoder().eval()  # dropout would differ between passes
        with torch.no_grad():
            enc.single_out.weight.normal_()
        react = torch.rand(1, 12)
        mask = torch.ones(1, 12)
        react[0, :4] = float("nan")
        mask[0, :4] = 0.0
        other = react.clone()
        other[0, :4] = 7.5  # a different unmeasured value
        with torch.no_grad():
            a, _ = enc(react, mask=mask)
            b, _ = enc(other, mask=mask)
        assert torch.allclose(a, b, atol=1e-6)
        assert torch.isfinite(a).all()

    def test_probe_ids_map_unknown_to_slot(self):
        ids = probe_ids(["1M7", "dms", "not-a-probe"])
        assert ids[0].item() == PROBES.index("1m7")
        assert ids[1].item() == PROBES.index("dms")
        assert ids[2].item() == PROBES.index("unknown")

    def test_rejects_wrong_rank(self):
        with pytest.raises(ValueError, match=r"\[B, L\]"):
            ReactivityEncoder()(torch.rand(2, 3, 4))

    def test_rejects_even_kernel(self):
        with pytest.raises(ValueError, match="odd"):
            ReactivityEncoderConfig(kernel_sizes=(4,))


class TestConditioning:
    def test_attaching_does_not_change_predictions_at_init(self):
        tokens, react = _inputs()
        bare = StubRhoFold().eval()
        with torch.no_grad():
            before = bare(tokens, None, "A" * 17)
        wrapped = ReactivityConditionedRhoFold(bare).eval()
        wrapped.set_reactivity(reactivity=react)
        with torch.no_grad():
            after = wrapped(tokens, None, "A" * 17)
        assert torch.allclose(before, after, atol=1e-7)

    def test_conditioning_changes_predictions_once_trained(self):
        tokens, react = _inputs()
        wrapped = ReactivityConditionedRhoFold(StubRhoFold()).eval()
        with torch.no_grad():
            wrapped.encoder.pair_out.weight.normal_(std=0.5)
        wrapped.set_reactivity(reactivity=react)
        with torch.no_grad():
            conditioned = wrapped(tokens, None, "A" * 17)
        wrapped.set_reactivity(reactivity=torch.zeros_like(react))
        with torch.no_grad():
            flat = wrapped(tokens, None, "A" * 17)
        assert not torch.allclose(conditioned, flat, atol=1e-4)

    def test_forward_without_reactivity_raises(self):
        """An arm that silently drops its conditioning is the control arm."""
        tokens, _ = _inputs()
        wrapped = ReactivityConditionedRhoFold(StubRhoFold())
        with pytest.raises(RuntimeError, match="no reactivity was set"):
            wrapped(tokens, None, "A" * 17)

    def test_length_mismatch_raises(self):
        tokens, _ = _inputs(length=17)
        wrapped = ReactivityConditionedRhoFold(StubRhoFold())
        wrapped.set_reactivity(reactivity=torch.rand(2, 9))
        with pytest.raises(ValueError, match="misaligned"):
            wrapped(tokens, None, "A" * 17)

    def test_detach_restores_the_original_embedder(self):
        bare = StubRhoFold()
        original = bare.msa_embedder
        wrapped = ReactivityConditionedRhoFold(bare)
        assert bare.msa_embedder is not original
        restored = wrapped.detach_conditioner()
        assert restored.msa_embedder is original

    def test_rejects_a_model_without_an_embedder(self):
        with pytest.raises(TypeError, match="msa_embedder"):
            ReactivityConditionedRhoFold(nn.Linear(2, 2))

    def test_gradient_reaches_the_encoder(self):
        """Zero-initialised output layers must still receive gradient."""
        tokens, react = _inputs()
        wrapped = ReactivityConditionedRhoFold(StubRhoFold())
        wrapped.set_reactivity(reactivity=react)
        wrapped(tokens, None, "A" * 17).sum().backward()
        grad = wrapped.encoder.pair_out.weight.grad
        assert grad is not None and torch.count_nonzero(grad) > 0

    def test_encoder_has_one_canonical_parameter_name(self):
        """Registered twice, the encoder is reported under rhofold.* and
        freeze_except leaves nothing trainable."""
        wrapped = ReactivityConditionedRhoFold(StubRhoFold())
        names = [n for n, _ in wrapped.named_parameters()]
        assert any(n.startswith("encoder.") for n in names)
        assert not any(".encoder." in n for n in names)

    def test_wrapping_does_not_rename_rhofold_weights_already_loaded(self):
        """Weights must be loaded before wrapping; check the rename is real."""
        bare = StubRhoFold()
        bare_keys = set(bare.state_dict())
        wrapped = ReactivityConditionedRhoFold(bare)
        wrapped_keys = set(wrapped.state_dict())
        assert "msa_embedder.scale" in bare_keys
        assert "msa_embedder.scale" not in wrapped_keys
        assert "rhofold.msa_embedder.embedder.scale" in wrapped_keys

    def test_freeze_except_counts_and_freezes(self):
        wrapped = ReactivityConditionedRhoFold(StubRhoFold())
        counts = freeze_except(wrapped, ("encoder.",))
        assert counts["trainable"] == sum(p.numel() for p in wrapped.encoder.parameters())
        assert counts["frozen"] > 0
        assert not wrapped.rhofold.readout.weight.requires_grad
        assert wrapped.encoder.pair_out.weight.requires_grad


class TestAuxHeads:
    def test_distance_head_shapes(self):
        out = AuxDistHead(bin_ranges=RANGES)(torch.randn(2, 15, 15, C_Z))
        assert set(out) == set(ATOM_PAIRS)
        for logits in out.values():
            assert logits.shape == (2, 36, 15, 15)

    def test_lw_head_shape(self):
        logits = LWTypeHead()(torch.randn(2, 15, 15, C_Z))
        assert logits.shape == (2, len(LW_CLASSES), 15, 15)

    def test_heads_are_symmetric_in_eval(self):
        z = torch.randn(1, 12, 12, C_Z)
        z = 0.5 * (z + z.transpose(1, 2))
        head = AuxDistHead(bin_ranges=RANGES).eval()
        with torch.no_grad():
            logits = head(z)["P-P"]
        assert torch.allclose(logits, logits.transpose(2, 3), atol=1e-5)

    def test_out_of_range_distances_land_in_end_bins(self):
        head = AuxDistHead(bin_ranges=RANGES)
        idx = head.bin_targets("P-P", torch.tensor([-5.0, 8.0, 16.0, 500.0]))
        assert idx.tolist() == [0, 0, 18, 35]

    def test_missing_bin_range_raises(self):
        with pytest.raises(ValueError, match="no bin range"):
            AuxDistHead(bin_ranges={"P-P": (8.0, 24.0)})

    def test_empty_mask_gives_zero_not_nan(self):
        """A batch with no annotated pairs must not kill a long run."""
        logits = LWTypeHead()(torch.randn(2, 10, 10, C_Z))
        targets = torch.zeros(2, 10, 10, dtype=torch.long)
        loss = masked_cross_entropy(logits, targets, torch.zeros(2, 10, 10))
        assert torch.isfinite(loss) and float(loss) == 0.0

    def test_loss_counts_only_masked_pairs(self):
        torch.manual_seed(0)
        logits = LWTypeHead()(torch.randn(1, 6, 6, C_Z))
        targets = torch.randint(0, len(LW_CLASSES), (1, 6, 6))
        mask = torch.zeros(1, 6, 6)
        mask[0, 2, 4] = 1.0
        import torch.nn.functional as F
        expected = F.cross_entropy(
            logits[:, :, 2, 4], targets[:, 2, 4], reduction="mean"
        )
        assert torch.allclose(masked_cross_entropy(logits, targets, mask), expected, atol=1e-6)


class TestOverfit:
    def test_encoder_can_learn_a_reactivity_to_distance_map(self):
        """A capacity check, not a result: the path must be able to fit at all.

        If this fails, a null ablation result cannot be attributed to the data.
        """
        torch.manual_seed(0)
        enc = ReactivityEncoder(ReactivityEncoderConfig(c_hidden=16, n_blocks=2))
        head = AuxDistHead(c_in=C_Z, bin_ranges=RANGES, dropout=0.0)
        react = torch.rand(4, 12)
        target = head.bin_targets("P-P", 8.0 + 16.0 * react.unsqueeze(2) * react.unsqueeze(1))
        mask = torch.ones(4, 12, 12)
        opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=5e-3)
        first = last = None
        for step in range(60):
            opt.zero_grad()
            _, pair = enc(react)
            loss = masked_cross_entropy(head(pair)["P-P"], target, mask)
            loss.backward()
            opt.step()
            if step == 0:
                first = float(loss)
            last = float(loss)
        assert last < first * 0.6, f"did not fit: {first:.3f} -> {last:.3f}"


class TestLanguageModelSwap:
    """The RiNALMo swap is tested against stubs here and against real weights
    in tests/test_smoke.py."""

    class _Rinalmo(nn.Module):
        def __init__(self, dim=1280):
            super().__init__()
            self.dim = dim
            self.w = nn.Parameter(torch.zeros(dim))

        def forward(self, tokens, need_attn_weights=False):
            return {"representation": torch.zeros(tokens.shape[0], tokens.shape[-1], self.dim)}

    class _Embedder(nn.Module):
        def __init__(self):
            super().__init__()
            self.rna_fm = nn.Linear(1, 1)
            self.rna_fm_dim = 640
            self.rna_fm_reduction = nn.Linear(640 + C_M, C_M)

    class _Rho(nn.Module):
        def __init__(self):
            super().__init__()
            self.msa_embedder = TestLanguageModelSwap._Embedder()

    def test_swap_resizes_the_reduction_and_reports_it(self):
        from rnareact.model.language_model import swap_language_model

        model = self._Rho()
        report = swap_language_model(model, self._Rinalmo())
        assert report.embed_dim == 1280 and report.previous_dim == 640
        assert len(report.reinitialised) == 1
        assert "rna_fm_reduction" in report.reinitialised[0]
        assert report.confounded_with_pretrained()
        assert model.msa_embedder.rna_fm_reduction.in_features == 1280 + C_M

    def test_the_language_model_columns_start_at_zero(self):
        """Default-initialising the resized projection fed random 1408 -> 256
        output into a pretrained trunk: the loss sat at chance, gradient norms
        reached 1e12, and the run went non-finite by step 20."""
        from rnareact.model.language_model import swap_language_model

        model = self._Rho()
        swap_language_model(model, self._Rinalmo())
        weight = model.msa_embedder.rna_fm_reduction.weight
        assert torch.count_nonzero(weight[:, :1280]) == 0, (
            "the language-model columns must start at zero"
        )

    def test_the_msa_columns_and_bias_are_carried_over(self):
        from rnareact.model.language_model import swap_language_model

        model = self._Rho()
        before = model.msa_embedder.rna_fm_reduction
        kept_weight = before.weight[:, 640:].clone()
        kept_bias = before.bias.clone()
        swap_language_model(model, self._Rinalmo())
        after = model.msa_embedder.rna_fm_reduction
        assert torch.equal(after.weight[:, 1280:], kept_weight)
        assert torch.equal(after.bias, kept_bias)

    def test_the_language_model_cannot_change_the_output_at_init(self):
        """The whole point of the zero columns: at step 0 this arm is
        pretrained RhoFold+ with its language model contributing nothing."""
        from rnareact.model.language_model import swap_language_model

        model = self._Rho()
        swap_language_model(model, self._Rinalmo())
        reduction = model.msa_embedder.rna_fm_reduction
        msa = torch.randn(1, 7, C_M)
        a = torch.cat([torch.randn(1, 7, 1280), msa], dim=-1)
        b = torch.cat([torch.randn(1, 7, 1280) * 50, msa], dim=-1)
        with torch.no_grad():
            assert torch.allclose(reduction(a), reduction(b), atol=1e-6)

    def test_same_dim_swap_is_not_confounded(self):
        """A 640-dim variant keeps the pretrained projection."""
        from rnareact.model.language_model import swap_language_model

        model = self._Rho()
        report = swap_language_model(model, self._Rinalmo(640), variant="mega")
        assert report.reinitialised == ()
        assert not report.confounded_with_pretrained()
        assert model.msa_embedder.rna_fm_reduction.in_features == 640 + C_M

    def test_adapter_answers_the_call_rhofold_makes(self):
        from rnareact.model.language_model import swap_language_model

        model = self._Rho()
        swap_language_model(model, self._Rinalmo())
        out = model.msa_embedder.rna_fm(
            torch.zeros(1, 9, dtype=torch.long),
            need_head_weights=False,
            repr_layers=[12],
            return_contacts=False,
        )
        assert out["representations"][12].shape == (1, 9, 1280)

    def test_rinalmo_is_frozen_by_default(self):
        from rnareact.model.language_model import swap_language_model

        model = self._Rho()
        swap_language_model(model, self._Rinalmo())
        assert not any(p.requires_grad for p in model.msa_embedder.rna_fm.parameters())

    def test_unknown_variant_raises(self):
        from rnareact.model.language_model import swap_language_model

        with pytest.raises(ValueError, match="unknown RiNALMo variant"):
            swap_language_model(self._Rho(), self._Rinalmo(), variant="enormous")

    def test_model_without_a_language_model_slot_raises(self):
        from rnareact.model.language_model import swap_language_model

        model = self._Rho()
        model.msa_embedder.rna_fm = None
        with pytest.raises(ValueError, match="rna_fm disabled"):
            swap_language_model(model, self._Rinalmo())


class TestFlashAttnStub:
    """RiNALMo imports flash_attn unconditionally but uses it only when
    use_flash_attn is True. These tests pin the stub's contract; the real
    import chain is exercised in tests/test_smoke.py."""

    def setup_method(self):
        import sys
        self._saved = {k: v for k, v in sys.modules.items() if k.startswith("flash_attn")}
        for key in list(sys.modules):
            if key.startswith("flash_attn"):
                del sys.modules[key]

    def teardown_method(self):
        import sys
        for key in list(sys.modules):
            if key.startswith("flash_attn"):
                del sys.modules[key]
        sys.modules.update(self._saved)

    def test_stub_satisfies_every_import_rinalmo_makes(self):
        from rnareact.model.language_model import install_flash_attn_stub

        install_flash_attn_stub(force=True)
        from flash_attn import flash_attn_qkvpacked_func, flash_attn_varlen_qkvpacked_func
        from flash_attn.bert_padding import pad_input, unpad_input
        from flash_attn.layers.rotary import RotaryEmbedding

        assert all(callable(f) for f in (
            flash_attn_qkvpacked_func, flash_attn_varlen_qkvpacked_func,
            pad_input, unpad_input, RotaryEmbedding,
        ))

    def test_stub_raises_rather_than_silently_misbehaving(self):
        from rnareact.model.language_model import install_flash_attn_stub

        install_flash_attn_stub(force=True)
        import flash_attn
        from flash_attn.layers.rotary import RotaryEmbedding

        with pytest.raises(RuntimeError, match="flash-attn is not installed"):
            flash_attn.flash_attn_qkvpacked_func(None)
        with pytest.raises(RuntimeError, match="flash-attn is not installed"):
            RotaryEmbedding(dim=8)

    def test_stub_is_not_mistaken_for_the_real_package(self):
        """The bug this pins: once stubbed, flash_attn is importable, so an
        importability check reports the real package as present and re-enables
        the flash path on a box that cannot build it."""
        from rnareact.model.language_model import (
            flash_attn_is_real,
            install_flash_attn_stub,
        )

        assert install_flash_attn_stub(force=True) is True
        assert flash_attn_is_real() is False
        assert install_flash_attn_stub() is True  # idempotent, still stubbed

    def test_stub_defers_to_a_real_installation(self):
        import sys

        from rnareact.model.language_model import (
            flash_attn_is_real,
            install_flash_attn_stub,
        )

        sys.modules["flash_attn"] = types.ModuleType("flash_attn")  # pretend it is real
        assert flash_attn_is_real() is True
        assert install_flash_attn_stub() is False


class TestFlashStateDictConversion:
    """The released RiNALMo checkpoint is in the flash-attention layout.

    Loaded into the non-flash model without conversion, strict=False leaves
    every attention layer randomly initialised while the model still runs.
    """

    def _flash_style(self, native):
        """Invert the mapping to synthesise a flash-layout state dict."""
        import collections
        import re

        flash, blocks = {}, collections.defaultdict(dict)
        pattern = re.compile(
            r"(transformer\.blocks\.\d+)\.mh_attn\.mh_attn\."
            r"(to_q|to_k|to_v|out_proj)\.(weight|bias)$"
        )
        for key, value in native.items():
            match = pattern.match(key)
            if match:
                blocks[(match.group(1), match.group(3))][match.group(2)] = value
            else:
                flash[key] = value
        for (prefix, param), parts in blocks.items():
            if "to_q" in parts:
                flash[f"{prefix}.mh_attn.Wqkv.{param}"] = torch.cat(
                    [parts["to_q"], parts["to_k"], parts["to_v"]], dim=0
                )
            if "out_proj" in parts:
                flash[f"{prefix}.mh_attn.out_proj.{param}"] = parts["out_proj"]
        return flash

    def test_fused_qkv_splits_back_to_the_original_tensors(self):
        from rnareact.model.language_model import convert_flash_state_dict

        torch.manual_seed(0)
        q, k, v = (torch.randn(8, 8) for _ in range(3))
        flash = {"transformer.blocks.0.mh_attn.Wqkv.weight": torch.cat([q, k, v], dim=0)}
        out, n = convert_flash_state_dict(flash)
        assert n == 1
        base = "transformer.blocks.0.mh_attn.mh_attn"
        assert torch.equal(out[f"{base}.to_q.weight"], q)
        assert torch.equal(out[f"{base}.to_k.weight"], k)
        assert torch.equal(out[f"{base}.to_v.weight"], v)

    def test_out_proj_is_renested(self):
        from rnareact.model.language_model import convert_flash_state_dict

        w = torch.randn(4, 4)
        out, _ = convert_flash_state_dict(
            {"transformer.blocks.3.mh_attn.out_proj.weight": w}
        )
        assert torch.equal(
            out["transformer.blocks.3.mh_attn.mh_attn.out_proj.weight"], w
        )

    def test_derived_rope_buffers_are_dropped(self):
        """Both implementations rebuild inv_freq; carrying it over would show
        up as an unexpected key."""
        from rnareact.model.language_model import convert_flash_state_dict

        out, _ = convert_flash_state_dict(
            {"transformer.blocks.0.mh_attn.rotary_emb.inv_freq": torch.ones(4)}
        )
        assert out == {}

    def test_non_fused_tensor_is_rejected(self):
        from rnareact.model.language_model import convert_flash_state_dict

        with pytest.raises(ValueError, match="not a fused qkv tensor"):
            convert_flash_state_dict(
                {"transformer.blocks.0.mh_attn.Wqkv.weight": torch.randn(7, 4)}
            )

    def test_already_standard_state_dict_passes_through(self):
        from rnareact.model.language_model import convert_flash_state_dict

        native = {"transformer.blocks.0.mh_attn.mh_attn.to_q.weight": torch.randn(4, 4)}
        out, n = convert_flash_state_dict(native)
        assert n == 0 and out.keys() == native.keys()

    @pytest.mark.skipif(
        __import__("importlib").util.find_spec("rinalmo") is None,
        reason="rinalmo not installed",
    )
    def test_round_trip_through_the_real_model(self):
        """Convert a flash-layout dict and load it strictly into the real model."""
        import importlib

        from rnareact.model.language_model import (
            convert_flash_state_dict,
            install_flash_attn_stub,
        )

        install_flash_attn_stub()
        config_mod = importlib.import_module("rinalmo.config")
        model_mod = importlib.import_module("rinalmo.model.model")

        cfg = config_mod.model_config("micro")
        cfg.model.transformer.use_flash_attn = False
        net = model_mod.RiNALMo(cfg)
        native = net.state_dict()

        converted, n = convert_flash_state_dict(self._flash_style(native))
        assert n == cfg.model.transformer.num_blocks

        fresh = model_mod.RiNALMo(cfg)
        fresh.load_state_dict(converted, strict=False)
        assert all(torch.equal(native[k], fresh.state_dict()[k]) for k in native)
