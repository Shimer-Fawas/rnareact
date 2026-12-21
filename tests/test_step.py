"""Forward/loss tests against a stub that mimics RhoFold+'s structure.

The real contract -- E2EformerStack.forward returning (msa, pair, single) --
is checked against the installed package in tests/test_smoke.py.
"""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from rnareact.model.heads import ATOM_PAIRS, LW_CLASSES, AuxDistHead, LWTypeHead
from rnareact.train.step import (
    PairFeatureTap,
    compute_losses,
    find_e2eformer,
    train_step,
)

C_Z, C_M, LENGTH, RECYCLES = 128, 256, 12, 3
RANGES = {"P-P": (8.0, 24.0), "O3'-C2'": (2.0, 12.0),
          "C2'-O3'": (2.0, 12.0), "O3'-OP2": (2.0, 16.0)}


class StubE2Eformer(nn.Module):
    """Returns (msa, pair, single), as E2EformerStack does."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(C_Z, C_Z)

    def forward(self, m=None, z=None, msa_mask=None, pair_mask=None, **kwargs):
        return m, self.proj(z), z.mean(dim=2)


class StubEmbedder(nn.Module):
    """Mimics MSAEmbedder.forward(tokens, rna_fm_tokens, is_BKL).

    Returns (msa_fea [B, depth, L, C_M], pair_fea [B, L, L, C_Z]), which is the
    contract trunk_forward and the conditioner both rely on.
    """

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(5, C_Z)
        self.to_msa = nn.Linear(C_Z, C_M)

    def forward(self, tokens, rna_fm_tokens=None, is_BKL=True, **kwargs):
        single = self.embed(tokens[:, 0] if tokens.dim() == 3 else tokens)
        pair = single.unsqueeze(2) + single.unsqueeze(1)
        msa = self.to_msa(single).unsqueeze(1)
        return msa, pair


class StubRhoFold(nn.Module):
    def __init__(self, recycles=RECYCLES):
        super().__init__()
        self.msa_embedder = StubEmbedder()
        self.e2eformer = StubE2Eformer()
        self.recycles = recycles

    def forward(self, tokens, fm_tokens=None, seq=None, **kwargs):
        msa, z = self.msa_embedder.forward(tokens=tokens, rna_fm_tokens=fm_tokens)
        outputs = []
        for _ in range(self.recycles):
            _, z, _ = self.e2eformer(m=msa, z=z)
            outputs.append({"cords": z.mean()})
        return outputs


def make_heads():
    return nn.ModuleDict({
        "distance": AuxDistHead(c_in=C_Z, bin_ranges=RANGES, dropout=0.0),
        "lw": LWTypeHead(c_in=C_Z, dropout=0.0),
    })


def make_batch(length=LENGTH, measured=((1, 7), (2, 9))):
    torch.manual_seed(0)
    batch = {
        "tokens": torch.randint(0, 4, (1, 1, length)),
        "fm_tokens": torch.randint(0, 4, (1, length)),
        "sequence": "A" * length,
        "reactivity": torch.rand(1, length),
        "distance_targets": {},
        "distance_masks": {},
        "lw_labels": torch.zeros(1, length, length, dtype=torch.long),
        "lw_mask": torch.zeros(1, length, length),
    }
    for atom_pair in ATOM_PAIRS:
        batch["distance_targets"][atom_pair] = torch.zeros(
            1, length, length, dtype=torch.long
        )
        batch["distance_masks"][atom_pair] = torch.zeros(1, length, length)
    for i, j in measured:
        for atom_pair in ("P-P",):
            batch["distance_targets"][atom_pair][0, i, j] = 5
            batch["distance_targets"][atom_pair][0, j, i] = 5
            batch["distance_masks"][atom_pair][0, i, j] = 1
            batch["distance_masks"][atom_pair][0, j, i] = 1
        batch["lw_labels"][0, i, j] = batch["lw_labels"][0, j, i] = 1
        batch["lw_mask"][0, i, j] = batch["lw_mask"][0, j, i] = 1
    return batch


class TestTap:
    def test_captures_the_pair_tensor_once_per_recycle(self):
        model = StubRhoFold(recycles=RECYCLES)
        batch = make_batch()
        with PairFeatureTap(model.e2eformer) as tap:
            model(batch["tokens"], batch["fm_tokens"], batch["sequence"])
        assert tap.calls == RECYCLES
        assert tap.require().shape == (1, LENGTH, LENGTH, C_Z)

    def test_keeps_the_last_cycle(self):
        """The heads must train on the representation the coordinates came from."""
        model = StubRhoFold(recycles=2)
        batch = make_batch()
        seen = []
        with PairFeatureTap(model.e2eformer) as tap:
            original = tap._hook

            def record(module, inputs, output):
                original(module, inputs, output)
                seen.append(output[1].detach().clone())

            tap._handle.remove()
            tap._handle = model.e2eformer.register_forward_hook(record)
            model(batch["tokens"], batch["fm_tokens"], batch["sequence"])
        assert len(seen) == 2
        assert torch.equal(tap.require().detach(), seen[-1])

    def test_require_raises_when_the_hook_never_fired(self):
        """Otherwise the heads silently train on nothing."""
        model = StubRhoFold()
        with PairFeatureTap(model.e2eformer) as tap:
            pass
        with pytest.raises(RuntimeError, match="never fired"):
            tap.require()

    def test_hook_is_removed_on_exit(self):
        model = StubRhoFold()
        batch = make_batch()
        with PairFeatureTap(model.e2eformer) as tap:
            model(batch["tokens"], batch["fm_tokens"], batch["sequence"])
        before = tap.calls
        model(batch["tokens"], batch["fm_tokens"], batch["sequence"])
        assert tap.calls == before, "hook outlived the context"

    def test_unexpected_output_shape_raises(self):
        class Odd(nn.Module):
            def forward(self, **kwargs):
                return torch.zeros(1)

        odd = Odd()
        with PairFeatureTap(odd) as tap:
            with pytest.raises(RuntimeError, match="unexpected shape"):
                odd()


class TestFindE2Eformer:
    def test_finds_it_on_a_bare_model(self):
        model = StubRhoFold()
        assert find_e2eformer(model) is model.e2eformer

    def test_finds_it_through_the_conditioner(self):
        from rnareact.model.conditioning import ReactivityConditionedRhoFold

        bare = StubRhoFold()
        wrapped = ReactivityConditionedRhoFold(bare)
        assert find_e2eformer(wrapped) is bare.e2eformer

    def test_finds_it_through_ddp(self):
        model = StubRhoFold()

        class FakeDDP(nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

        assert find_e2eformer(FakeDDP(model)) is model.e2eformer

    def test_a_model_without_one_raises(self):
        with pytest.raises(TypeError, match="e2eformer"):
            find_e2eformer(nn.Linear(2, 2))


class TestLosses:
    def test_only_measured_pairs_contribute(self):
        heads = make_heads().eval()
        batch = make_batch()
        pair = torch.randn(1, LENGTH, LENGTH, C_Z)
        _, logged = compute_losses(pair, heads, batch)
        assert logged["dist/P-P"] > 0
        assert logged["dist/O3'-OP2"] == 0.0  # nothing measured for it
        assert logged["lw"] > 0

    def test_nothing_measured_gives_a_finite_zero(self):
        heads = make_heads().eval()
        batch = make_batch(measured=())
        total, logged = compute_losses(torch.randn(1, LENGTH, LENGTH, C_Z), heads, batch)
        assert torch.isfinite(total) and float(total) == 0.0

    def test_gradient_flows_to_the_pair_track(self):
        heads = make_heads()
        batch = make_batch()
        pair = torch.randn(1, LENGTH, LENGTH, C_Z, requires_grad=True)
        total, _ = compute_losses(pair, heads, batch)
        total.backward()
        assert torch.count_nonzero(pair.grad) > 0


class TestTrainStep:
    def test_a_step_runs_and_reduces_the_loss(self):
        torch.manual_seed(0)
        model, heads = StubRhoFold(), make_heads()
        batch = make_batch()
        params = [p for p in list(model.parameters()) + list(heads.parameters())
                  if p.requires_grad]
        opt = torch.optim.Adam(params, lr=1e-2)
        first = last = None
        for step in range(30):
            logged = train_step(model, heads, batch, opt,
                                arm={"reactivity": False}, precision="fp32",
                                forward_mode="full")
            if step == 0:
                first = logged["total"]
            last = logged["total"]
        assert logged["recycles"] == RECYCLES
        assert "grad_norm" in logged
        assert last < first * 0.8, f"did not learn: {first:.3f} -> {last:.3f}"

    def test_learned_arm_sets_reactivity_before_the_forward(self):
        """Without this the conditioner raises, because an arm that silently
        drops its conditioning is the control arm."""
        from rnareact.model.conditioning import ReactivityConditionedRhoFold

        bare = StubRhoFold()
        model = ReactivityConditionedRhoFold(bare, require_reactivity=True)
        heads = make_heads()
        batch = make_batch()
        batch["reactivity_mask"] = torch.ones_like(batch["reactivity"])
        opt = torch.optim.Adam(
            [p for p in list(model.parameters()) + list(heads.parameters())
             if p.requires_grad], lr=1e-3,
        )
        logged = train_step(model, heads, batch, opt,
                            arm={"reactivity": "learned"}, precision="fp32",
                            forward_mode="full")
        assert logged["total"] >= 0 and logged["recycles"] == RECYCLES

    def test_a_conditioning_arm_refuses_an_unmeasured_profile(self):
        """collate() emits a zero reactivity placeholder because no profile is
        joined into the loader. An arm that conditions on it would learn from a
        constant and score as a_baseline with extra parameters."""
        from rnareact.model.conditioning import ReactivityConditionedRhoFold

        model = ReactivityConditionedRhoFold(StubRhoFold(),
                                             require_reactivity=True)
        heads = make_heads()
        batch = make_batch()
        batch["reactivity_mask"] = torch.zeros_like(batch["reactivity"])
        opt = torch.optim.Adam(
            [p for p in list(model.parameters()) + list(heads.parameters())
             if p.requires_grad], lr=1e-3,
        )
        with pytest.raises(ValueError, match="no measured positions"):
            train_step(model, heads, batch, opt,
                       arm={"reactivity": "learned"}, precision="fp32",
                       forward_mode="full")

    def test_an_unimplemented_mode_is_refused_before_training(self):
        """b_2d_prior and c_tabulated are declared in ARMS but build_model
        implements no conditioning for them, so they would train as the
        baseline and report an identical result."""
        from rnareact.train import entry
        from tests.test_step import StubRhoFold as _Stub

        with pytest.raises(SystemExit, match="would train as the"):
            entry.build_model("b_2d_prior", rhofold_factory=_Stub,
                              rhofold_ckpt=None, rinalmo_loader=None,
                              rinalmo_ckpt=None, bin_ranges=None, device="cpu")


class TestTrunkForward:
    """The trunk path is the default: the auxiliary losses depend only on
    pair_fea, and a full forward exhausted 40 GB at L = 128, batch 1."""

    def test_returns_the_pair_representation(self):
        from rnareact.train.step import trunk_forward

        model = StubRhoFold()
        pair = trunk_forward(model, make_batch())
        assert pair.shape == (1, LENGTH, LENGTH, C_Z)

    def test_skips_the_recycles(self):
        """One pass, not ten: that is where the memory went."""
        model = StubRhoFold(recycles=10)
        calls = []
        handle = model.e2eformer.register_forward_hook(
            lambda m, i, o: calls.append(1)
        )
        from rnareact.train.step import trunk_forward

        trunk_forward(model, make_batch())
        handle.remove()
        assert len(calls) == 1

    def test_conditioning_still_applies(self):
        """The conditioner wraps msa_embedder, which the trunk path calls."""
        from rnareact.model.conditioning import ReactivityConditionedRhoFold
        from rnareact.train.step import trunk_forward

        bare = StubRhoFold()
        wrapped = ReactivityConditionedRhoFold(bare, require_reactivity=True)
        batch = make_batch()
        wrapped.set_reactivity(reactivity=batch["reactivity"])
        with torch.no_grad():
            wrapped.encoder.pair_out.weight.normal_(std=0.5)
        conditioned = trunk_forward(bare, batch)
        wrapped.set_reactivity(reactivity=torch.zeros_like(batch["reactivity"]))
        flat = trunk_forward(bare, batch)
        assert not torch.allclose(conditioned, flat, atol=1e-5)

    def test_trunk_step_trains(self):
        torch.manual_seed(0)
        model, heads = StubRhoFold(), make_heads()
        batch = make_batch()
        opt = torch.optim.Adam(
            [p for p in list(model.parameters()) + list(heads.parameters())
             if p.requires_grad], lr=1e-2,
        )
        first = last = None
        for step in range(30):
            logged = train_step(model, heads, batch, opt,
                                arm={"reactivity": False}, precision="fp32",
                                forward_mode="trunk")
            if step == 0:
                first = logged["total"]
            last = logged["total"]
        assert logged["recycles"] == 1
        assert last < first * 0.8, f"did not learn: {first:.3f} -> {last:.3f}"


class TestMoveBatch:
    """Regression: collate builds on CPU and only tokens/fm_tokens were moved,
    so the targets reached cross_entropy on CPU and it refused."""

    class Tracker:
        """Stands in for a tensor and records that .to() was called on it."""

        def __init__(self):
            self.moved_to = None

        def to(self, device):
            self.moved_to = device
            return self

    def test_every_nested_tensor_is_moved(self, monkeypatch):
        import rnareact.train.step as step_mod

        trackers = {
            "tokens": self.Tracker(),
            "fm_tokens": self.Tracker(),
            "reactivity": self.Tracker(),
            "lw_labels": self.Tracker(),
            "lw_mask": self.Tracker(),
        }
        nested = {p: self.Tracker() for p in ("P_P", "O3p_C2p")}
        masks = {p: self.Tracker() for p in ("P_P", "O3p_C2p")}
        batch = {**trackers, "distance_targets": nested, "distance_masks": masks,
                 "source": "1ABC", "sequence": "ACGU", "length": 4}

        monkeypatch.setattr(step_mod.torch, "is_tensor",
                            lambda v: isinstance(v, TestMoveBatch.Tracker))
        moved = step_mod.move_batch(batch, "cuda:0")

        for name, tracker in trackers.items():
            assert tracker.moved_to == "cuda:0", f"{name} was left behind"
        for name, tracker in {**nested, **masks}.items():
            assert tracker.moved_to == "cuda:0", f"nested {name} was left behind"
        assert moved["source"] == "1ABC" and moved["length"] == 4

    def test_real_batch_round_trips_on_cpu(self):
        from rnareact.train.step import move_batch

        batch = make_batch()
        moved = move_batch(batch, "cpu")
        assert moved["tokens"].device.type == "cpu"
        for name, tensor in moved["distance_targets"].items():
            assert tensor.device.type == "cpu", name
        assert moved["sequence"] == batch["sequence"]

    def test_losses_see_one_device(self):
        """The whole point: logits and targets must agree."""
        from rnareact.train.step import compute_losses, move_batch

        heads = make_heads().eval()
        batch = move_batch(make_batch(), "cpu")
        pair = torch.randn(1, LENGTH, LENGTH, C_Z)
        total, _ = compute_losses(pair, heads, batch)
        assert torch.isfinite(total)
