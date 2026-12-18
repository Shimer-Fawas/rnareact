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

C_Z, LENGTH, RECYCLES = 128, 12, 3
RANGES = {"P-P": (8.0, 24.0), "O3'-C2'": (2.0, 12.0),
          "C2'-O3'": (2.0, 12.0), "O3'-OP2": (2.0, 16.0)}


class StubE2Eformer(nn.Module):
    """Returns (msa, pair, single), as E2EformerStack does."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(C_Z, C_Z)

    def forward(self, m=None, z=None, **kwargs):
        return m, self.proj(z), z.mean(dim=2)


class StubRhoFold(nn.Module):
    def __init__(self, recycles=RECYCLES):
        super().__init__()
        self.e2eformer = StubE2Eformer()
        self.embed = nn.Embedding(5, C_Z)
        self.recycles = recycles

    def forward(self, tokens, fm_tokens=None, seq=None, **kwargs):
        length = tokens.shape[-1]
        single = self.embed(tokens[:, 0] if tokens.dim() == 3 else tokens)
        z = single.unsqueeze(2) + single.unsqueeze(1)
        outputs = []
        for _ in range(self.recycles):
            _, z, _ = self.e2eformer(m=single.unsqueeze(1), z=z)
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
        bare.msa_embedder = nn.Identity()  # the wrapper requires this attribute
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
                                arm={"reactivity": False}, precision="fp32")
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
        bare.msa_embedder = nn.Identity()
        model = ReactivityConditionedRhoFold(bare, require_reactivity=True)
        heads = make_heads()
        batch = make_batch()
        opt = torch.optim.Adam(
            [p for p in list(model.parameters()) + list(heads.parameters())
             if p.requires_grad], lr=1e-3,
        )
        logged = train_step(model, heads, batch, opt,
                            arm={"reactivity": "learned"}, precision="fp32")
        assert logged["total"] >= 0 and logged["recycles"] == RECYCLES
