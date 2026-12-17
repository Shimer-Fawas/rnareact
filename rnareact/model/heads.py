"""Auxiliary geometric heads: non-canonical interatomic distances and LW type.

RhoFold+ already predicts P-P, C4'-C4' and N-N distograms through its DistHead,
so the P-P distance that Deenalattha et al. regressed against reactivity is an
existing output. What these heads add is the other three atom pairs and an
explicit Leontis-Westhof family classifier, which is the quantity the CASP16
assessment reports as the field's weakest point.

Both heads read the pair representation (c_z = 128) and are symmetrised in the
same way as RhoFold+'s SSHead.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Atom pairs from the reactivity-distance analysis, in the order used by the
# training table. P-P duplicates RhoFold+'s own head and is kept so the two can
# be compared on identical targets.
ATOM_PAIRS: tuple[str, ...] = ("P-P", "O3'-C2'", "C2'-O3'", "O3'-OP2")

# Leontis-Westhof families, plus a no-pair class at index 0. Order is stored in
# checkpoints; append only.
LW_CLASSES: tuple[str, ...] = (
    "none", "cWW", "tWW", "cWH", "tWH", "cWS", "tWS",
    "cHH", "tHH", "cHS", "tHS", "cSS", "tSS",
)


class _PairFFN(nn.Module):
    def __init__(self, c_in: int, c_out: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c_in)
        self.proj = nn.Linear(c_in, c_in)
        self.fc1 = nn.Linear(c_in, c_in * 4)
        self.fc2 = nn.Linear(c_in * 4, c_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = self.proj(self.norm(z))
        z = 0.5 * (z + z.transpose(1, 2))
        return self.fc2(self.drop(F.relu(self.fc1(z))))


class AuxDistHead(nn.Module):
    """Per-atom-pair distograms over a configurable range.

    RhoFold+ bins 2-40 A in 40 bins, a 0.95 A bin width. The non-canonical
    distances here have standard deviations of 1.95-3.82 A, so that width would
    put most of the signal in two or three bins. Ranges are therefore per atom
    pair and must be set from the training data rather than guessed; the
    defaults below are placeholders that scripts/fit_bin_ranges.py overwrites.
    """

    def __init__(
        self,
        c_in: int = 128,
        atom_pairs: tuple[str, ...] = ATOM_PAIRS,
        no_bins: int = 36,
        bin_ranges: dict[str, tuple[float, float]] | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if no_bins < 2:
            raise ValueError("no_bins must be at least 2")
        self.atom_pairs = tuple(atom_pairs)
        self.no_bins = no_bins
        self.bin_ranges = dict(bin_ranges or {p: (2.0, 40.0) for p in self.atom_pairs})
        missing = set(self.atom_pairs) - set(self.bin_ranges)
        if missing:
            raise ValueError(f"no bin range for {sorted(missing)}")
        self.heads = nn.ModuleDict(
            {self._key(p): _PairFFN(c_in, no_bins, dropout) for p in self.atom_pairs}
        )

    @staticmethod
    def _key(atom_pair: str) -> str:
        return atom_pair.replace("'", "p").replace("-", "_")

    def bin_centers(self, atom_pair: str, *, device=None) -> torch.Tensor:
        lo, hi = self.bin_ranges[atom_pair]
        edges = torch.linspace(lo, hi, self.no_bins + 1, device=device)
        return 0.5 * (edges[:-1] + edges[1:])

    def bin_targets(self, atom_pair: str, distances: torch.Tensor) -> torch.Tensor:
        """Distances in Angstroms -> bin indices, clamped into range.

        Out-of-range distances land in the end bins rather than being dropped,
        so a pair whose distance exceeds the fitted range still trains the head
        toward 'far' instead of vanishing from the loss.
        """
        lo, hi = self.bin_ranges[atom_pair]
        width = (hi - lo) / self.no_bins
        idx = torch.floor((distances - lo) / width).long()
        return idx.clamp(0, self.no_bins - 1)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Pair representation [B, L, L, c_in] -> {atom pair: [B, bins, L, L]}."""
        return {
            p: self.heads[self._key(p)](z).permute(0, 3, 1, 2) for p in self.atom_pairs
        }


class LWTypeHead(nn.Module):
    """Leontis-Westhof family classifier over pairs."""

    def __init__(
        self,
        c_in: int = 128,
        classes: tuple[str, ...] = LW_CLASSES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.classes = tuple(classes)
        self.ffn = _PairFFN(c_in, len(self.classes), dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """[B, L, L, c_in] -> [B, n_classes, L, L]."""
        return self.ffn(z).permute(0, 3, 1, 2)


def masked_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Cross entropy over [B, C, L, L] logits where mask marks measured pairs.

    Returns a zero that carries gradient when nothing is measured, so a batch
    with no annotated pairs does not produce NaN and stop a long run.
    """
    if mask.dtype != torch.bool:
        mask = mask > 0
    loss = F.cross_entropy(logits, targets.clamp_min(0), reduction="none")
    denom = mask.sum()
    if denom == 0:
        return (loss * 0.0).sum()
    return (loss * mask).sum() / denom
