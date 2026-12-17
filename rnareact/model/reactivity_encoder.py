"""Encode a per-nucleotide chemical-probing profile into single and pair features.

The encoder is deliberately small. The supervised structure set that can carry
reactivity is nine distinct molecules (see eval/leakage.py), so capacity here
buys overfitting rather than accuracy. Pretraining on a large probing corpus
such as Ribonanza is what makes the single-track weights worth anything; the
pair track is learned during fine-tuning.

Shapes follow RhoFold+: c_m = 256 for the MSA/single track, c_z = 128 for the
pair track.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

# Probe vocabulary. Order is fixed and stored in checkpoints; append only.
PROBES: tuple[str, ...] = ("shape", "1m7", "dms", "bzcn", "nmia", "2a3", "cmct", "unknown")
PROBE_INDEX: dict[str, int] = {p: i for i, p in enumerate(PROBES)}


def probe_ids(names, *, device=None) -> torch.Tensor:
    """Map probe names to indices, unknown probes to the 'unknown' slot."""
    unknown = PROBE_INDEX["unknown"]
    return torch.tensor(
        [PROBE_INDEX.get(str(n).strip().lower(), unknown) for n in names],
        dtype=torch.long,
        device=device,
    )


@dataclass
class ReactivityEncoderConfig:
    c_m: int = 256
    c_z: int = 128
    c_hidden: int = 64
    n_probes: int = len(PROBES)
    kernel_sizes: tuple[int, ...] = (3, 5, 9)
    n_blocks: int = 4
    dropout: float = 0.1
    # Reactivity is clipped before encoding. Normalised SHAPE sits in roughly
    # [0, 2]; values above this are real but uninformative about geometry, and
    # unclipped outliers dominate the first conv layer.
    clip: float = 4.0

    def __post_init__(self) -> None:
        if self.c_hidden <= 0 or self.n_blocks <= 0:
            raise ValueError("c_hidden and n_blocks must be positive")
        if any(k % 2 == 0 for k in self.kernel_sizes):
            raise ValueError("kernel sizes must be odd so padding keeps length")


class _DilatedBlock(nn.Module):
    """Residual multi-scale 1D block. Dilation widens the receptive field so a
    nucleotide's context reaches across a helix turn without pooling."""

    def __init__(self, c: int, kernel_sizes, dilation: int, dropout: float) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv1d(c, c, k, padding=dilation * (k - 1) // 2, dilation=dilation)
            for k in kernel_sizes
        )
        self.mix = nn.Conv1d(c * len(kernel_sizes), c, 1)
        self.norm = nn.LayerNorm(c)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, c, L]
        h = torch.cat([conv(x) for conv in self.convs], dim=1)
        h = self.mix(h)
        h = self.drop(F.gelu(h))
        h = self.norm((x + h).transpose(1, 2)).transpose(1, 2)
        return h


class ReactivityEncoder(nn.Module):
    """Profile -> (single update [B, L, c_m], pair update [B, L, L, c_z]).

    Both output projections are zero-initialised, so a freshly constructed
    encoder contributes exactly zero to the host network. Fine-tuning from
    pretrained RhoFold+ weights therefore starts from the pretrained model's
    own predictions rather than from a perturbed version of them, which is what
    makes arm A and arm D comparable at step 0.
    """

    def __init__(self, config: ReactivityEncoderConfig | None = None) -> None:
        super().__init__()
        cfg = config or ReactivityEncoderConfig()
        self.config = cfg

        # Per-nucleotide inputs: value, log1p(value), measured mask, error if given.
        self.in_proj = nn.Conv1d(4, cfg.c_hidden, 1)
        self.probe_emb = nn.Embedding(cfg.n_probes, cfg.c_hidden)
        self.blocks = nn.ModuleList(
            _DilatedBlock(cfg.c_hidden, cfg.kernel_sizes, 2**i, cfg.dropout)
            for i in range(cfg.n_blocks)
        )

        self.single_out = nn.Linear(cfg.c_hidden, cfg.c_m)
        # Pair input is [h_i, h_j, |h_i - h_j|, h_i * h_j].
        self.pair_in = nn.Linear(4 * cfg.c_hidden, cfg.c_hidden)
        self.pair_out = nn.Linear(cfg.c_hidden, cfg.c_z)

        for layer in (self.single_out, self.pair_out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode(
        self,
        reactivity: torch.Tensor,
        mask: torch.Tensor | None = None,
        error: torch.Tensor | None = None,
        probe: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the shared hidden representation [B, L, c_hidden]."""
        if reactivity.dim() != 2:
            raise ValueError(f"reactivity must be [B, L], got {tuple(reactivity.shape)}")
        b, length = reactivity.shape
        cfg = self.config

        if mask is None:
            mask = torch.ones_like(reactivity)
        if error is None:
            error = torch.zeros_like(reactivity)
        if mask.shape != reactivity.shape or error.shape != reactivity.shape:
            raise ValueError("mask and error must match reactivity shape")

        # Unmeasured positions must not leak a value. RMDB traces carry NaN for
        # the 5' and 3' primer-binding regions on most entries.
        value = torch.nan_to_num(reactivity, nan=0.0) * mask
        value = value.clamp(-cfg.clip, cfg.clip)
        err = torch.nan_to_num(error, nan=0.0).clamp(-cfg.clip, cfg.clip) * mask

        feats = torch.stack([value, torch.log1p(value.clamp_min(0.0)), mask, err], dim=1)
        h = self.in_proj(feats)

        if probe is not None:
            if probe.shape != (b,):
                raise ValueError(f"probe must be [B], got {tuple(probe.shape)}")
            h = h + self.probe_emb(probe).unsqueeze(-1)

        for block in self.blocks:
            h = block(h)
        return h.transpose(1, 2)  # [B, L, c_hidden]

    def pair_update(self, h: torch.Tensor) -> torch.Tensor:
        """Outer features from the hidden representation -> [B, L, L, c_z]."""
        hi = h.unsqueeze(2).expand(-1, -1, h.shape[1], -1)
        hj = h.unsqueeze(1).expand(-1, h.shape[1], -1, -1)
        feats = torch.cat([hi, hj, (hi - hj).abs(), hi * hj], dim=-1)
        z = F.gelu(self.pair_in(feats))
        z = self.pair_out(z)
        # The pair track is symmetric in RhoFold+; an asymmetric bias would be
        # averaged away by the triangular updates anyway.
        return 0.5 * (z + z.transpose(1, 2))

    def forward(
        self,
        reactivity: torch.Tensor,
        mask: torch.Tensor | None = None,
        error: torch.Tensor | None = None,
        probe: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(reactivity, mask=mask, error=error, probe=probe)
        return self.single_out(h), self.pair_update(h)
