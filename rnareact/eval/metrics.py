"""Evaluation metrics for RNA 3D structure prediction.

The primary endpoint of this project is INF-nwc: interaction network fidelity
restricted to non-Watson-Crick base pairs. Bahai et al. 2024
(doi:10.1371/journal.pcbi.1012715) report a median INF-nwc at or near zero for
every deep-learning method on orphan RNAs, so it is the metric with headroom.

INF follows Parisien, Cruz, Westhof & Major (2009): INF = sqrt(PPV * STY).

Everything here works on plain Python sets and numpy arrays so it can be
unit-tested without a structure file.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "BasePair",
    "inf",
    "inf_by_class",
    "lddt",
    "lw_type_recovery",
    "tm_score",
    "WC_LW",
    "CIS_WW_LW",
    "ANY_CIS_WW",
    "is_canonical",
]

# Leontis-Westhof vocabulary, in two deliberately separate groups.
#
# CIS_WW_LW is the GEOMETRIC family: a cis Watson-Crick/Watson-Crick pair,
# whatever its bases. DSSR writes "cWW" for an A-G cis-WW pair exactly as it
# does for a C-G one, and barnaba writes "WWc". The family alone therefore says
# nothing about whether the pair is canonical -- the bases decide.
CIS_WW_LW = frozenset({"cWW", "cww", "WWc", "WW"})

# WC_LW and WOBBLE_LW are labels that ASSERT canonicality on top of the family.
# Barnaba promotes a cis-WW pair to "WCc" only for A-U with more than one
# heavy-atom H-bond or C-G with more than two, and to "GUc" only for G-U with
# more than one. A real C-G showing two contacts stays "WWc".
#
# Treating the family as non-canonical is what inflated a 2081-structure count:
# 6,970 of 10,849 "WWc" pairs were A-U, C-G or G-U, so 27% of the apparent
# non-canonical population was canonical pairs demoted by a threshold.
WC_LW = frozenset({"WCc", "WC"})
WOBBLE_LW = frozenset({"GUc", "GU", "wobble"})

#: Every label whose geometry is cis-WW, asserted or not.
ANY_CIS_WW = CIS_WW_LW | WC_LW | WOBBLE_LW

#: Base-pair identities counted as canonical when the geometry is cis-WW.
CANONICAL_BASES = frozenset({("A", "U"), ("U", "A"), ("G", "C"), ("C", "G")})
WOBBLE_BASES = frozenset({("G", "U"), ("U", "G")})


@dataclass(frozen=True, order=True)
class BasePair:
    """One annotated base-pair interaction.

    ``i`` and ``j`` are residue keys, normalised so that ``i < j``. They may be
    integers (0-based residue index) or ``(chain, resseq)`` tuples; they only
    need to be hashable and comparable, and to mean the same thing in the
    reference and the model.

    ``lw`` is the Leontis-Westhof family string. ``bases`` is the two
    one-letter base identities in the same order as ``(i, j)``; it is optional
    and only used to tell canonical pairs from other cis-WW pairs.
    """

    i: object
    j: object
    lw: str = ""
    bases: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        if self.i > self.j:  # type: ignore[operator]
            lo, hi = self.j, self.i
            object.__setattr__(self, "i", lo)
            object.__setattr__(self, "j", hi)
            if self.bases is not None:
                object.__setattr__(self, "bases", (self.bases[1], self.bases[0]))

    @property
    def key(self) -> tuple:
        """Identity of the interaction, ignoring its geometric family."""
        return (self.i, self.j)


def is_canonical(pair: BasePair, *, wobble_is_canonical: bool = True) -> bool:
    """True for a Watson-Crick (and by default wobble) pair.

    Canonical means cis-WW geometry *and* complementary bases, which is the
    Leontis-Westhof definition. The annotation label alone is not enough: a
    bare family label such as ``cWW`` or ``WWc`` covers A-G and A-A pairs as
    readily as C-G ones.

    When ``bases`` is unknown:

    * ``WCc``/``GUc`` already assert canonicality, so they answer directly.
    * A bare cis-WW label does not, and guessing either way silently
      miscounts the INF-nwc population, so it raises instead.
    """
    lw = pair.lw
    if pair.bases is None:
        if lw in WC_LW:
            return True
        if lw in WOBBLE_LW:
            return wobble_is_canonical
        if lw in CIS_WW_LW:
            raise ValueError(
                f"cannot classify {lw!r} without bases: the cis-WW family "
                f"covers both canonical and non-canonical pairs. Supply "
                f"BasePair(bases=...)."
            )
        return False

    bases = (pair.bases[0].upper(), pair.bases[1].upper())
    if lw not in ANY_CIS_WW:
        return False
    if bases in CANONICAL_BASES:
        return True
    if wobble_is_canonical and bases in WOBBLE_BASES:
        return True
    return False


def _as_keyset(pairs: Iterable[BasePair]) -> set[tuple]:
    return {p.key for p in pairs}


def inf(reference: Iterable[BasePair], model: Iterable[BasePair]) -> float:
    """Interaction network fidelity over the given interaction sets.

    Returns ``nan`` when the reference and the model both contain no
    interactions: the metric is undefined there, and returning 0.0 would
    silently penalise a correct prediction of "no pairs of this class", while
    returning 1.0 would reward a model that predicts nothing at all.
    """
    ref = _as_keyset(reference)
    mod = _as_keyset(model)
    if not ref and not mod:
        return float("nan")
    tp = len(ref & mod)
    fp = len(mod - ref)
    fn = len(ref - mod)
    if tp == 0:
        return 0.0
    ppv = tp / (tp + fp)
    sty = tp / (tp + fn)
    return math.sqrt(ppv * sty)


def inf_by_class(
    reference: Iterable[BasePair],
    model: Iterable[BasePair],
    *,
    wobble_is_canonical: bool = True,
) -> dict[str, float]:
    """INF split into all / Watson-Crick / non-Watson-Crick interactions.

    ``inf_nwc`` is this project's primary endpoint.
    """
    ref = list(reference)
    mod = list(model)
    kw = {"wobble_is_canonical": wobble_is_canonical}
    ref_wc = [p for p in ref if is_canonical(p, **kw)]
    mod_wc = [p for p in mod if is_canonical(p, **kw)]
    ref_nwc = [p for p in ref if not is_canonical(p, **kw)]
    mod_nwc = [p for p in mod if not is_canonical(p, **kw)]
    return {
        "inf_all": inf(ref, mod),
        "inf_wc": inf(ref_wc, mod_wc),
        "inf_nwc": inf(ref_nwc, mod_nwc),
        "n_ref_wc": len(ref_wc),
        "n_ref_nwc": len(ref_nwc),
        "n_model_wc": len(mod_wc),
        "n_model_nwc": len(mod_nwc),
    }


def lw_type_recovery(
    reference: Iterable[BasePair],
    model: Iterable[BasePair],
    *,
    only_non_canonical: bool = False,
) -> dict[str, float]:
    """Fraction of reference pairs the model both finds and types correctly.

    Deenalattha et al. 2026 report exactly this quantity (they call it native
    Leontis-Westhof type recovery) and raise it from 31.3% to 42.2% with one
    reactivity-derived distance constraint, so it is directly comparable.

    ``found`` is the fraction of reference pairs present in the model at all;
    ``typed`` is the fraction present *and* carrying the same LW family.
    """
    ref = list(reference)
    if only_non_canonical:
        ref = [p for p in ref if not is_canonical(p)]
    if not ref:
        return {"found": float("nan"), "typed": float("nan"), "n_ref": 0}
    by_key = {p.key: p for p in model}
    found = sum(1 for p in ref if p.key in by_key)
    typed = sum(
        1
        for p in ref
        if p.key in by_key and _same_family(by_key[p.key].lw, p.lw)
    )
    return {"found": found / len(ref), "typed": typed / len(ref), "n_ref": len(ref)}


def _same_family(a: str, b: str) -> bool:
    """Compare two LW strings across the Barnaba and DSSR vocabularies."""
    if a == b:
        return True
    canon = lambda s: "cWW" if s in WC_LW or s in WOBBLE_LW else s  # noqa: E731
    return canon(a) == canon(b)


def lddt(
    ref_coords: np.ndarray,
    model_coords: np.ndarray,
    *,
    residue_index: Sequence[int] | None = None,
    inclusion_radius: float = 15.0,
    thresholds: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    exclude_same_residue: bool = True,
) -> float:
    """Local distance difference test, superposition-free.

    ``ref_coords`` and ``model_coords`` are ``(n_atoms, 3)`` arrays in the same
    atom order. ``residue_index`` gives each atom's residue, used to drop
    intra-residue pairs, which are fixed by covalent geometry and would inflate
    the score.
    """
    ref_coords = np.asarray(ref_coords, dtype=float)
    model_coords = np.asarray(model_coords, dtype=float)
    if ref_coords.shape != model_coords.shape:
        raise ValueError(
            f"coordinate shape mismatch: {ref_coords.shape} vs {model_coords.shape}"
        )
    n = ref_coords.shape[0]
    if n < 2:
        return float("nan")

    d_ref = np.linalg.norm(ref_coords[:, None, :] - ref_coords[None, :, :], axis=-1)
    d_mod = np.linalg.norm(model_coords[:, None, :] - model_coords[None, :, :], axis=-1)

    mask = (d_ref < inclusion_radius) & ~np.eye(n, dtype=bool)
    if exclude_same_residue:
        if residue_index is None:
            raise ValueError("residue_index is required when exclude_same_residue=True")
        ri = np.asarray(residue_index)
        mask &= ri[:, None] != ri[None, :]
    if not mask.any():
        return float("nan")

    diff = np.abs(d_ref[mask] - d_mod[mask])
    return float(np.mean([(diff < t).mean() for t in thresholds]))


def tm_score(
    ref_pdb: str | Path,
    model_pdb: str | Path,
    *,
    usalign: str | Path | None = None,
) -> float:
    """TM-score of a model against a reference, via USalign in RNA mode.

    USalign normalises by the reference length when given ``-TMscore 0`` with
    ``-mol RNA``; we read the value normalised by chain 2 (the reference).
    Raises ``FileNotFoundError`` with the build command when the binary is
    absent, rather than returning a silently wrong number.
    """
    exe = str(usalign) if usalign else shutil.which("USalign")
    if exe is None:
        raise FileNotFoundError(
            "USalign not found. Build it with:\n"
            "  git clone https://github.com/pylelab/USalign third_party/USalign\n"
            "  make -C third_party/USalign USalign\n"
            "then pass usalign=<path> or put it on PATH."
        )
    out = subprocess.run(
        [exe, str(model_pdb), str(ref_pdb), "-mol", "RNA"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    # USalign prints two TM-score lines; the second is normalised by Structure_2,
    # which is the reference here.
    values = [
        float(line.split("=")[1].split()[0])
        for line in out.splitlines()
        if line.startswith("TM-score=")
    ]
    if len(values) < 2:
        raise RuntimeError(f"could not parse USalign output:\n{out}")
    return values[1]
