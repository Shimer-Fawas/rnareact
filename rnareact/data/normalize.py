"""Reactivity normalisation.

Raw chemical-mapping reactivities are not comparable between experiments: the
scale depends on probe concentration, reverse-transcriptase processivity and
read depth. Every downstream step in this project -- the regression targets,
the conditioning input, the 2D-prior baseline -- assumes a common scale, so
getting this wrong corrupts all of them silently and identically.

Two schemes, both standard:

* ``boxplot`` -- Hajdin et al. 2013. Discard high outliers, then divide by the
  mean of the top decile of what remains. This is what SHAPE pipelines use and
  what Deenalattha et al. 2026 applied to their DMS data.
* ``two_eight`` -- Low & Weeks. Divide by the mean of the 8% of values that sit
  just below the top 2%. Less aggressive on short constructs.

Both ignore ``nan`` (unmeasured positions) throughout and return ``nan`` in the
same places, so a normalised profile stays aligned with its sequence.
"""
from __future__ import annotations

import numpy as np

__all__ = ["boxplot_normalize", "two_eight_normalize", "normalization_factor"]


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def normalization_factor(
    reactivity: np.ndarray, *, scheme: str = "boxplot"
) -> float:
    """The divisor a scheme would apply, without applying it.

    Returned separately so a pipeline can record it per experiment; a factor
    that varies wildly across replicates is the first sign of a bad trace.
    """
    vals = _finite(np.asarray(reactivity, dtype=float))
    if vals.size == 0:
        return float("nan")

    if scheme == "boxplot":
        n = vals.size
        if n > 100:
            q1, q3 = np.percentile(vals, [25, 75])
            iqr = q3 - q1
            kept = vals[vals <= q3 + 1.5 * iqr]
        else:
            # Too few points for a stable IQR; drop the top 5% instead, which
            # is the convention for short constructs.
            n_drop = max(1, int(round(0.05 * n)))
            kept = np.sort(vals)[: n - n_drop]
        if kept.size == 0:
            return float("nan")
        n_top = max(1, int(round(0.10 * kept.size)))
        return float(np.mean(np.sort(kept)[-n_top:]))

    if scheme == "two_eight":
        n = vals.size
        ordered = np.sort(vals)[::-1]            # descending
        start = int(np.ceil(0.02 * n))           # skip the top 2%
        stop = int(np.ceil(0.10 * n))            # through the next 8%
        window = ordered[start:stop]
        if window.size == 0:
            window = ordered[: max(1, n // 10)]
        return float(np.mean(window))

    raise ValueError(f"unknown normalisation scheme: {scheme!r}")


def boxplot_normalize(reactivity: np.ndarray) -> np.ndarray:
    """Boxplot-normalise a reactivity profile, preserving ``nan`` positions."""
    arr = np.asarray(reactivity, dtype=float)
    factor = normalization_factor(arr, scheme="boxplot")
    if not np.isfinite(factor) or factor == 0:
        return np.full_like(arr, np.nan)
    return arr / factor


def two_eight_normalize(reactivity: np.ndarray) -> np.ndarray:
    """2-8% normalise a reactivity profile, preserving ``nan`` positions."""
    arr = np.asarray(reactivity, dtype=float)
    factor = normalization_factor(arr, scheme="two_eight")
    if not np.isfinite(factor) or factor == 0:
        return np.full_like(arr, np.nan)
    return arr / factor
