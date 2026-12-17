"""The summary's vectorised classification must agree with the endpoint's.

Two implementations of "canonical" is how a 27% miscount survives a review:
the summary says one thing, INF-nwc computes another. This pins them together.
"""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from rnareact.eval.metrics import BasePair, is_canonical

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_pairs.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("summarize_pairs", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FAMILIES = ["WCc", "GUc", "WWc", "cWW", "WHt", "SHc", "HSc", "SSt",
            "HWc", "WSc", "HHt", "XXX", ""]
BASES = [("A", "U"), ("U", "A"), ("C", "G"), ("G", "C"), ("G", "U"), ("U", "G"),
         ("A", "G"), ("A", "C"), ("A", "A"), ("G", "G"), ("U", "U"),
         ("C", "U"), ("C", "C")]


def test_vectorised_classification_matches_is_canonical():
    mod = _load_script()
    rows = [{"lw": fam, "i_base": a, "j_base": b}
            for fam in FAMILIES for (a, b) in BASES]
    df = pd.DataFrame(rows)
    lw = df["lw"].astype(str)
    combo = (df["i_base"] + df["j_base"]).map(lambda t: "".join(sorted(t)))

    klass = mod.classify(lw, combo)

    for idx, row in df.iterrows():
        pair = BasePair(1, 10, lw=row["lw"], bases=(row["i_base"], row["j_base"]))
        expected = "canonical" if is_canonical(pair) else "non-canonical"
        if row["lw"] in {"XXX", ""}:
            expected = "unassigned"
        assert klass[idx] == expected, (
            f"{row['lw']} {row['i_base']}-{row['j_base']}: "
            f"summary says {klass[idx]}, metrics says {expected}"
        )


def test_demoted_canonicals_counted_as_canonical():
    """The specific population that was miscounted."""
    mod = _load_script()
    lw = pd.Series(["WWc"] * 4)
    combo = pd.Series(["CG", "AU", "GU", "AG"])
    klass = mod.classify(lw, combo)
    assert list(klass) == ["canonical", "canonical", "canonical", "non-canonical"]


def test_without_bases_only_asserting_labels_resolve():
    mod = _load_script()
    lw = pd.Series(["WCc", "GUc", "WWc", "WHt"])
    klass = mod.classify(lw, None)
    assert list(klass) == ["canonical", "canonical",
                           "non-canonical", "non-canonical"]
