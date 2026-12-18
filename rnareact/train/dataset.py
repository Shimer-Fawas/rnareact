"""Turn the pair annotation into per-structure training targets.

Inputs are the tables the pipeline already produces:

  chains parquet   source, chain, sequence, resseq      (one row per chain)
  pairs parquet    source, chain, i_resseq, j_resseq, lw, and a column per
                   atom-pair distance (P_P, C1p_C1p, ...)
  splits parquet   source, family, part, fold, weight

The pair table stores author residue numbers, which are not sequence indices:
they start anywhere, skip, and carry insertion codes. The chains table's
resseq column gives the author number of each position in order, so the two are
joined through that rather than by assuming i_resseq - 1 is the index. Getting
this wrong shifts every target by a constant and still trains, which is the
same silent failure the reactivity-transfer register check exists to catch.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

# RhoFold's RNAAlphabet order is not public API, so tokens are produced here and
# the smoke test checks them against the real alphabet on the GPU box.
RNA_TOKENS: tuple[str, ...] = ("A", "C", "G", "U", "N")
TOKEN_INDEX: dict[str, int] = {t: i for i, t in enumerate(RNA_TOKENS)}
UNKNOWN_TOKEN = TOKEN_INDEX["N"]

REQUIRED_CHAIN_COLUMNS = ("source", "chain", "sequence")
REQUIRED_PAIR_COLUMNS = ("source", "chain", "i_resseq", "j_resseq")


class SchemaError(ValueError):
    """Raised with the missing column names rather than a KeyError deep in a loop."""


def _require(frame, columns, what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise SchemaError(
            f"{what} is missing {missing}; found {sorted(frame.columns)}"
        )


def tokenize(sequence: str) -> np.ndarray:
    """RNA sequence -> token indices. T is read as U; anything else is N."""
    upper = sequence.upper().replace("T", "U")
    return np.array([TOKEN_INDEX.get(c, UNKNOWN_TOKEN) for c in upper], dtype=np.int64)


def parse_resseq(value, length: int) -> dict[int, int]:
    """Map author residue number -> 0-based sequence index.

    The chains table stores resseq as a delimited string of author numbers in
    sequence order. When it is absent or empty the chain is assumed to be
    numbered 1..length, which is true for most single-chain entries but not for
    crystal constructs, so an explicit resseq always wins.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        text = ""
    else:
        text = str(value).strip()
    if not text:
        return {n + 1: n for n in range(length)}

    numbers: list[int] = []
    for token in text.replace(";", ",").replace(" ", ",").split(","):
        token = token.strip()
        if not token:
            continue
        # Insertion codes ("20A") are stripped, because the pair table keys on
        # the numeric part. That makes 20 and 20A collide; the first occurrence
        # wins below, so a pair keyed on 20 maps to the first residue numbered
        # 20 rather than to whichever happened to be written last.
        digits = "".join(ch for ch in token if ch.isdigit() or ch == "-")
        if digits in ("", "-"):
            continue
        numbers.append(int(digits))
    if len(numbers) != length:
        # A mismatch means the two tables disagree about the chain; fall back to
        # sequential numbering and let the caller's validation catch it.
        return {n + 1: n for n in range(length)}
    mapping: dict[int, int] = {}
    for idx, num in enumerate(numbers):
        mapping.setdefault(num, idx)  # first occurrence wins; see above
    return mapping


@dataclasses.dataclass
class StructureExample:
    source: str
    chain: str
    tokens: np.ndarray                       # [L]
    distances: dict[str, np.ndarray]         # atom pair -> [L, L] in Angstroms
    distance_mask: dict[str, np.ndarray]     # atom pair -> [L, L] bool
    lw_labels: np.ndarray                    # [L, L] int, 0 = no pair
    lw_mask: np.ndarray                      # [L, L] bool
    weight: float = 1.0

    @property
    def length(self) -> int:
        return int(self.tokens.shape[0])

    def pairs_measured(self, atom_pair: str) -> int:
        return int(self.distance_mask[atom_pair].sum() // 2)


def load_chains(path: str | Path) -> dict[tuple[str, str], dict]:
    """Read the chains table into {(source, chain): {sequence, index_of}}."""
    import pandas as pd

    frame = pd.read_parquet(path)
    _require(frame, REQUIRED_CHAIN_COLUMNS, "chains table")
    chains: dict[tuple[str, str], dict] = {}
    for row in frame.itertuples(index=False):
        sequence = str(row.sequence)
        chains[(str(row.source), str(row.chain))] = {
            "sequence": sequence,
            "index_of": parse_resseq(getattr(row, "resseq", ""), len(sequence)),
        }
    return chains


def build_example(
    source: str,
    chain: str,
    sequence: str,
    index_of: dict[int, int],
    pair_rows,
    *,
    atom_pairs: tuple[str, ...],
    lw_classes: tuple[str, ...],
    weight: float = 1.0,
) -> tuple[StructureExample, dict[str, int]]:
    """Assemble one structure's targets. Returns (example, counters).

    Counters report pairs dropped because a residue number was not in the
    chain, which is the signal that the two tables disagree.
    """
    length = len(sequence)
    lw_index = {name: i for i, name in enumerate(lw_classes)}

    distances = {p: np.zeros((length, length), dtype=np.float32) for p in atom_pairs}
    distance_mask = {p: np.zeros((length, length), dtype=bool) for p in atom_pairs}
    lw_labels = np.zeros((length, length), dtype=np.int64)
    lw_mask = np.zeros((length, length), dtype=bool)
    counters = {"kept": 0, "unknown_residue": 0, "unknown_lw": 0}

    for row in pair_rows:
        i = index_of.get(int(row["i_resseq"]))
        j = index_of.get(int(row["j_resseq"]))
        if i is None or j is None or i == j:
            counters["unknown_residue"] += 1
            continue
        counters["kept"] += 1

        label = str(row.get("lw", "") or "").strip()
        if label and label.upper() != "XXX":
            cls = lw_index.get(label)
            if cls is None:
                counters["unknown_lw"] += 1
            else:
                lw_labels[i, j] = lw_labels[j, i] = cls
        lw_mask[i, j] = lw_mask[j, i] = True

        for atom_pair in atom_pairs:
            value = row.get(atom_pair)
            if value is None:
                continue
            value = float(value)
            if not np.isfinite(value) or value <= 0:
                continue
            distances[atom_pair][i, j] = distances[atom_pair][j, i] = value
            distance_mask[atom_pair][i, j] = distance_mask[atom_pair][j, i] = True

    example = StructureExample(
        source=source,
        chain=chain,
        tokens=tokenize(sequence),
        distances=distances,
        distance_mask=distance_mask,
        lw_labels=lw_labels,
        lw_mask=lw_mask,
        weight=weight,
    )
    return example, counters


def column_for(atom_pair: str) -> str:
    """Atom-pair name as used in the tables: P-P -> P_P, O3'-C2' -> O3p_C2p."""
    return atom_pair.replace("'", "p").replace("-", "_")


def fit_bin_ranges(
    frame, atom_pairs: tuple[str, ...], *, low: float = 0.5, high: float = 99.5
) -> dict[str, tuple[float, float]]:
    """Percentile bin ranges per atom pair, from the data rather than guessed.

    RhoFold+ bins 2-40 A in 40 bins, a 0.95 A width. The non-canonical
    distances here have standard deviations of 1.95-3.82 A, so that width puts
    most of the signal in two or three bins and the head cannot learn.
    """
    ranges: dict[str, tuple[float, float]] = {}
    for atom_pair in atom_pairs:
        column = column_for(atom_pair)
        if column not in frame.columns:
            continue
        values = np.asarray(frame[column], dtype=float)
        values = values[np.isfinite(values) & (values > 0)]
        if values.size < 2:
            continue
        lo, hi = np.percentile(values, [low, high])
        if hi - lo < 1e-6:
            continue
        ranges[atom_pair] = (float(lo), float(hi))
    return ranges
