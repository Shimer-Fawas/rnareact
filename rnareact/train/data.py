"""Load the real pipeline tables into training examples.

Schema, taken from the code that writes these files rather than assumed:

  chain_sequences.parquet  (join_benchmark.sequences)
      source, chain, length, sequence, resseq

  pairs_curated.parquet    (annotate_pairs.annotate_structure)
      source, i_chain, j_chain, inter_chain, i_index, j_index,
      i_resseq, j_resseq, i_base, j_base, i_original, j_original, lw,
      P_P, C1p_C1p, N_N, O3p_C2p, O3p_OP2,
      deenalattha_pair, deenalattha_distance

  splits.parquet           (split_orphan)
      fold, held_out_family, family, source, part, non_canonical, weight

Two properties of the pair table drive the design.

First, i_index and j_index are indices into the POOLED structure -- merge_chains
concatenates every chain before pairs are detected, so inter-chain pairs can be
found. Examples are therefore per structure, not per chain, and the pooled
sequence is the chains concatenated in the order chain_sequences lists them.
That order is load order, which is the same order merge_chains used, but
assuming it silently shifts every target, so load_structures verifies
pooled_sequence[i_index] == i_base and refuses when it does not hold.

Second, there is no C2p_O3p column: pair_atom_distances writes the distance once
per ordered pair, and C2'-O3' at (i, j) is O3'-C2' at (j, i). The atom pairs
below are the table's own columns rather than an invented set.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .dataset import StructureExample, tokenize

#: The distance columns pair_atom_distances actually writes.
TABLE_ATOM_PAIRS: tuple[str, ...] = ("P_P", "C1p_C1p", "N_N", "O3p_C2p", "O3p_OP2")

#: Leontis-Westhof classes, index 0 meaning "no pair". Matches model.heads.
from ..model.heads import LW_CLASSES  # noqa: E402


class IntegrityError(RuntimeError):
    """Raised when the tables disagree, rather than training on shifted targets."""


def pooled_sequences(chains_frame) -> dict[str, dict]:
    """{source: {sequence, chain_order}} with chains concatenated in row order."""
    pooled: dict[str, dict] = {}
    for row in chains_frame.itertuples(index=False):
        source = str(row.source)
        entry = pooled.setdefault(source, {"sequence": "", "chains": []})
        entry["chains"].append((str(row.chain), len(str(row.sequence))))
        entry["sequence"] += str(row.sequence)
    return pooled


def verify_indices(pooled: dict[str, dict], pairs_frame, *, sample: int = 5000) -> dict:
    """Check pooled_sequence[i_index] == i_base on a sample of pair rows.

    A mismatch means the chain concatenation order differs from the order
    merge_chains used, which shifts every target by a constant and still
    trains. Returns counts; raises when agreement is below 99%.
    """
    frame = pairs_frame
    if len(frame) > sample:
        frame = frame.sample(sample, random_state=0)

    checked = agreed = missing = 0
    examples: list[str] = []
    for row in frame.itertuples(index=False):
        entry = pooled.get(str(row.source))
        if entry is None:
            missing += 1
            continue
        sequence = entry["sequence"]
        for index, base in ((int(row.i_index), str(row.i_base)),
                            (int(row.j_index), str(row.j_base))):
            checked += 1
            if 0 <= index < len(sequence) and sequence[index] == base:
                agreed += 1
            elif len(examples) < 5:
                found = sequence[index] if 0 <= index < len(sequence) else "<out of range>"
                examples.append(
                    f"{row.source} index {index}: table says {base!r}, "
                    f"pooled sequence has {found!r}"
                )

    rate = agreed / checked if checked else 0.0
    if checked and rate < 0.99:
        raise IntegrityError(
            f"pair indices agree with the pooled sequence only {rate:.1%} of the "
            f"time ({agreed}/{checked}). The chain concatenation order probably "
            f"differs from the one merge_chains used, which shifts every target. "
            f"Examples: {examples}"
        )
    return {"checked": checked, "agreed": agreed, "agreement": rate,
            "sources_missing_from_chains": missing}


def fit_bin_ranges_from_table(
    pairs_frame, atom_pairs=TABLE_ATOM_PAIRS, *, low=0.5, high=99.5
) -> dict[str, tuple[float, float]]:
    """Percentile bin ranges per atom pair, from the data."""
    ranges: dict[str, tuple[float, float]] = {}
    for column in atom_pairs:
        if column not in pairs_frame.columns:
            continue
        values = np.asarray(pairs_frame[column], dtype=float)
        values = values[np.isfinite(values) & (values > 0)]
        if values.size < 2:
            continue
        lo, hi = np.percentile(values, [low, high])
        if hi - lo > 1e-6:
            ranges[column] = (float(lo), float(hi))
    return ranges


def load_structures(
    chains_path: str | Path,
    pairs_path: str | Path,
    splits_path: str | Path | None = None,
    *,
    fold: int = 0,
    part: str | None = None,
    max_len: int = 256,
    atom_pairs: tuple[str, ...] = TABLE_ATOM_PAIRS,
    verify: bool = True,
) -> tuple[list[StructureExample], dict]:
    """Build per-structure examples. Returns (examples, report)."""
    import pandas as pd

    chains_frame = pd.read_parquet(chains_path)
    pairs_frame = pd.read_parquet(pairs_path)

    for name, frame, needed in (
        ("chain_sequences", chains_frame, ("source", "chain", "sequence")),
        ("pairs", pairs_frame, ("source", "i_index", "j_index", "i_base", "j_base", "lw")),
    ):
        missing = [c for c in needed if c not in frame.columns]
        if missing:
            raise IntegrityError(
                f"{name} is missing {missing}; found {sorted(frame.columns)}"
            )

    pooled = pooled_sequences(chains_frame)
    report: dict = {"structures_in_chains": len(pooled),
                    "pair_rows": int(len(pairs_frame))}
    if verify:
        report["index_check"] = verify_indices(pooled, pairs_frame)

    keep_sources: set[str] | None = None
    weights: dict[str, float] = {}
    if splits_path is not None:
        splits = pd.read_parquet(splits_path)
        selected = splits[splits["fold"] == fold] if "fold" in splits else splits
        if part is not None and "part" in selected:
            selected = selected[selected["part"] == part]
        keep_sources = {str(s) for s in selected["source"]}
        if "weight" in selected:
            weights = {str(r.source): float(r.weight)
                       for r in selected.itertuples(index=False)}
        report["split_sources"] = len(keep_sources)

    by_source: dict[str, list[dict]] = defaultdict(list)
    columns = ["i_index", "j_index", "i_base", "j_base", "lw"] + [
        c for c in atom_pairs if c in pairs_frame.columns
    ]
    for row in pairs_frame[["source", *columns]].itertuples(index=False):
        by_source[str(row.source)].append(
            {c: getattr(row, c) for c in columns}
        )

    lw_index = {name: i for i, name in enumerate(LW_CLASSES)}
    examples: list[StructureExample] = []
    skipped = {"no_sequence": 0, "too_long": 0, "not_in_split": 0, "no_pairs": 0}

    for source, entry in pooled.items():
        if keep_sources is not None and source not in keep_sources:
            skipped["not_in_split"] += 1
            continue
        sequence = entry["sequence"]
        if not sequence:
            skipped["no_sequence"] += 1
            continue
        if len(sequence) > max_len:
            skipped["too_long"] += 1
            continue
        rows = by_source.get(source)
        if not rows:
            skipped["no_pairs"] += 1
            continue

        length = len(sequence)
        distances = {p: np.zeros((length, length), dtype=np.float32) for p in atom_pairs}
        masks = {p: np.zeros((length, length), dtype=bool) for p in atom_pairs}
        lw_labels = np.zeros((length, length), dtype=np.int64)
        lw_mask = np.zeros((length, length), dtype=bool)

        for row in rows:
            i, j = int(row["i_index"]), int(row["j_index"])
            if not (0 <= i < length and 0 <= j < length) or i == j:
                continue
            label = str(row.get("lw") or "").strip()
            if label and label.upper() != "XXX":
                cls = lw_index.get(label)
                if cls is not None:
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
                masks[atom_pair][i, j] = masks[atom_pair][j, i] = True

        examples.append(StructureExample(
            source=source, chain="|".join(c for c, _ in entry["chains"]),
            tokens=tokenize(sequence), distances=distances, distance_mask=masks,
            lw_labels=lw_labels, lw_mask=lw_mask,
            weight=weights.get(source, 1.0),
        ))

    report["examples"] = len(examples)
    report["skipped"] = skipped
    report["residues"] = int(sum(e.length for e in examples))
    return examples, report


def collate(examples: list[StructureExample], *, atom_pairs=TABLE_ATOM_PAIRS) -> dict:
    """Batch of one. RhoFold recycles 10x over an O(L^2) pair track, so padding
    several structures together wastes more memory than it saves; the loader
    uses batch_size=1 and gradient accumulation instead."""
    import torch

    if len(examples) != 1:
        raise ValueError(
            f"batch size must be 1 (got {len(examples)}); use gradient "
            "accumulation rather than padding the pair track"
        )
    example = examples[0]
    length = example.length
    sequence = "".join("ACGUN"[t] for t in example.tokens)

    return {
        "source": example.source,
        "sequence": sequence,
        # RhoFold takes [batch, msa_depth, L]; a single sequence is depth 1.
        "tokens": torch.from_numpy(example.tokens).view(1, 1, length),
        "fm_tokens": torch.from_numpy(example.tokens).view(1, length),
        "reactivity": torch.zeros(1, length),
        "distance_targets": {},
        "distance_masks": {},
        "lw_labels": torch.from_numpy(example.lw_labels).unsqueeze(0),
        "lw_mask": torch.from_numpy(example.lw_mask).unsqueeze(0).float(),
        "weight": float(example.weight),
        "length": length,
    } | {
        "distance_targets": {p: torch.from_numpy(example.distances[p]).unsqueeze(0)
                             for p in atom_pairs},
        "distance_masks": {p: torch.from_numpy(example.distance_mask[p]).unsqueeze(0).float()
                           for p in atom_pairs},
    }
