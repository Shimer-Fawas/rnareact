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
found. Reproducing that concatenation order from chain_sequences row order
turned out to agree only 91.8% of the time on the real tables: most structures
match and a subset of multi-chain ones is shifted, so every target in those was
attached to the wrong residue while training proceeded normally.

i_index is therefore ignored. Residues are located by (chain, author residue
number) instead -- the pair table carries i_chain/i_resseq and the chains table
carries each chain's resseq list, so the position is fully determined without
needing merge_chains' order. The pooled layout becomes this module's own choice
(chains in chain_sequences row order), and i_base still verifies it.

Second, there is no C2p_O3p column: pair_atom_distances writes the distance once
per ordered pair, and C2'-O3' at (i, j) is O3'-C2' at (j, i). The atom pairs
below are the table's own columns rather than an invented set.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .dataset import StructureExample, tokenize

#: The distance columns pair_atom_distances actually writes.
TABLE_ATOM_PAIRS: tuple[str, ...] = ("P_P", "C1p_C1p", "N_N", "O3p_C2p", "O3p_OP2")

#: Leontis-Westhof classes, index 0 meaning "no pair". Matches model.heads.
from ..eval.metrics import ANY_CIS_WW  # noqa: E402
from ..model.heads import LW_CLASSES  # noqa: E402


class IntegrityError(RuntimeError):
    """Raised when the tables disagree, rather than training on shifted targets."""


_LW_SET = frozenset(LW_CLASSES)
_LW_PREFIX = re.compile(r"^([ctCT])([WHSwhs])([WHSwhs])$")
_LW_SUFFIX = re.compile(r"^([WHSwhs])([WHSwhs])([ctCT])$")


def normalise_lw(value) -> str | None:
    """Map a pair table's Leontis-Westhof label onto LW_CLASSES.

    Three vocabularies reach this column. DSSR writes the family with the
    orientation first ("cWW"); Barnaba writes it last ("WWc") and additionally
    promotes a cis-WW pair to "WCc" or "GUc" when it clears an H-bond
    threshold. LW_CLASSES holds only the first spelling, lw_index.get()
    returned None for every row of the real table, and the label was simply
    left at 0 -- so the LW head trained against an all-"none" target for three
    runs and reported a loss of 0.0000: not a collapse but a trivially solved
    task.

    ANY_CIS_WW is reused from rnareact.eval.metrics rather than restated here,
    so the training target and the scored reference cannot drift apart. The
    edge pair is unordered: cHW and cWH name the same family.
    """
    text = "" if value is None else str(value).strip()
    if not text or text.upper() == "XXX":
        return None
    if text in ANY_CIS_WW:
        return "cWW"       # WCc, GUc, WW, wobble: all cis Watson-Crick/Watson-Crick
    match = _LW_PREFIX.match(text)
    if match:
        orient, first, second = (match.group(1).lower(),
                                 match.group(2).upper(), match.group(3).upper())
    else:
        match = _LW_SUFFIX.match(text)
        if match is None:
            return None
        first, second, orient = (match.group(1).upper(), match.group(2).upper(),
                                 match.group(3).lower())
    for candidate in (f"{orient}{first}{second}", f"{orient}{second}{first}"):
        if candidate in _LW_SET:
            return candidate
    return None


def _chain_offsets(value, length: int, offset: int) -> dict[int, int]:
    """Author residue number -> pooled index, for one chain at a given offset."""
    text = "" if value is None else str(value).strip()
    numbers: list[int] = []
    if text:
        for token in text.replace(";", ",").replace(" ", ",").split(","):
            digits = "".join(ch for ch in token.strip() if ch.isdigit() or ch == "-")
            if digits not in ("", "-"):
                numbers.append(int(digits))
    if len(numbers) != length:
        numbers = list(range(1, length + 1))
    mapping: dict[int, int] = {}
    for local, number in enumerate(numbers):
        # Insertion codes collapse onto the same number; first occurrence wins.
        mapping.setdefault(number, offset + local)
    return mapping


def pooled_sequences(chains_frame) -> dict[str, dict]:
    """{source: {sequence, chains, index_of}}.

    index_of maps (chain, author residue number) -> position in the pooled
    sequence this module builds, so pair rows are placed by chain and residue
    number rather than by the pair table's i_index.
    """
    pooled: dict[str, dict] = {}
    for row in chains_frame.itertuples(index=False):
        source = str(row.source)
        sequence = str(row.sequence)
        entry = pooled.setdefault(
            source, {"sequence": "", "chains": [], "index_of": {}}
        )
        offset = len(entry["sequence"])
        chain = str(row.chain)
        for number, index in _chain_offsets(
            getattr(row, "resseq", ""), len(sequence), offset
        ).items():
            entry["index_of"][(chain, number)] = index
        entry["chains"].append((chain, len(sequence)))
        entry["sequence"] += sequence
    return pooled


def locate(entry: dict, chain, resseq) -> int | None:
    """Pooled index for a pair-table residue, or None when it is not present."""
    try:
        number = int(resseq)
    except (TypeError, ValueError):
        return None
    index = entry["index_of"].get((str(chain), number))
    if index is None and len(entry["chains"]) == 1:
        # Single-chain structures sometimes carry a blank chain id in one table.
        only = entry["chains"][0][0]
        index = entry["index_of"].get((only, number))
    return index


def verify_indices(pooled: dict[str, dict], pairs_frame, *, sample: int = 5000) -> dict:
    """Check that each located residue's base matches the pair table's i_base.

    Returns counts; raises when agreement is below 99%. This is the check that
    caught the 91.8% disagreement produced by trusting i_index.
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
        for chain, resseq, base in (
            (getattr(row, "i_chain", ""), row.i_resseq, str(row.i_base)),
            (getattr(row, "j_chain", ""), row.j_resseq, str(row.j_base)),
        ):
            checked += 1
            index = locate(entry, chain, resseq)
            if index is not None and 0 <= index < len(sequence) and sequence[index] == base:
                agreed += 1
            elif len(examples) < 5:
                found = (sequence[index] if index is not None
                         and 0 <= index < len(sequence) else "<not located>")
                examples.append(
                    f"{row.source} chain {chain} resseq {resseq}: table says "
                    f"{base!r}, pooled sequence has {found!r}"
                )

    rate = agreed / checked if checked else 0.0
    if checked and rate < 0.99:
        raise IntegrityError(
            f"residues located by (chain, resseq) match the pair table's bases "
            f"only {rate:.1%} of the time ({agreed}/{checked}). The two tables "
            f"disagree about residue numbering, so targets would attach to the "
            f"wrong residues. Examples: {examples}"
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
    holdout: float = 0.0,
    holdout_invert: bool = False,
    lw_negative_ratio: float = 10.0,
    lw_min_separation: int = 4,
    seed: int = 0,
) -> tuple[list[StructureExample], dict]:
    """Build per-structure examples. Returns (examples, report).

    lw_negative_ratio controls the Leontis-Westhof head's training signal. With
    the mask covering only annotated pairs, the head is asked to classify pairs
    it has already been told are pairs: on the first epoch that loss fell below
    0.01 within 200 steps and then sat at zero, because RhoFold+'s pretrained
    pair track already encodes base pairing and the mask gave away the hard
    part. The CASP16 failure this targets is non-canonical *recovery* -- an F1,
    a detection number -- so the head needs negatives: position pairs that are
    not annotated pairs, labelled class 0. Set the ratio to 0 to restore the
    classify-only behaviour.
    """
    import pandas as pd

    chains_frame = pd.read_parquet(chains_path)
    pairs_frame = pd.read_parquet(pairs_path)

    for name, frame, needed in (
        ("chain_sequences", chains_frame, ("source", "chain", "sequence")),
        ("pairs", pairs_frame,
         ("source", "i_chain", "j_chain", "i_resseq", "j_resseq",
          "i_base", "j_base", "lw")),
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
    if holdout > 0.0:
        # Deterministic holdout by a hash of the source id, so the same
        # structures are held out on every run and on every rank without a
        # splits table. This is NOT a structural split: it controls nothing for
        # homology, and the paper must not report it as a held-out test set.
        def held_out(source: str) -> bool:
            digest = hashlib.sha256(source.encode()).hexdigest()
            return (int(digest[:8], 16) % 10_000) / 10_000 < holdout

        keep_sources = {s for s in pooled
                        if held_out(s) == holdout_invert}
        report["holdout_fraction"] = holdout
        report["holdout_invert"] = holdout_invert
        report["holdout_sources"] = len(pooled) - len(keep_sources)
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
    columns = ["i_chain", "j_chain", "i_resseq", "j_resseq",
               "i_base", "j_base", "lw"] + [
        c for c in atom_pairs if c in pairs_frame.columns
    ]
    for row in pairs_frame[["source", *columns]].itertuples(index=False):
        by_source[str(row.source)].append(
            {c: getattr(row, c) for c in columns}
        )

    lw_index = {name: i for i, name in enumerate(LW_CLASSES)}
    examples: list[StructureExample] = []
    skipped = {"no_sequence": 0, "too_long": 0, "not_in_split": 0, "no_pairs": 0}
    total_placed = total_unplaced = 0
    total_positives = total_negatives = 0
    total_typed = total_lw_labelled = 0
    unmapped: dict[str, int] = {}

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

        placed = unplaced = 0
        for row in rows:
            i = locate(entry, row.get("i_chain", ""), row.get("i_resseq"))
            j = locate(entry, row.get("j_chain", ""), row.get("j_resseq"))
            if i is None or j is None or not (0 <= i < length and 0 <= j < length) \
                    or i == j:
                unplaced += 1
                continue
            placed += 1
            raw = str(row.get("lw") or "").strip()
            if raw and raw.upper() != "XXX":
                total_typed += 1
                label = normalise_lw(raw)
                if label is None:
                    unmapped[raw] = unmapped.get(raw, 0) + 1
                else:
                    lw_labels[i, j] = lw_labels[j, i] = lw_index[label]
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

        # Counted before the negatives go in, and whatever the ratio: with
        # lw_negative_ratio=0 (how run_eval loads the split) the old placement
        # inside the branch below reported lw_positives as 0.
        positives = int(lw_mask.sum() // 2)
        total_positives += positives
        total_lw_labelled += int((lw_labels != 0).sum() // 2)

        # Negatives for the LW head: positions that are not annotated pairs.
        if lw_negative_ratio > 0:
            wanted = int(round(positives * lw_negative_ratio))
            if positives and wanted:
                # hashlib, not hash(): Python randomises string hashing per
                # process, so hash() would draw different negatives on every
                # run and on every DDP rank.
                digest = hashlib.sha256(f"{source}:{seed}".encode()).hexdigest()
                rng = np.random.default_rng(int(digest[:16], 16))
                rows_i, cols_j = np.triu_indices(length, k=lw_min_separation)
                free = ~lw_mask[rows_i, cols_j]
                rows_i, cols_j = rows_i[free], cols_j[free]
                if rows_i.size:
                    take = min(wanted, rows_i.size)
                    chosen = rng.choice(rows_i.size, size=take, replace=False)
                    ni, nj = rows_i[chosen], cols_j[chosen]
                    # label stays 0 ("no pair"); only the mask changes
                    lw_mask[ni, nj] = True
                    lw_mask[nj, ni] = True
                    total_negatives += int(take)

        total_placed += placed
        total_unplaced += unplaced
        examples.append(StructureExample(
            source=source, chain="|".join(c for c, _ in entry["chains"]),
            tokens=tokenize(sequence), distances=distances, distance_mask=masks,
            lw_labels=lw_labels, lw_mask=lw_mask,
            weight=weights.get(source, 1.0),
        ))

    bad = sum(unmapped.values())
    if total_typed and bad / total_typed > 0.01:
        top = ", ".join(
            f"{name!r} x{count:,}" for name, count in
            sorted(unmapped.items(), key=lambda kv: -kv[1])[:6]
        )
        raise IntegrityError(
            f"{bad:,} of {total_typed:,} typed LW labels ({bad / total_typed:.1%}) "
            f"do not map onto LW_CLASSES, so the LW head would train against an "
            f"all-'none' target and report a loss near zero while learning "
            f"nothing. Most common: {top}. Expected forms like 'cWW' or 'WWc'."
        )

    report["lw_typed"] = total_typed
    report["lw_labelled"] = total_lw_labelled
    report["lw_unmapped"] = bad
    report["examples"] = len(examples)
    report["skipped"] = skipped
    report["pairs_placed"] = total_placed
    report["pairs_unplaced"] = total_unplaced
    report["lw_positives"] = total_positives
    report["lw_negatives"] = total_negatives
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
        # No reactivity profile is joined into this loader yet: the RMDB
        # table covers 186 structures (9 distinct molecules) and is not read
        # here at all. The zeros are a placeholder, and reactivity_mask marks
        # them as unmeasured so a conditioning arm raises instead of silently
        # learning from a constant.
        "reactivity": torch.zeros(1, length),
        "reactivity_mask": torch.zeros(1, length),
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
