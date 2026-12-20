"""Score a trained checkpoint: non-canonical recovery and distance accuracy.

The training loss cannot answer the question this project asks. Pooled
cross-entropy over the Leontis-Westhof head fell to ~0 within a few hundred
steps both with and without sampled negatives, because 74% of annotated pairs
are canonical and RhoFold+'s pretrained pair track already finds those. CASP16
reports a non-canonical F1 -- a per-class detection number -- so that is what
this module computes.

Two deliberate choices:

* Pair detection is scored over the whole upper triangle, not over the training
  mask. Scoring only at masked positions tells the model where the pairs are,
  which is the give-away that made the loss uninformative.
* Distance predictions are decoded to Angstroms and scored as MAE and R^2, so
  they are directly comparable to the sequence-motif baseline (R^2 = 0.813,
  MAE 0.63 A for P-P), rather than left in nats.
"""

from __future__ import annotations

import numpy as np

from .metrics import BasePair, inf_by_class, is_canonical


def decode_distances(logits, head, atom_pair: str) -> np.ndarray:
    """Bin logits [bins, L, L] -> expected distance in Angstroms [L, L].

    The expectation over the softmax is used rather than the argmax bin centre:
    with 36 bins the argmax quantises to the bin width, which would put a floor
    under the MAE that has nothing to do with the model.
    """
    import torch

    with torch.no_grad():
        probabilities = torch.softmax(logits.float(), dim=0)
        centers = head.bin_centers(atom_pair, device=logits.device).view(-1, 1, 1)
        return float_array((probabilities * centers).sum(dim=0))


def float_array(tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float64)


def score_distances(predicted: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict:
    """MAE and R^2 over measured pairs, comparable to the motif baseline."""
    selected = mask.astype(bool)
    if not selected.any():
        return {"n": 0, "mae": float("nan"), "r2": float("nan"),
                "target_sd": float("nan")}
    pred = predicted[selected]
    true = target[selected]
    residual = float(np.sum((true - pred) ** 2))
    total = float(np.sum((true - true.mean()) ** 2))
    return {
        "n": int(selected.sum() // 2),            # symmetric, count pairs once
        "mae": float(np.mean(np.abs(true - pred))),
        "r2": 1.0 - residual / total if total > 0 else float("nan"),
        "target_sd": float(np.std(true)),
    }


def decode_pairs(
    lw_logits,
    *,
    classes: tuple[str, ...],
    sequence: str,
    min_separation: int = 4,
    threshold: float = 0.5,
) -> list[BasePair]:
    """LW logits [n_classes, L, L] -> predicted pairs over the upper triangle.

    A position is called a pair when the total probability of the non-"none"
    classes exceeds ``threshold``; its family is the most probable of those.
    Scoring runs over every position pair, not over the training mask, so the
    model is not told where to look.
    """
    import torch

    with torch.no_grad():
        probabilities = torch.softmax(lw_logits.float(), dim=0)
        probabilities = 0.5 * (probabilities + probabilities.transpose(1, 2))
        paired = 1.0 - probabilities[0]
        family = probabilities[1:].argmax(dim=0) + 1

    paired_np = float_array(paired)
    family_np = family.detach().cpu().numpy()
    length = paired_np.shape[0]

    pairs: list[BasePair] = []
    rows, cols = np.triu_indices(length, k=min_separation)
    for i, j in zip(rows, cols):
        if paired_np[i, j] <= threshold:
            continue
        pairs.append(BasePair(
            i=int(i), j=int(j), lw=classes[int(family_np[i, j])],
            bases=(sequence[i], sequence[j]) if length == len(sequence) else None,
        ))
    return pairs


def annotated_pairs(example, classes: tuple[str, ...], sequence: str) -> list[BasePair]:
    """The reference pair set for one structure, from its LW labels."""
    rows, cols = np.triu_indices(example.lw_labels.shape[0], k=1)
    pairs = []
    for i, j in zip(rows, cols):
        if not example.lw_mask[i, j]:
            continue
        label = int(example.lw_labels[i, j])
        if label == 0:
            continue          # a pair the annotator could not type
        pairs.append(BasePair(
            i=int(i), j=int(j), lw=classes[label],
            bases=(sequence[i], sequence[j]),
        ))
    return pairs


def family_counts(reference: list[BasePair], model: list[BasePair]) -> dict:
    """Precision, recall and F1 split by canonical and non-canonical.

    Non-canonical is the quantity CASP16 reports below 0.5 for every group.
    """
    def split(pairs):
        canonical, non_canonical = set(), set()
        for pair in pairs:
            key = (pair.i, pair.j)
            try:
                canonical.add(key) if is_canonical(pair) else non_canonical.add(key)
            except ValueError:
                non_canonical.add(key)   # unknown bases: not assertable as canonical
        return canonical, non_canonical

    ref_canonical, ref_non = split(reference)
    mod_canonical, mod_non = split(model)

    out = {}
    for name, ref, mod in (("canonical", ref_canonical, mod_canonical),
                           ("non_canonical", ref_non, mod_non),
                           ("all", ref_canonical | ref_non, mod_canonical | mod_non)):
        hits = len(ref & mod)
        precision = hits / len(mod) if mod else float("nan")
        recall = hits / len(ref) if ref else float("nan")
        f1 = (2 * precision * recall / (precision + recall)
              if precision and recall and np.isfinite(precision) and np.isfinite(recall)
              else (0.0 if ref or mod else float("nan")))
        out[name] = {"reference": len(ref), "predicted": len(mod), "hits": hits,
                     "precision": precision, "recall": recall, "f1": f1}
    return out


def aggregate(per_structure: list[dict]) -> dict:
    """Pool per-structure scores: counts summed, rates recomputed from them.

    Averaging per-structure F1 would weight a 16-nucleotide hairpin equally
    with a 120-nucleotide ribozyme, so the counts are pooled first.
    """
    pooled: dict = {"structures": len(per_structure)}

    for name in ("canonical", "non_canonical", "all"):
        ref = sum(s["pairs"][name]["reference"] for s in per_structure)
        mod = sum(s["pairs"][name]["predicted"] for s in per_structure)
        hits = sum(s["pairs"][name]["hits"] for s in per_structure)
        precision = hits / mod if mod else float("nan")
        recall = hits / ref if ref else float("nan")
        pooled[name] = {
            "reference": ref, "predicted": mod, "hits": hits,
            "precision": precision, "recall": recall,
            "f1": (2 * precision * recall / (precision + recall)
                   if precision and recall else 0.0),
        }

    # inf_by_class returns inf_all / inf_wc / inf_nwc. Reading "all" / "wc" /
    # "nwc" here found nothing, and the .get(..., nan) below turned every miss
    # into a dropped value rather than a KeyError, so INF-nwc -- the project's
    # primary endpoint -- reported nan over n = 0 on a run that had 2,772
    # reference non-canonical pairs. The names are pinned by a test.
    infs = {name: [s["inf"][key] for s in per_structure
                   if np.isfinite(s["inf"].get(key, float("nan")))]
            for name, key in (("all", "inf_all"), ("wc", "inf_wc"),
                              ("nwc", "inf_nwc"))}
    pooled["inf_median"] = {k: float(np.median(v)) if v else float("nan")
                            for k, v in infs.items()}
    pooled["inf_n"] = {k: len(v) for k, v in infs.items()}

    atom_pairs = {p for s in per_structure for p in s["distances"]}
    pooled["distances"] = {}
    for atom_pair in sorted(atom_pairs):
        rows = [s["distances"][atom_pair] for s in per_structure
                if s["distances"].get(atom_pair, {}).get("n", 0) > 0]
        if not rows:
            continue
        n = sum(r["n"] for r in rows)
        pooled["distances"][atom_pair] = {
            "n": n,
            "mae": float(np.average([r["mae"] for r in rows],
                                    weights=[r["n"] for r in rows])),
            "r2_median": float(np.median([r["r2"] for r in rows
                                          if np.isfinite(r["r2"])] or [float("nan")])),
        }
    return pooled
