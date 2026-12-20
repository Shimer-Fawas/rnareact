"""Performance against sequence identity to the nearest training structure.

The train/test gap alone cannot separate homology leakage from ordinary
overfitting: any overfit model shows a gap on any split. This does separate
them. One model, one held-out set, every structure unseen -- but each test
structure sits at some maximum sequence identity to the training set, from
near zero up to the split's own cutoff. If the metrics climb with that
identity, performance is being carried by homology rather than by anything the
model learned about RNA, and overfitting is held constant across the curve
because it is the same checkpoint throughout.

    python3 -m rnareact.eval.identity_curve \\
        --chains data/chain_sequences.parquet --splits data/splits_all.parquet \\
        --eval results/eval_16560.json --out results/identity_curve

Writes a CSV of per-structure identities and metrics, a per-bin summary, and a
figure. Needs cd-hit-est-2d on PATH (the cd-hit suite, which environment.yml
installs): 414 x 552 pairwise alignments is not a job for Python.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

#: Descending, because a sequence is assigned the highest threshold it matches.
IDENTITY_LADDER = (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60)

#: cd-hit-est's documented word sizes by identity band.
_WORD_SIZES = ((0.95, 10), (0.90, 8), (0.88, 7), (0.85, 6), (0.80, 5), (0.0, 4))


def word_size(threshold: float) -> int:
    for floor, n in _WORD_SIZES:
        if threshold >= floor:
            return n
    return 4


def _write_fasta(path: Path, seqs: dict[str, str]) -> None:
    with path.open("w") as fh:
        for name, seq in seqs.items():
            fh.write(f">{name}\n{seq}\n")


def matches_at(train: dict[str, str], test: dict[str, str],
               threshold: float) -> set[str]:
    """Names in `test` that align to some sequence in `train` at >= threshold.

    cd-hit-est-2d clusters the second set against the first, so a test chain
    appears as a member of a train chain's cluster exactly when it matches.
    """
    if shutil.which("cd-hit-est-2d") is None:
        raise RuntimeError(
            "cd-hit-est-2d is not on PATH. It ships with the cd-hit suite "
            "(conda install -c bioconda cd-hit); without it this curve cannot "
            "be computed, and a Python fallback would take hours."
        )
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        _write_fasta(d / "train.fa", train)
        _write_fasta(d / "test.fa", test)
        proc = subprocess.run(
            ["cd-hit-est-2d", "-i", str(d / "train.fa"), "-i2", str(d / "test.fa"),
             "-o", str(d / "out"), "-c", str(threshold), "-n", str(word_size(threshold)),
             "-d", "0", "-M", "0", "-T", "0", "-r", "0"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"cd-hit-est-2d failed at {threshold}: "
                               f"{proc.stderr.strip()[:300]}")
        hit: set[str] = set()
        for line in (d / "out.clstr").read_text().splitlines():
            if line.startswith(">Cluster") or ">" not in line:
                continue
            name = line.split(">", 1)[1].split("...")[0]
            # A db2 member is any entry that is not the db1 representative.
            if not line.rstrip().endswith("*") and name in test:
                hit.add(name)
        return hit


def nearest_identity(train: dict[str, str], test: dict[str, str],
                     ladder=IDENTITY_LADDER) -> dict[str, float]:
    """name -> the highest ladder threshold it matches, or 0.0 for none."""
    out = {name: 0.0 for name in test}
    remaining = dict(test)
    for threshold in ladder:
        if not remaining:
            break
        for name in matches_at(train, remaining, threshold):
            out[name] = threshold
        remaining = {k: v for k, v in remaining.items() if out[k] == 0.0}
    return out


def by_structure(chain_identity: dict[str, float]) -> dict[str, float]:
    """Chain keys are SOURCE_CHAIN; a structure takes its closest chain.

    Max, not mean: one chain homologous to the training set is enough to carry
    the whole structure's prediction.
    """
    out: dict[str, float] = {}
    for key, value in chain_identity.items():
        source = key.rsplit("_", 1)[0]
        out[source] = max(out.get(source, 0.0), value)
    return out


def bin_label(identity: float) -> str:
    if identity <= 0.0:
        return "<60%"
    return f"{identity:.0%}"


def join_metrics(per_structure: list[dict], identity: dict[str, float],
                 atom_pair: str = "C1p_C1p") -> list[dict]:
    """One row per scored structure, with its identity to the training set."""
    rows = []
    for entry in per_structure:
        source = str(entry["source"])
        if source not in identity:
            continue              # scored but absent from the sequence table
        distances = entry.get("distances", {}).get(atom_pair, {})
        pairs = entry.get("pairs", {}).get("non_canonical", {})
        rows.append({
            "source": source,
            "identity": identity[source],
            "bin": bin_label(identity[source]),
            "length": entry.get("length"),
            "r2": distances.get("r2"),
            "mae": distances.get("mae"),
            "n_distance": distances.get("n", 0),
            "inf_nwc": entry.get("inf", {}).get("inf_nwc"),
            "nwc_reference": pairs.get("reference", 0),
            "nwc_predicted": pairs.get("predicted", 0),
            "nwc_hits": pairs.get("hits", 0),
        })
    return rows


def aggregate_bins(rows: list[dict]) -> list[dict]:
    """Per identity bin: pooled non-canonical rates, median R2 and INF.

    Counts are pooled before rates, as run_eval does -- averaging per-structure
    F1 would weight a 20-nt hairpin equally with a 200-nt ribozyme. R2 and INF
    have no poolable numerator here, so they are medians, and n is reported
    beside them so a bin of three structures is not read as a trend.
    """
    import numpy as np

    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["bin"], []).append(row)

    def finite(values):
        return [v for v in values if v is not None and np.isfinite(v)]

    out = []
    order = ["<60%"] + [f"{t:.0%}" for t in sorted(IDENTITY_LADDER)]
    for label in order:
        members = groups.get(label)
        if not members:
            continue
        ref = sum(m["nwc_reference"] for m in members)
        pred = sum(m["nwc_predicted"] for m in members)
        hits = sum(m["nwc_hits"] for m in members)
        precision = hits / pred if pred else 0.0
        recall = hits / ref if ref else 0.0
        r2 = finite(m["r2"] for m in members)
        inf = finite(m["inf_nwc"] for m in members)
        out.append({
            "bin": label,
            "structures": len(members),
            "r2_median": float(np.median(r2)) if r2 else float("nan"),
            "mae_median": float(np.median(finite(m["mae"] for m in members)))
            if finite(m["mae"] for m in members) else float("nan"),
            "inf_nwc_median": float(np.median(inf)) if inf else float("nan"),
            "nwc_reference": ref,
            "nwc_predicted": pred,
            "nwc_hits": hits,
            "nwc_precision": precision,
            "nwc_recall": recall,
            "nwc_f1": (2 * precision * recall / (precision + recall)
                       if precision and recall else 0.0),
        })
    return out


def _sequences(chains_frame, sources: set[str]) -> dict[str, str]:
    out = {}
    for row in chains_frame.itertuples(index=False):
        source = str(row.source)
        if source in sources:
            sequence = str(row.sequence)
            if len(sequence) >= 20:
                out[f"{source}_{row.chain}"] = sequence
    return out


def draw(summary: list[dict], path: Path, *, checkpoint: str) -> None:
    """Two panels: distance R2 and non-canonical recovery against identity."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The figure-style helpers live with the plugin and will not load on a
    # machine that does not have it, so the ladder is set by hand here: base 9
    # pt, annotation 8, ticks 7, which clears 7 pt at a 7.2 in page width.
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    labels = [row["bin"] for row in summary]
    x = list(range(len(labels)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))

    ax1.plot(x, [row["r2_median"] for row in summary], marker="o",
             color="#1f4e79", linewidth=1.6)
    ax1.set_ylabel("C1'-C1' distance $R^2$ (median)")
    ax1.set_xlabel("identity to nearest training structure")
    ax1.set_title("Distance accuracy tracks homology", loc="left")

    ax2.plot(x, [row["nwc_f1"] for row in summary], marker="o",
             color="#1f4e79", linewidth=1.6)
    ax2.plot(x, [row["inf_nwc_median"] for row in summary], marker="s",
             color="#9b9b9b", linewidth=1.4, linestyle="--")
    ax2.set_ylabel("non-canonical recovery")
    ax2.set_xlabel("identity to nearest training structure")
    ax2.set_title("Non-canonical pairs need a homolog", loc="left")

    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.margins(0.06)
        ax.text(0.02, 0.97, "higher = better", transform=ax.transAxes,
                va="top", ha="left", color="#6B6B6B", fontsize=8)

    # Direct labels rather than a legend box.
    if summary:
        ax2.annotate("F1", (x[-1], summary[-1]["nwc_f1"]),
                     textcoords="offset points", xytext=(6, 0),
                     color="#1f4e79", fontsize=9, va="center")
        ax2.annotate("INF-nwc", (x[-1], summary[-1]["inf_nwc_median"]),
                     textcoords="offset points", xytext=(6, 0),
                     color="#6B6B6B", fontsize=9, va="center")

    counts = ", ".join(f"{row['bin']} n={row['structures']}" for row in summary)
    fig.text(0.0, -0.08, f"{checkpoint}; structures per bin: {counts}",
             fontsize=7, color="#6B6B6B")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--chains", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True,
                   help="the run_eval --out JSON for the held-out part")
    p.add_argument("--train-part", default="train")
    p.add_argument("--atom-pair", default="C1p_C1p")
    p.add_argument("--out", type=Path, default=Path("results/identity_curve"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    import pandas as pd

    payload = json.loads(args.eval.read_text())
    per_structure = payload["per_structure"]

    splits = pd.read_parquet(args.splits)
    chains = pd.read_parquet(args.chains)
    train_sources = set(splits.loc[splits["part"] == args.train_part,
                                   "source"].astype(str))
    scored = {str(e["source"]) for e in per_structure}
    overlap = train_sources & scored
    if overlap:
        sys.exit(f"{len(overlap)} scored structures are in the {args.train_part} "
                 f"part: this curve assumes every scored structure is unseen.")

    train = _sequences(chains, train_sources)
    test = _sequences(chains, scored)
    print(f"[identity] {len(train)} training chains, {len(test)} scored chains",
          flush=True)

    chain_identity = nearest_identity(train, test)
    identity = by_structure(chain_identity)
    rows = join_metrics(per_structure, identity, atom_pair=args.atom_pair)
    summary = aggregate_bins(rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out.with_suffix(".per_structure.csv"),
                              index=False)
    pd.DataFrame(summary).to_csv(args.out.with_suffix(".bins.csv"), index=False)

    print(f"\n{'bin':>6} {'n':>5} {'R2':>7} {'MAE':>6} {'INF-nwc':>8} "
          f"{'nwc F1':>7} {'nwc ref':>8}")
    for row in summary:
        print(f"{row['bin']:>6} {row['structures']:>5} {row['r2_median']:>7.3f} "
              f"{row['mae_median']:>6.2f} {row['inf_nwc_median']:>8.3f} "
              f"{row['nwc_f1']:>7.3f} {row['nwc_reference']:>8,}")

    figure = args.out.with_suffix(".png")
    draw(summary, figure, checkpoint=Path(payload.get("checkpoint", "?")).name)
    print(f"\nwrote {args.out.with_suffix('.per_structure.csv')}, "
          f"{args.out.with_suffix('.bins.csv')} and {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
