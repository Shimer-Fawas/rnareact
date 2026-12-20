"""Score a checkpoint on the held-out structures.

    python3 -m rnareact.eval.run_eval --checkpoint runs/.../ck_1385.pt \\
        --chains data/chain_sequences.parquet --pairs data/pairs_curated.parquet

Reports non-canonical pair F1 and INF-nwc -- the quantities CASP16 reports
below 0.5 and near zero respectively -- and the distance head's MAE and R^2 in
Angstroms, so they sit beside the sequence-motif baseline (P-P: R^2 = 0.813,
MAE 0.63 A) rather than in nats.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..model.heads import LW_CLASSES
from ..train.data import collate, fit_bin_ranges_from_table, load_structures
from ..train.entry import build_model, real_factories
from ..train.loop import load_checkpoint
from ..train.step import move_batch, trunk_forward
from .metrics import inf_by_class
from .predict import (
    aggregate,
    annotated_pairs,
    decode_distances,
    decode_pairs,
    family_counts,
    score_distances,
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--chains", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--arm", default=None,
                        help="defaults to the arm recorded in the checkpoint")
    parser.add_argument("--rhofold-ckpt", type=Path,
                        default=Path("pretrained/RhoFold_pretrained.pt"))
    parser.add_argument("--rinalmo-ckpt", type=Path,
                        default=Path("pretrained/rinalmo_giga_pretrained.pt"))
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--splits", type=Path, default=None,
                        help="the split table the model was trained against. "
                             "Without it the holdout below is a hash slice "
                             "that OVERLAPS a structural training set, so "
                             "trained-on structures get scored as held out.")
    parser.add_argument("--part", default="test",
                        help="which part of --splits to score (test or val)")
    parser.add_argument("--holdout", type=float, default=0.1)
    parser.add_argument("--min-separation", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=0,
                        help="score at most this many structures (0 = all)")
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def evaluate(model, heads, examples, *, device: str, atom_pairs,
             min_separation: int, threshold: float) -> list[dict]:
    model.eval()
    heads.eval()
    inner = getattr(model, "module", model)
    inner = getattr(inner, "rhofold", inner)

    per_structure: list[dict] = []
    for example in examples:
        batch = move_batch(collate([example], atom_pairs=atom_pairs), device)
        with torch.no_grad():
            pair_fea = trunk_forward(inner, batch, device=device).float()
            dist_logits = heads["distance"](pair_fea)
            lw_logits = heads["lw"](pair_fea)

        sequence = batch["sequence"]
        reference = annotated_pairs(example, LW_CLASSES, sequence)
        predicted = decode_pairs(
            lw_logits[0], classes=LW_CLASSES, sequence=sequence,
            min_separation=min_separation, threshold=threshold,
        )

        distances = {}
        for atom_pair in atom_pairs:
            decoded = decode_distances(dist_logits[atom_pair][0],
                                       heads["distance"], atom_pair)
            distances[atom_pair] = score_distances(
                decoded,
                batch["distance_targets"][atom_pair][0].detach().cpu().numpy(),
                batch["distance_masks"][atom_pair][0].detach().cpu().numpy(),
            )

        per_structure.append({
            "source": example.source,
            "length": example.length,
            "pairs": family_counts(reference, predicted),
            "inf": inf_by_class(reference, predicted),
            "distances": distances,
        })
    return per_structure


def main(argv=None) -> int:
    args = parse_args(argv)
    import pandas as pd

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = payload.get("config", {})
    arm = args.arm or config.get("arm")
    if arm is None:
        raise SystemExit("no --arm given and the checkpoint records none")
    step = payload.get("state", {}).get("step", "?")
    print(f"[eval] {args.checkpoint.name}: arm={arm} step={step}", flush=True)

    bin_ranges = fit_bin_ranges_from_table(pd.read_parquet(args.pairs))
    atom_pairs = tuple(bin_ranges)

    if args.splits is None:
        print("[eval] WARNING: no --splits given, so the held-out set is a "
              "hash slice of every structure. If the checkpoint was trained "
              "against a structural split, this scores structures it was "
              "trained on and the numbers are meaningless.", flush=True)
        examples, report = load_structures(
            args.chains, args.pairs, None, max_len=args.max_len,
            atom_pairs=atom_pairs, holdout=args.holdout, holdout_invert=True,
            lw_negative_ratio=0.0,   # scoring runs over the whole triangle
        )
    else:
        examples, report = load_structures(
            args.chains, args.pairs, args.splits, part=args.part,
            max_len=args.max_len, atom_pairs=atom_pairs,
            lw_negative_ratio=0.0,   # scoring runs over the whole triangle
        )
        print(f"[eval] scoring the {args.part!r} part of {args.splits}",
              flush=True)
    if args.limit:
        examples = examples[: args.limit]
    print(f"[eval] {len(examples)} held-out structures "
          f"({report['residues']:,} residues in the split)", flush=True)
    if not examples:
        raise SystemExit("the holdout is empty")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    rhofold_factory, rinalmo_loader = real_factories(args)
    model, heads, _ = build_model(
        arm, rhofold_factory=rhofold_factory,
        rhofold_ckpt=args.rhofold_ckpt if args.rhofold_ckpt.exists() else None,
        rinalmo_loader=rinalmo_loader,
        rinalmo_ckpt=args.rinalmo_ckpt if args.rinalmo_ckpt.exists() else None,
        bin_ranges=bin_ranges, device=device,
    )
    state, _ = load_checkpoint(args.checkpoint, model=model, heads=heads,
                               map_location=device)
    heads.to(device)

    per_structure = evaluate(
        model, heads, examples, device=device, atom_pairs=atom_pairs,
        min_separation=args.min_separation, threshold=args.threshold,
    )
    pooled = aggregate(per_structure)

    print()
    print("pair recovery (scored over the whole upper triangle):")
    for name in ("all", "canonical", "non_canonical"):
        row = pooled[name]
        print(f"  {name:14s} ref {row['reference']:>6,} pred {row['predicted']:>7,} "
              f"hit {row['hits']:>6,}  P {row['precision']:.3f} "
              f"R {row['recall']:.3f} F1 {row['f1']:.3f}")
    print()
    print("INF (median over structures where it is defined):")
    for key in ("all", "wc", "nwc"):
        print(f"  INF-{key:<4s} {pooled['inf_median'][key]:.3f} "
              f"(n = {pooled['inf_n'][key]})")
    print()
    print("distance head, decoded to Angstroms:")
    print(f"  {'atom pair':10s} {'n':>7s} {'MAE':>7s} {'R2':>7s}")
    for atom_pair, row in pooled["distances"].items():
        print(f"  {atom_pair:10s} {row['n']:>7,} {row['mae']:>7.2f} "
              f"{row['r2_median']:>7.3f}")
    print()
    print("  motif baseline for comparison: P-P R2 0.813, MAE 0.63 A")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"checkpoint": str(args.checkpoint), "arm": arm, "step": step,
             "pooled": pooled, "per_structure": per_structure},
            indent=2, default=float,
        ))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
