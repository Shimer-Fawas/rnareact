"""Training entry point. Importable so the assembly order can be tested on CPU.

Assembly order is load-and-swap-then-wrap, and it is enforced rather than left
to convention:

  1. build bare RhoFold+          (parameter names: msa_embedder.*)
  2. load the pretrained weights  -- must happen while the names still match
  3. swap RiNALMo for RNA-FM      (reinitialises msa_embedder.rna_fm_reduction)
  4. attach reactivity conditioning (renames to rhofold.msa_embedder.embedder.*)
  5. freeze, then wrap in DDP

Loading at step 4 instead of step 2 silently matches nothing and trains a
randomly initialised network, so build_model refuses to proceed if the
checkpoint is handed to it after wrapping.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import TABLE_ATOM_PAIRS, collate, fit_bin_ranges_from_table, load_structures
from .loop import (
    PreemptionGuard,
    TrainState,
    arm_config,
    latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
    write_run_metadata,
)
from .shutdown import stop_when_done
from .step import train_step


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune RhoFold+ with auxiliary geometric heads."
    )
    parser.add_argument("--arm", required=True,
                        help="a_baseline | b_2d_prior | c_tabulated | d_learned | e_rinalmo_only")
    parser.add_argument("--chains", type=Path, help="chains parquet")
    parser.add_argument("--pairs", type=Path, help="pair annotation parquet")
    parser.add_argument("--splits", type=Path, help="splits parquet")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--rhofold-ckpt", type=Path,
                        default=Path("pretrained/RhoFold_pretrained.pt"))
    parser.add_argument("--rinalmo-ckpt", type=Path,
                        default=Path("pretrained/rinalmo_giga_pretrained.pt"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="structures per GPU; RhoFold recycles 10x, so 1 is usual")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-len", type=int, default=256,
                        help="longer chains are skipped; the pair track is O(L^2)")
    parser.add_argument("--checkpoint-every", type=int, default=200)
    parser.add_argument("--resume", action="store_true",
                        help="continue from the newest checkpoint in --out")
    parser.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    parser.add_argument("--forward", default="trunk", choices=("trunk", "full"),
                        help="trunk: embedder + E2Eformer only, which is all the "
                             "auxiliary losses depend on. full: the structure "
                             "module and all recycles too, which needs far more "
                             "memory and trains nothing extra until a coordinate "
                             "loss exists.")
    parser.add_argument("--holdout", type=float, default=0.1,
                        help="fraction held out when --splits is not given")
    parser.add_argument("--lw-negative-ratio", type=float, default=10.0,
                        help="non-pair positions per annotated pair in the LW "
                             "loss. 0 classifies known pairs only, which "
                             "collapses to zero loss and says nothing about "
                             "non-canonical recovery.")
    parser.add_argument("--lw-min-separation", type=int, default=4,
                        help="minimum |i-j| for a sampled negative")
    parser.add_argument("--no-stop-when-done", action="store_true",
                        help="leave the GCE instance running after the run")
    parser.add_argument("--dry-run", action="store_true",
                        help="assemble everything, run no steps, then exit")
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def distributed_context() -> dict:
    """Read torchrun's environment. Returns rank 0 of 1 when run directly."""
    return {
        "rank": int(os.environ.get("RANK", 0)),
        "local_rank": int(os.environ.get("LOCAL_RANK", 0)),
        "world_size": int(os.environ.get("WORLD_SIZE", 1)),
        "distributed": int(os.environ.get("WORLD_SIZE", 1)) > 1,
    }


def build_model(
    arm_name: str,
    *,
    rhofold_factory,
    rhofold_ckpt=None,
    rinalmo_loader=None,
    rinalmo_ckpt=None,
    bin_ranges=None,
    device: str = "cpu",
):
    """Assemble the model for one arm. Returns (model, heads, metadata).

    rhofold_factory() returns a bare RhoFold; rinalmo_loader(ckpt) returns
    (model, info). Both are injected so this is testable without weights.
    """
    from ..model.conditioning import ReactivityConditionedRhoFold, freeze_except
    from ..model.heads import ATOM_PAIRS, AuxDistHead, LWTypeHead
    from ..model.language_model import swap_language_model

    arm = arm_config(arm_name)
    metadata: dict = {"arm": arm_name, **arm}

    # 1 + 2. Bare model, then weights, while msa_embedder.* still matches.
    model = rhofold_factory()
    if rhofold_ckpt is not None:
        payload = torch.load(rhofold_ckpt, map_location="cpu", weights_only=False)
        state = payload.get("model", payload)
        result = model.load_state_dict(state, strict=False)
        missing = [k for k in result.missing_keys
                   if not k.startswith("msa_embedder.rna_fm.")]
        if missing:
            raise RuntimeError(
                f"RhoFold+ checkpoint is missing {len(missing)} keys "
                f"(e.g. {missing[:3]}); refusing to train a partially loaded model"
            )
        metadata["rhofold_unexpected_keys"] = list(result.unexpected_keys)[:10]

    # 3. Language-model swap, which reinitialises rna_fm_reduction.
    if arm["rinalmo"]:
        if rinalmo_loader is None:
            raise ValueError(f"arm {arm_name} needs RiNALMo but no loader was given")
        rinalmo, info = rinalmo_loader(rinalmo_ckpt)
        report = swap_language_model(model, rinalmo, variant="giga", freeze=True)
        metadata["rinalmo"] = info
        metadata["language_model_swap"] = {
            "reinitialised": list(report.reinitialised),
            "confounded_with_pretrained": report.confounded_with_pretrained(),
            "frozen_params": report.frozen_params,
        }

    # 4. Reactivity conditioning, which renames the embedder's parameters.
    mode = arm["reactivity"]
    if mode not in (False, "learned"):
        raise SystemExit(
            f"arm reactivity mode {mode!r} is declared in ARMS but no "
            f"conditioning is built for it, so this arm would train as the "
            f"baseline and report a result indistinguishable from a_baseline. "
            f"Implement it in build_model before running this arm."
        )
    if arm["reactivity"] == "learned":
        model = ReactivityConditionedRhoFold(model, require_reactivity=True)
        metadata["conditioning"] = "learned, zero-initialised"

    # 5. Heads, then freezing.
    heads = torch.nn.ModuleDict()
    if arm["aux_heads"]:
        atom_pairs = tuple(bin_ranges) if bin_ranges else ATOM_PAIRS
        heads["distance"] = AuxDistHead(
            c_in=128, atom_pairs=atom_pairs, bin_ranges=bin_ranges
        )
        heads["lw"] = LWTypeHead(c_in=128)
        metadata["atom_pairs"] = list(atom_pairs)
        metadata["bin_ranges"] = bin_ranges

    # Freezing. Only the language model is frozen -- swap_language_model has
    # already done that, and RNA-FM ships frozen in RhoFold+'s own embedder.
    #
    # Every arm must fine-tune the same RhoFold+ parameters, or the arms are not
    # comparable. An earlier version froze everything outside "encoder.", which
    # left the baseline training 27.9M parameters and the learned-conditioning
    # arm 0.87M: a null result from that arm would have measured the handicap,
    # not the reactivity.
    def find_language_model(root):
        """Locate rna_fm however deeply the wrappers have nested it.

        Bare model:      msa_embedder.rna_fm
        Conditioned:     rhofold.msa_embedder.embedder.rna_fm
        The conditioner replaces msa_embedder with a wrapper holding the
        original at .embedder, so a fixed path reports 0 frozen parameters on
        the conditioned arms even though 651M are frozen.
        """
        node = getattr(root, "rhofold", root)
        embedder = getattr(node, "msa_embedder", None)
        while embedder is not None:
            candidate = getattr(embedder, "rna_fm", None)
            if candidate is not None:
                return candidate
            embedder = getattr(embedder, "embedder", None)
        return None

    language_model = find_language_model(model)
    frozen_lm = 0
    if language_model is not None:
        for param in language_model.parameters():
            param.requires_grad_(False)
            frozen_lm += param.numel()

    model.to(device)
    heads.to(device)

    def count(module, predicate):
        return sum(p.numel() for n, p in module.named_parameters() if predicate(n, p))

    encoder_params = count(model, lambda n, p: p.requires_grad and n.startswith("encoder."))
    model_params = count(model, lambda n, p: p.requires_grad and not n.startswith("encoder."))
    head_params = count(heads, lambda n, p: p.requires_grad)

    metadata["trainable_breakdown"] = {
        "rhofold": model_params,
        "reactivity_encoder": encoder_params,
        "heads": head_params,
        "frozen_language_model": frozen_lm,
    }
    metadata["trainable_params"] = model_params + encoder_params + head_params
    return model, heads, metadata


def real_factories(args):
    """Build the factories that produce the real RhoFold+ and RiNALMo."""
    def rhofold_factory():
        try:
            from rhofold.config import rhofold_config
            from rhofold.rhofold import RhoFold
        except ImportError as exc:  # clearer than a bare ModuleNotFoundError
            raise RuntimeError(
                "RhoFold+ is not importable. Clone it and install in place:\n"
                "  git clone --depth 1 https://github.com/ml4bio/RhoFold.git "
                "third_party/RhoFold\n"
                "  pip install -e third_party/RhoFold"
            ) from exc
        return RhoFold(rhofold_config)

    def rinalmo_loader(ckpt):
        from ..model.language_model import load_rinalmo
        return load_rinalmo(str(ckpt) if ckpt else None, variant="giga")

    return rhofold_factory, rinalmo_loader


def main(argv=None) -> int:
    args = parse_args(argv)
    ctx = distributed_context()
    set_seed(args.seed + ctx["rank"])

    run_dir = Path(args.out) / f"{args.arm}_fold{args.fold}_seed{args.seed}"
    outcome = {"status": "not started"}

    try:
        arm = arm_config(args.arm)  # fail fast on a typo, before anything expensive
        if ctx["rank"] == 0:
            run_dir.mkdir(parents=True, exist_ok=True)
            write_run_metadata(run_dir, {
                "arm": args.arm, **arm,
                "argv": vars(args), "world_size": ctx["world_size"],
                "started_at": time.time(),
            })
            print(f"[train] arm={args.arm} fold={args.fold} seed={args.seed} "
                  f"world_size={ctx['world_size']} out={run_dir}", flush=True)

        device = f"cuda:{ctx['local_rank']}" if torch.cuda.is_available() else "cpu"

        # Data first: a schema problem should fail before two checkpoints load.
        train_examples: list = []
        bin_ranges = None
        atom_pairs = TABLE_ATOM_PAIRS
        if args.chains and args.pairs:
            import pandas as pd

            bin_ranges = fit_bin_ranges_from_table(pd.read_parquet(args.pairs))
            atom_pairs = tuple(bin_ranges)
            # splits.parquet covers only the reactivity-joined subset (186
            # structures), so filtering the full annotation through it left 10.
            # Without --splits every annotated structure is used and a
            # deterministic fraction is held out by source id.
            train_examples, report = load_structures(
                args.chains, args.pairs, args.splits, fold=args.fold,
                part="train" if args.splits else None,
                max_len=args.max_len, atom_pairs=atom_pairs,
                holdout=args.holdout if not args.splits else 0.0,
                lw_negative_ratio=args.lw_negative_ratio,
                lw_min_separation=args.lw_min_separation,
                seed=args.seed,
            )
            if ctx["rank"] == 0:
                check = report.get("index_check", {})
                print(f"[data] {report['examples']} structures, "
                      f"{report['residues']:,} residues, "
                      f"base agreement {check.get('agreement', float('nan')):.1%}, "
                      f"pairs placed {report.get('pairs_placed', 0):,} / "
                      f"unplaced {report.get('pairs_unplaced', 0):,}, "
                      f"LW {report.get('lw_positives', 0):,} pairs / "
                      f"{report.get('lw_negatives', 0):,} negatives, "
                      f"skipped {report['skipped']}", flush=True)
            if not train_examples:
                raise RuntimeError(
                    f"no training structures survived the filters: {report}"
                )

        rhofold_factory, rinalmo_loader = real_factories(args)

        # Assemble the real model. This is the expensive validation: it loads
        # both checkpoints, performs the language-model swap and the
        # conditioning wrap in the enforced order, and reports what each step
        # reinitialised.
        model, heads, metadata = build_model(
            args.arm,
            rhofold_factory=rhofold_factory,
            rhofold_ckpt=args.rhofold_ckpt if args.rhofold_ckpt.exists() else None,
            rinalmo_loader=rinalmo_loader,
            rinalmo_ckpt=args.rinalmo_ckpt if args.rinalmo_ckpt.exists() else None,
            bin_ranges=bin_ranges,
            device=device,
        )
        if ctx["rank"] == 0:
            write_run_metadata(run_dir, {**metadata, "device": device,
                                        "world_size": ctx["world_size"]})
            breakdown = metadata["trainable_breakdown"]
            print(f"[train] assembled on {device}: "
                  f"{metadata['trainable_params']:,} trainable "
                  f"(rhofold {breakdown['rhofold']:,}, "
                  f"encoder {breakdown['reactivity_encoder']:,}, "
                  f"heads {breakdown['heads']:,}; "
                  f"frozen LM {breakdown['frozen_language_model']:,})", flush=True)
            swap = metadata.get("language_model_swap")
            if swap:
                print(f"[train] language-model swap reinitialised "
                      f"{swap['reinitialised']}; this arm is confounded with "
                      f"pretrained RhoFold+ unless compared against e_rinalmo_only",
                      flush=True)

        if args.dry_run:
            print("[train] dry run: model assembled, no steps executed", flush=True)
            outcome = {"status": "dry-run"}
            return 0

        # ---- training ----
        optimizer = torch.optim.AdamW(
            [p for p in list(model.parameters()) + list(heads.parameters())
             if p.requires_grad],
            lr=args.lr, weight_decay=0.01,
        )

        start = TrainState()
        if args.resume:
            found = latest_checkpoint(run_dir)
            if found is not None:
                start, _ = load_checkpoint(found, model=model, optimizer=optimizer,
                                           heads=heads, map_location=device)
                print(f"[train] resumed from {found.name} at step {start.step}",
                      flush=True)

        if ctx["distributed"]:
            torch.distributed.init_process_group(backend="nccl")
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[ctx["local_rank"]],
                find_unused_parameters=True,  # heads read a tapped tensor
            )

        state = start
        began = time.time()
        interrupted_by = None
        # Derive the epoch from the step count rather than trusting
        # state.epoch, which records the epoch that was running: resuming from
        # it re-ran a completed epoch (8 steps became 12). Integer division
        # also restarts a partially completed epoch, which is what we want
        # after a preemption.
        steps_per_epoch = max(1, len(train_examples))
        first_epoch = state.step // steps_per_epoch
        if first_epoch >= args.epochs and ctx["rank"] == 0:
            print(f"[train] already at epoch {first_epoch} of {args.epochs}; "
                  "nothing to do", flush=True)
        with PreemptionGuard() as guard:
            for epoch in range(first_epoch, args.epochs):
                state.epoch = epoch
                order = list(range(len(train_examples)))
                random.Random(args.seed + epoch).shuffle(order)
                for position in order:
                    if guard.triggered:
                        interrupted_by = guard.signal_name
                        print(f"[train] {guard.signal_name} at step {state.step}; "
                              "checkpointing", flush=True)
                        break
                    batch = collate([train_examples[position]], atom_pairs=atom_pairs)
                    logged = train_step(
                        model, heads, batch, optimizer, arm=arm,
                        precision=args.precision, device=device,
                        forward_mode=args.forward,
                    )
                    state.step += 1
                    state.samples_seen += 1
                    if state.step % 20 == 0 and ctx["rank"] == 0:
                        print(f"[train] epoch {epoch} step {state.step} "
                              f"loss {logged['total']:.4f} "
                              f"lw {logged['lw']:.4f} L={batch['length']}",
                              flush=True)
                    if (state.step % args.checkpoint_every == 0
                            and ctx["rank"] == 0):
                        state.wall_seconds = time.time() - began
                        save_checkpoint(run_dir / f"ck_{state.step}.pt", model=model,
                                        optimizer=optimizer, state=state, heads=heads,
                                        config={"arm": args.arm, **vars(args)})
                if guard.triggered:
                    break

        if ctx["rank"] == 0:
            state.wall_seconds = time.time() - began
            save_checkpoint(run_dir / f"ck_{state.step}.pt", model=model,
                            optimizer=optimizer, state=state, heads=heads,
                            config={"arm": args.arm, **vars(args)})
            print(f"[train] {'interrupted' if interrupted_by else 'finished'} "
                  f"at step {state.step} ({state.wall_seconds / 60:.1f} min)",
                  flush=True)

        # A signal-interrupted run is not a finished run. Treating it as one
        # meant that sending SIGTERM to restart a job stopped the whole
        # instance: the guard broke the loop, the function returned 0, and the
        # finally block shut the box down, killing the SSH session with it.
        # A spot preemption is the exception -- there the instance is being
        # reclaimed regardless, so stopping it changes nothing.
        if interrupted_by:
            outcome = {"status": f"interrupted by {interrupted_by} at step "
                                 f"{state.step}", "keep_instance": True}
        else:
            outcome = {"status": f"completed at step {state.step}"}
        return 0
    finally:
        if ctx["rank"] == 0:
            result = stop_when_done(
                not args.no_stop_when_done and not outcome.get("keep_instance"),
                reason=f"{args.arm} fold{args.fold} seed{args.seed}: {outcome['status']}",
            )
            try:
                (run_dir / "shutdown.json").write_text(json.dumps(result, indent=2))
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
