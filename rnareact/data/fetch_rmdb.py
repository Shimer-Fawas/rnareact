"""Fetch RNA Mapping Database entries.

RMDB's Django site was retired in 2026. The archive is now a static GitHub
Pages mirror: entry metadata lives as Markdown with YAML front matter in
``DasLab/rmdb.github.io``, and every RDAT file is a GitHub Release asset split
across five subcategory releases (``data-rna-structures``,
``data-riboswitches``, ``data-general``, ``data-eterna``, ``data-puzzle``).

So there is no API to guess at. Each entry's front matter declares its own
``rdat:`` download URL, which is what this module uses -- a URL read from the
data rather than a pattern we assume.

Subcommands:

``catalogue``  clone or read the repository and tabulate every entry
``fetch``      download the RDAT files the catalogue points at
``ingest``     parse downloaded RDATs into one normalised reactivity table
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_URL = "https://github.com/DasLab/rmdb.github.io"

#: Probes that give per-nucleotide reactivity. Entries without one of these are
#: a different measurement: MOHCA and its relatives are through-space cleavage
#: experiments whose values are raw counts over pairs of positions, not a
#: reactivity per residue, and "nomod"/"none" are no-modifier controls.
ONE_DIMENSIONAL_PROBES = frozenset({
    "dms", "1m7", "shape", "bzcn", "2a3", "cmct", "nmia", "ddtp", "thf",
})


def _front_matter(path: Path) -> str:
    text = path.read_text(errors="replace")
    if not text.startswith("---"):
        return ""
    end = text.find("\n---", 3)
    return text[3:end if end > 0 else len(text)]


def _scalar(fm: str, key: str) -> str:
    m = re.search(rf'^{key}:\s*"?([^"\n]*)"?\s*$', fm, re.M)
    return m.group(1).strip() if m else ""


def _list_field(fm: str, key: str) -> list[str]:
    m = re.search(rf"{key}:\s*\[([^\]]*)\]", fm)
    if not m:
        return []
    return [x for x in re.findall(r'"([^"]*)"', m.group(1)) if x]


def ensure_repo(repo: Path, *, update: bool = False) -> Path:
    """Clone the RMDB mirror if it is not already present."""
    if (repo / "_entries").is_dir():
        if update:
            subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"],
                           check=False)
        return repo
    repo.parent.mkdir(parents=True, exist_ok=True)
    print(f"cloning {REPO_URL} -> {repo}")
    subprocess.run(
        ["git", "clone", "--depth", "1", REPO_URL, str(repo)],
        check=True,
    )
    return repo


def build_catalogue(repo: Path) -> "list[dict]":
    """One record per RMDB entry, from the repository's own front matter."""
    entries = sorted((repo / "_entries").glob("*.md"))
    if not entries:
        raise SystemExit(f"no entries under {repo / '_entries'}")
    out = []
    for p in entries:
        fm = _front_matter(p)
        url = _scalar(fm, "rdat")
        release = ""
        if "/releases/download/" in url:
            release = url.split("/releases/download/")[1].split("/")[0]
        modifiers = _list_field(fm, "modifier")
        count = _scalar(fm, "construct_count")
        out.append({
            "rmdb_id": _scalar(fm, "rmdb_id") or p.stem,
            "name": _scalar(fm, "name"),
            "category": _scalar(fm, "category"),
            "sequence": _scalar(fm, "sequence"),
            "structure": _scalar(fm, "structure"),
            "offset": int(_scalar(fm, "offset") or 0),
            "construct_count": int(count) if count.isdigit() else 0,
            "modifiers": ";".join(modifiers),
            "one_dimensional": any(m.lower() in ONE_DIMENSIONAL_PROBES
                                   for m in modifiers),
            "release": release,
            "rdat_url": url,
        })
    return out


def download(records: "list[dict]", dest: Path, *, retries: int = 3) -> tuple[int, int]:
    """Download each record's RDAT. Returns (downloaded, failed)."""
    dest.mkdir(parents=True, exist_ok=True)
    done = failed = 0
    for n, rec in enumerate(records, 1):
        url = rec.get("rdat_url") or ""
        if not url:
            failed += 1
            continue
        target = dest / f"{rec['rmdb_id']}.rdat"
        if target.exists() and target.stat().st_size:
            continue
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "rnareact/1.0"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    target.write_bytes(resp.read())
                done += 1
                break
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt == retries - 1:
                    print(f"  {rec['rmdb_id']}: {exc}", file=sys.stderr)
                    failed += 1
                else:
                    time.sleep(2 ** attempt)
        if n % 50 == 0:
            print(f"  {n}/{len(records)} ({done} fetched, {failed} failed)",
                  flush=True)
    return done, failed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("catalogue", help="tabulate every RMDB entry")
    c.add_argument("--repo", default="data/rmdb.github.io")
    c.add_argument("--out", default="data/rmdb_catalogue.parquet")
    c.add_argument("--update", action="store_true")

    f = sub.add_parser("fetch", help="download RDAT files")
    f.add_argument("--catalogue", default="data/rmdb_catalogue.parquet")
    f.add_argument("--dest", default="data/rdat")
    f.add_argument("--one-dimensional", action="store_true",
                   help="only entries whose modifier gives per-nucleotide "
                        "reactivity, skipping MOHCA and other through-space "
                        "experiments and no-modifier controls")
    f.add_argument("--max-constructs", type=int, default=0,
                   help="skip entries with more constructs than this "
                        "(0 = no limit); the Ribonanza libraries run to "
                        "hundreds of thousands")
    f.add_argument("--limit", type=int, default=0)

    i = sub.add_parser("ingest", help="parse RDATs into one reactivity table")
    i.add_argument("--rdat", default="data/rdat")
    i.add_argument("--out", default="data/reactivity.parquet")
    i.add_argument("--scheme", default="boxplot",
                   choices=["boxplot", "two_eight", "none"])
    i.add_argument("--keep-all-traces", action="store_true",
                   help="keep read counts, error traces and no-modifier "
                        "controls too. Off by default: a DATA-dialect entry "
                        "interleaves all of them with the reactivity.")

    args = ap.parse_args(argv)
    import pandas as pd

    if args.cmd == "catalogue":
        repo = ensure_repo(Path(args.repo), update=args.update)
        df = pd.DataFrame(build_catalogue(repo))
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        (df.to_parquet if out.suffix == ".parquet" else df.to_csv)(
            out, index=False)
        print(f"{len(df)} entries -> {out}")
        print(f"  with a 1D reactivity probe: {int(df['one_dimensional'].sum())}")
        print(f"  single-construct entries:   {int((df['construct_count'] == 1).sum())}")
        print("\nreleases:")
        print(df["release"].value_counts().to_string())
        return 0

    if args.cmd == "fetch":
        cat = Path(args.catalogue)
        if not cat.exists():
            sys.exit(f"{cat} not found -- run the catalogue subcommand first")
        df = pd.read_parquet(cat) if cat.suffix == ".parquet" else pd.read_csv(cat)
        if args.one_dimensional:
            df = df[df["one_dimensional"]]
        if args.max_constructs:
            df = df[df["construct_count"] <= args.max_constructs]
        if args.limit:
            df = df.head(args.limit)
        print(f"fetching {len(df)} entries -> {args.dest}")
        done, failed = download(df.to_dict("records"), Path(args.dest))
        print(f"done: {done} downloaded, {failed} failed")
        return 1 if failed and not done else 0

    if args.cmd == "ingest":
        from .normalize import normalization_factor
        from .rdat import parse_rdat

        import numpy as np

        files = sorted(Path(args.rdat).glob("*.rdat"))
        if not files:
            sys.exit(f"no .rdat files under {args.rdat}")
        rows, failures = [], []
        skipped: dict[str, int] = {}
        for n, p in enumerate(files, 1):
            try:
                entry = parse_rdat(p)
                for trace in entry.traces:
                    if not len(trace.reactivity) or not entry.sequence:
                        continue
                    if not args.keep_all_traces:
                        if trace.kind in {"error", "reads"}:
                            skipped[trace.kind] = skipped.get(trace.kind, 0) + 1
                            continue
                        if trace.is_background:
                            skipped["background"] = skipped.get("background", 0) + 1
                            continue
                    values = entry.reactivity_on_sequence(trace)
                    factor = 1.0
                    if args.scheme != "none":
                        factor = normalization_factor(values, scheme=args.scheme)
                    rows.append({
                        "rmdb_id": p.stem,
                        "trace": trace.index,
                        "name": entry.name,
                        "probe": entry.probe_for(trace),
                        "probe_qualifier": entry.probe_qualifier_for(trace),
                        "conditions": ";".join(entry.conditions_for(trace)),
                        "datatype": trace.datatype,
                        "kind": trace.kind,
                        "replicate": ";".join(trace.annotations.get("id", [])),
                        "sequence": entry.sequence,
                        "offset": entry.offset,
                        "reactivity": (values / factor if factor else values).tolist(),
                        "coverage": float(np.isfinite(values).mean()),
                        "norm_factor": float(factor),
                    })
            except Exception as exc:  # noqa: BLE001
                failures.append((p.name, f"{type(exc).__name__}: {exc}"))
            if n % 100 == 0:
                print(f"  {n}/{len(files)} files, {len(rows)} traces", flush=True)
        df = pd.DataFrame(rows)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        (df.to_parquet if out.suffix == ".parquet" else df.to_csv)(out, index=False)
        print(f"{len(df)} traces from {df['rmdb_id'].nunique() if len(df) else 0} "
              f"entries -> {out}")
        if skipped:
            print("  skipped: " + ", ".join(f"{v} {k}" for k, v in
                                            sorted(skipped.items())))
        if len(df):
            print("\nprobes:")
            print(df["probe"].value_counts().head(12).to_string())
            print("\ntrace kinds:")
            print(df["kind"].value_counts().to_string())
        if failures:
            print(f"\n{len(failures)} files failed; first few:", file=sys.stderr)
            for name, err in failures[:5]:
                print(f"  {name}: {err}", file=sys.stderr)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
