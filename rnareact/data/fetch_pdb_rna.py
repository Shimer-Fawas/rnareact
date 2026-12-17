"""Collect RNA-only structures from the PDB.

Two steps, deliberately separated because they have different network needs:

* ``search`` queries search.rcsb.org for entries that contain RNA and no
  protein or DNA. This host is blocked from some sandboxes.
* ``download`` pulls mmCIF files from files.rcsb.org, which is reachable
  almost everywhere.

So you can run ``search`` once, commit the id list, and re-run ``download``
anywhere.

    python -m rnareact.data.fetch_pdb_rna search  --out data/pdb_rna_ids.txt
    python -m rnareact.data.fetch_pdb_rna download --ids data/pdb_rna_ids.txt \
        --out data/structures
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
FILE_URL = "https://files.rcsb.org/download/{pdb_id}.cif"

#: Entries must contain RNA and must not contain protein or DNA. Resolution is
#: bounded because the auxiliary heads regress interatomic distances, and a
#: 4 A structure does not pin a base-pair geometry well enough to supervise on.
DEFAULT_MAX_RESOLUTION = None   # off: see _query for why
DEFAULT_MIN_LENGTH = 15
DEFAULT_MAX_LENGTH = 1000


def _query(
    max_resolution: float | None, min_length: int, max_length: int
) -> dict:
    """RNA-containing, protein-free, DNA-free entries within the size window.

    ``max_resolution`` is off by default. Filtering on it here would silently
    drop every NMR entry, which carry no resolution value and which Melfi et al.
    relied on heavily -- their whole benchmark is NMR structures. Resolution is
    better applied at the join step, once you can see how much of the reactivity
    intersection it would cost. When a bound is given, NMR entries are kept
    explicitly.
    """
    nodes: list[dict] = [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_RNA",
                        "operator": "greater",
                        "value": 0,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                        "operator": "equals",
                        "value": 0,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_DNA",
                        "operator": "equals",
                        "value": 0,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.deposited_polymer_monomer_count",
                        "operator": "range",
                        "value": {"from": min_length, "to": max_length},
                    },
                },
    ]
    if max_resolution is not None:
        nodes.append({
            "type": "group",
            "logical_operator": "or",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": max_resolution,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.experimental_method",
                        "operator": "exact_match",
                        "value": "NMR",
                    },
                },
            ],
        })
    return {
        "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": 10000},
            "results_verbosity": "compact",
        },
    }


def search(args: argparse.Namespace) -> int:
    payload = _query(args.max_resolution, args.min_length, args.max_length)
    resp = requests.post(SEARCH_URL, json=payload, timeout=120)
    if resp.status_code == 204:
        print("search returned no hits", file=sys.stderr)
        return 1
    resp.raise_for_status()
    body = resp.json()
    ids = body.get("result_set", [])
    if ids and isinstance(ids[0], dict):          # verbose form
        ids = [r["identifier"] for r in ids]
    ids = sorted({str(i).upper() for i in ids})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(ids) + "\n")
    print(f"{len(ids)} RNA-only entries -> {out}")
    if args.manifest:
        Path(args.manifest).write_text(
            json.dumps(
                {
                    "query": payload,
                    "n_results": len(ids),
                    "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
                indent=2,
            )
        )
    return 0


def download(args: argparse.Namespace) -> int:
    ids = [
        line.strip().upper()
        for line in Path(args.ids).read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    got = skipped = failed = 0
    for n, pdb_id in enumerate(ids, 1):
        dest = out_dir / f"{pdb_id.lower()}.cif"
        if dest.exists() and dest.stat().st_size > 0:
            skipped += 1
            continue
        try:
            r = session.get(FILE_URL.format(pdb_id=pdb_id), timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
            got += 1
        except Exception as exc:                  # noqa: BLE001 - report and continue
            failed += 1
            print(f"  {pdb_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
        if n % 100 == 0:
            print(f"  {n}/{len(ids)}  got={got} skipped={skipped} failed={failed}")
        time.sleep(args.delay)
    print(f"done: {got} downloaded, {skipped} already present, {failed} failed")
    return 1 if failed and not got else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("search", help="query RCSB for RNA-only entry ids")
    s.add_argument("--out", default="data/pdb_rna_ids.txt")
    s.add_argument("--manifest", default="data/pdb_rna_search.json")
    s.add_argument("--max-resolution", type=float, default=DEFAULT_MAX_RESOLUTION,
                   help="optional resolution bound in angstrom; NMR entries are "
                        "kept regardless. Off by default.")
    s.add_argument("--min-length", type=int, default=DEFAULT_MIN_LENGTH)
    s.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    s.set_defaults(func=search)

    d = sub.add_parser("download", help="fetch mmCIF files for an id list")
    d.add_argument("--ids", default="data/pdb_rna_ids.txt")
    d.add_argument("--out", default="data/structures")
    d.add_argument("--delay", type=float, default=0.1, help="seconds between requests")
    d.set_defaults(func=download)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
