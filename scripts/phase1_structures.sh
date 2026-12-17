#!/usr/bin/env bash
# Phase 1: build the structure side of the benchmark. CPU only, no GPU needed.
# Expect 1-3 hours, most of it in annotate_pairs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ANNOTATOR="${ANNOTATOR:-barnaba}"   # or dssr, if x3dna-dssr is on PATH

# Fail with a useful message rather than "pytest: command not found".
if [[ "${CONDA_DEFAULT_ENV:-}" != "rnareact" ]]; then
  echo "ERROR: the 'rnareact' conda env is not active (current: ${CONDA_DEFAULT_ENV:-none})." >&2
  echo >&2
  if conda env list 2>/dev/null | awk '{print $1}' | grep -qx 'rnareact'; then
    echo "  It exists. Activate it and re-run:" >&2
    echo "    conda activate rnareact" >&2
    echo "    bash scripts/phase1_structures.sh" >&2
  else
    echo "  It does not exist yet. Create it first:" >&2
    echo "    bash env/setup.sh" >&2
    echo "    conda activate rnareact" >&2
    echo "    bash scripts/phase1_structures.sh" >&2
  fi
  exit 1
fi

for tool in pytest python; do
  command -v "${tool}" >/dev/null 2>&1 || { echo "ERROR: ${tool} not on PATH" >&2; exit 1; }
done

echo "== 1/4  test suite =="
pytest tests/ -q

echo "== 2/4  RCSB search for RNA-only entries =="
python -m rnareact.data.fetch_pdb_rna search --out data/pdb_rna_ids.txt
wc -l < data/pdb_rna_ids.txt | xargs echo "   entries found:"

echo "== 3/4  download mmCIF files =="
python -m rnareact.data.fetch_pdb_rna download \
    --ids data/pdb_rna_ids.txt --out data/structures
du -sh data/structures

echo "== 4/4  annotate base pairs (annotator=${ANNOTATOR}) =="
echo "-- smoke test on 20 structures first"
python -m rnareact.data.annotate_pairs \
    --structures data/structures \
    --out data/pairs_smoke.parquet \
    --annotator "${ANNOTATOR}" \
    --limit 20
echo "-- smoke test passed; annotating all structures"
python -m rnareact.data.annotate_pairs \
    --structures data/structures \
    --out data/pairs.parquet \
    --annotator "${ANNOTATOR}"

echo
echo "== phase 1 done =="
python - <<'PY'
import sys
from pathlib import Path
import pandas as pd

out = Path("data/pairs.parquet")
if not out.exists():
    print("data/pairs.parquet was not written -- annotation failed", file=sys.stderr)
    sys.exit(1)

df = pd.read_parquet(out)
if df.empty:
    print("data/pairs.parquet is empty: no pairs were annotated.", file=sys.stderr)
    print("Run python scripts/doctor.py, then re-run step 4 alone:", file=sys.stderr)
    print("  python -m rnareact.data.annotate_pairs --structures data/structures \\",
          file=sys.stderr)
    print("      --out data/pairs.parquet --annotator barnaba --limit 20",
          file=sys.stderr)
    sys.exit(1)

print(f"pairs: {len(df):,}   structures: {df['source'].nunique():,}")
inter = int(df["inter_chain"].sum()) if "inter_chain" in df else 0
print(f"inter-chain pairs: {inter:,} ({inter / max(len(df), 1):.1%})")
print(f"typed with an LW family: {(df['lw'] != '').mean():.1%}")
typed = df.loc[df['lw'] != '', 'lw']
if len(typed):
    print("\ntop LW families:")
    print(typed.value_counts().head(12).to_string())
mism = df.loc[df['deenalattha_pair'] != '', 'deenalattha_pair']
print("\nDeenalattha mismatch pairs available for regression:",
      f"{len(mism):,} of {len(df):,}")
if len(mism):
    print(mism.value_counts().to_string())
PY
