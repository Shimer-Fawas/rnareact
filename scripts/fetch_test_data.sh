#!/usr/bin/env bash
# Structures the test suite validates against. Small, and files.rcsb.org is
# reachable from everywhere we run.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../tests/data" && pwd)"
for ID in 1EHZ 157D 1QZA 1Y26; do
  OUT="${DIR}/$(echo "${ID}" | tr '[:upper:]' '[:lower:]').cif"
  [[ -f "${OUT}" ]] && { echo "have ${OUT}"; continue; }
  echo "fetching ${ID}"
  curl -fsSL "https://files.rcsb.org/download/${ID}.cif" -o "${OUT}"
done
