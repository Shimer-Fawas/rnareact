#!/usr/bin/env bash
# Download the pretrained weights. Run on the GPU box: HuggingFace and Zenodo
# are not reachable from the analysis container.
#
#   bash env/fetch_weights.sh [TARGET_DIR]    # default ./pretrained
#
# URLs are taken from the upstream READMEs:
#   RhoFold+  ml4bio/RhoFold
#   RiNALMo   lbcb-sci/RiNALMo
set -euo pipefail

TARGET="${1:-pretrained}"
mkdir -p "$TARGET"

RHOFOLD_URL="https://huggingface.co/cuhkaih/rhofold/resolve/main/rhofold_pretrained_params.pt"
RINALMO_URL="https://zenodo.org/records/15043668/files/rinalmo_giga_pretrained.pt"

fetch() {
  local url="$1" out="$2"
  if [[ -s "$out" ]]; then
    echo "already present, skipping: $out"
    return 0
  fi
  echo "fetching $(basename "$out")"
  # --continue so a dropped transfer resumes instead of restarting; these are
  # multi-hundred-MB files.
  if ! curl -fL --retry 5 --retry-delay 5 --continue-at - -o "$out.part" "$url"; then
    echo "FAILED: $url" >&2
    echo "If this is a network restriction rather than a bad URL, download it in" >&2
    echo "a browser and place it at $out" >&2
    return 1
  fi
  mv "$out.part" "$out"
}

fetch "$RHOFOLD_URL" "$TARGET/RhoFold_pretrained.pt"
fetch "$RINALMO_URL" "$TARGET/rinalmo_giga_pretrained.pt"

echo
echo "sizes:"
ls -lh "$TARGET"/*.pt
echo
echo "sha256 (record these in the run config):"
sha256sum "$TARGET"/*.pt
echo
echo "Next: python -m pytest tests/test_smoke.py -v"
