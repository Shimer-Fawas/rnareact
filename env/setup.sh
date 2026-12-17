#!/usr/bin/env bash
# rnareact environment setup.
#
#   bash env/setup.sh          # phase 1-3: data pipeline only, CPU, ~2 GB
#   bash env/setup.sh --gpu    # adds torch, RhoFold+, RiNALMo and weights
#
# Run it from inside the repo, on the Linux filesystem (not /mnt/c).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="${REPO_ROOT}/third_party"
WEIGHTS="${REPO_ROOT}/weights"
GET_WEIGHTS=0
WANT_GPU=0
for arg in "$@"; do
  case "${arg}" in
    --gpu)        WANT_GPU=1; GET_WEIGHTS=1 ;;
    --weights)    GET_WEIGHTS=1 ;;
    --no-weights) GET_WEIGHTS=0 ;;
    *) echo "unknown option: ${arg}" >&2; exit 2 ;;
  esac
done

echo "== rnareact setup =="
echo "repo: ${REPO_ROOT}"
case "${REPO_ROOT}" in
  /mnt/[a-z]/*)
    echo
    echo "WARNING: this repo is on a Windows drive mounted into WSL."
    echo "File I/O across that boundary is roughly 10-20x slower, which matters"
    echo "once you download a few thousand mmCIF files. Move it to the Linux"
    echo "filesystem first:   mv '${REPO_ROOT}' ~/rnareact && cd ~/rnareact"
    echo
    read -r -p "Continue anyway? [y/N] " reply
    [[ "${reply}" == "y" || "${reply}" == "Y" ]] || exit 1
    ;;
esac

# ---------------------------------------------------------------- conda env
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found on PATH." >&2
  echo "If you just installed miniforge, load it into this shell first:" >&2
  echo '  source "$HOME/miniforge3/etc/profile.d/conda.sh"' >&2
  echo "or make it permanent with:  \$HOME/miniforge3/bin/conda init bash" >&2
  exit 1
fi

if conda env list | awk '{print $1}' | grep -qx 'rnareact'; then
  echo "-- conda env 'rnareact' exists; updating"
  conda env update -n rnareact -f "${REPO_ROOT}/env/environment.yml" --prune
else
  echo "-- creating conda env 'rnareact' (a few minutes)"
  conda env create -f "${REPO_ROOT}/env/environment.yml"
fi

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate rnareact
echo "-- python: $(python --version)  at $(command -v python)"

# Barnaba provides Leontis-Westhof annotation for annotate_pairs. It is
# installed on its own so that a failure here does not cost the environment.
echo "-- installing barnaba (optional, for LW annotation)"
# --no-deps is essential: barnaba declares numpy, scipy, mdtraj, scikit-learn
# and future, all already present from conda. Without it, pip resolves those
# afresh and will happily replace conda's numpy 1.26 with numpy 2.x, breaking
# the ABI of every conda binary in the env.
if pip install --quiet --no-deps barnaba 2>/dev/null \
   && pip install --quiet future scikit-learn 2>/dev/null; then
  echo "   barnaba: $(python -c 'import barnaba; print(getattr(barnaba, "__version__", "installed"))' 2>/dev/null || echo installed)"
else
  echo "   WARNING: barnaba did not install." >&2
  echo "   annotate_pairs then needs x3dna-dssr for Leontis-Westhof families;" >&2
  echo "   without either, only the interaction network is available and" >&2
  echo "   INF-nwc cannot be computed. Retry with:" >&2
  echo "     conda install -n rnareact -c conda-forge mdtraj && pip install barnaba" >&2
fi

if [[ "${WANT_GPU}" == "1" ]]; then
  echo "-- installing GPU extras"
  pip install -r "${REPO_ROOT}/env/requirements-gpu.txt"
  python "${REPO_ROOT}/scripts/report_gpus.py"
else
  echo "-- skipping GPU extras (pass --gpu when you reach the training steps)"
fi

# ------------------------------------------------------------- third-party
# USalign is needed for the orphan split (all-vs-all TM-align), so it is always
# built. RhoFold+ and RiNALMo are only needed for training.
mkdir -p "${THIRD_PARTY}"
clone_or_pull () {  # $1 url  $2 dir  $3 pinned-ref
  local url="$1" dir="${THIRD_PARTY}/$2" ref="${3:-}"
  if [[ -d "${dir}/.git" ]]; then
    echo "-- $2: present, fetching"
    git -C "${dir}" fetch --quiet --all || true
  else
    echo "-- $2: cloning"
    git clone --quiet "${url}" "${dir}"
  fi
  if [[ -n "${ref}" ]]; then
    git -C "${dir}" checkout --quiet "${ref}"
    echo "   pinned at ${ref}"
  fi
}

clone_or_pull https://github.com/pylelab/USalign.git   USalign
clone_or_pull https://github.com/marcellszi/rna3db.git rna3db
if [[ "${WANT_GPU}" == "1" ]]; then
  clone_or_pull https://github.com/ml4bio/RhoFold.git   RhoFold
  clone_or_pull https://github.com/lbcb-sci/RiNALMo.git RiNALMo
fi

if [[ ! -x "${THIRD_PARTY}/USalign/USalign" ]]; then
  echo "-- building USalign"
  make -C "${THIRD_PARTY}/USalign" USalign >/dev/null
fi
if [[ -x "${THIRD_PARTY}/USalign/USalign" ]]; then
  echo "   USalign built at third_party/USalign/USalign"
else
  echo "   WARNING: USalign did not build; the orphan split needs it" >&2
fi

if [[ "${WANT_GPU}" == "1" ]]; then
  if [[ -f "${THIRD_PARTY}/RiNALMo/setup.py" || -f "${THIRD_PARTY}/RiNALMo/pyproject.toml" ]]; then
    pip install -e "${THIRD_PARTY}/RiNALMo" --no-deps --quiet
    echo "   RiNALMo installed (editable, no deps)"
  fi
fi

pip install -e "${REPO_ROOT}" --no-deps --quiet
echo "   rnareact installed (editable)"

# ----------------------------------------------------------------- weights
if [[ "${GET_WEIGHTS}" == "1" ]]; then
  mkdir -p "${WEIGHTS}"
  if [[ ! -f "${WEIGHTS}/rinalmo_giga_pretrained.pt" ]]; then
    echo "-- fetching RiNALMo-650M weights (2.6 GB)"
    wget -q --show-progress -O "${WEIGHTS}/rinalmo_giga_pretrained.pt" \
      "https://zenodo.org/records/15043668/files/rinalmo_giga_pretrained.pt?download=1" \
      || {
        rm -f "${WEIGHTS}/rinalmo_giga_pretrained.pt"
        echo "   download failed. Fetch it by hand from" >&2
        echo "   https://zenodo.org/records/15043668 into ${WEIGHTS}/" >&2
      }
  fi
  if [[ ! -f "${WEIGHTS}/RhoFold_pretrained.pt" ]]; then
    echo "-- RhoFold+ checkpoint: see third_party/RhoFold/README.md for the link,"
    echo "   then place RhoFold_pretrained.pt in ${WEIGHTS}/"
  fi
fi

# ------------------------------------------------------------ self-check
# Verify here rather than leaving it to the user: every failure in this repo so
# far has been an environment problem that only showed up two commands later.
echo
echo "== verifying =="
bash "${REPO_ROOT}/scripts/fetch_test_data.sh"

VERIFY_OK=1
python "${REPO_ROOT}/scripts/doctor.py" || VERIFY_OK=0
echo
if python -m pytest "${REPO_ROOT}/tests" -q --no-header; then
  echo "   tests: pass"
else
  echo "   tests: FAILED" >&2
  VERIFY_OK=0
fi

echo
if [[ "${VERIFY_OK}" == "1" ]]; then
  echo "== setup done and verified =="
  echo "Next:  conda activate rnareact && bash scripts/phase1_structures.sh"
else
  echo "== setup finished with problems ==" >&2
  echo "Read the doctor output above before running anything else." >&2
  exit 1
fi
