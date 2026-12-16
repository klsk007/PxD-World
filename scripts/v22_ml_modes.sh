#!/bin/bash
# Place beside v22_ml_modes.py in PxD_EPC/v22/phonons/scripts on hpc-cluster.
set -eo pipefail
cd "$(dirname "$0")"/..
if [[ ${1:-} != worker ]]; then
    jsub -q gpu -n 8 -gpgpu 1 -R 'span[hosts=1]' -J v22_phonons \
        -o "$PWD/phonons.%J.out" -e "$PWD/phonons.%J.err" \
        bash "$PWD/scripts/v22_ml_modes.sh" worker "$@" </dev/null
    exit
fi
shift
root="$PWD"
source "$HOME/running/UniversalModel_al_eden_20261120/activate.sh"
cd "$root"
X="$HOME/running/Gemini_xbridge"
EQ="$HOME/running/eqv3_nep_v1"
export PYTHONPATH="$PWD/../../pxd_world_v21_supercond/src:$X/release_v211check/wheel_test:$HOME/running/pxd_v1check.6bgbpd5y/native:$EQ/src_repo/src:$EQ/src_repo:$HOME/running/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval:$X:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
echo "Host $(hostname) on $(date)"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader
exec "$EQ/venv/bin/python" -u scripts/v22_ml_modes.py "$@"
