#!/bin/bash
# Submit from the superconductor benchmark root on hpc-cluster.
set -eo pipefail
cd "$(dirname "$0")"/..
if [[ ${1:-} != worker ]]; then
    mkdir -p phonons logs
    hosts=()
    if [[ -n ${PXD_PHONON_HOSTS:-} ]]; then hosts=(-m "$PXD_PHONON_HOSTS"); fi
    jsub -q gpu -n 8 -gpgpu 1 -R 'span[hosts=1]' "${hosts[@]}" -J pxd_phonons \
        -o "$PWD/logs/phonons.%J.out" -e "$PWD/logs/phonons.%J.err" \
        bash "$PWD/scripts/run_realspace_phonons.sh" worker "$@" </dev/null
    exit
fi
shift
root="$PWD"
source "$HOME/running/UniversalModel_al_eden_20261120/activate.sh"
cd "$root"
X="$HOME/running/Gemini_xbridge"
EQ="$HOME/running/eqv3_nep_v1"
export PYTHONPATH="$PWD/src:$PWD/scripts:$X/release_v211check/wheel_test:$HOME/running/pxd_v1check.6bgbpd5y/native:$EQ/src_repo/src:$EQ/src_repo:$HOME/running/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval:$X:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "Host $(hostname) on $(date)"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader
exec "$EQ/venv/bin/python" -u scripts/run_realspace_phonons.py "$@"
