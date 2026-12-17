#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
if [[ $1 == submit ]]; then
    name=$2
    shift 2
    mkdir -p logs
    jsub -q gpu -n 8 -gpgpu '1 gmem=26000' -R 'span[hosts=1]' -J "$name" \
        -o "$PWD/logs/$name.%J.out" -e "$PWD/logs/$name.%J.err" \
        bash "$PWD/gpu.sh" "$@" </dev/null
    exit
fi
[[ $(hostname) != login* ]] || exit 2
work=$PWD
source "$HOME/running/UniversalModel_al_eden_20261120/activate.sh"
cd "$work"
X="$HOME/running/Gemini_xbridge"
EQ="$HOME/running/eqv3_nep_v1"
EP="$PWD/../v22/epc"
export PYTHONPATH="$PWD/src:$PWD/scripts:$EP/src:$EP/scripts:$X/release_v211check/wheel_test:$HOME/running/pxd_v1check.6bgbpd5y/native:$EQ/src_repo/src:$EQ/src_repo:$HOME/running/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval:$X:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "$(date) $(hostname) $*"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader
exec "$EQ/venv/bin/python" -u "$@"
