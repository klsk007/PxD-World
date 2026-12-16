#!/bin/bash
# Run from the experiment root under jsub. No walltime or timeout wrapper.
set -eo pipefail
cd "$(dirname "$0")/.."
py="$HOME/running/eqv3_nep_v1/venv/bin/python"
if [[ $1 == submit ]]; then
    shift
    name=$1
    shift
    mkdir -p logs
    jsub -q gpu -n 16 -gpgpu 1 -R 'span[hosts=1]' -J "$name" \
        -o "$PWD/logs/$name.%J.out" -e "$PWD/logs/$name.%J.err" \
        bash "$PWD/scripts/supercond.sh" "$@" </dev/null
    exit
fi
[[ $(hostname) != login* ]] || exit 2
if [[ $1 == supercond_vasp.py || $1 == supercond_probe.py || ( $1 == supercond_folded.py && $2 == vasp ) ]]; then
    source /etc/profile.d/modules.sh
    module load mkl mpi vasp.6.3.2_intel
    export I_MPI_PIN=0
else
    work=$PWD
    source "$HOME/running/UniversalModel_al_eden_20261120/activate.sh"
    cd "$work"
fi
X="$HOME/running/Gemini_xbridge"
EQ="$HOME/running/eqv3_nep_v1"
export PYTHONPATH="$PWD/src:$PWD/scripts:$X/release_v211check/wheel_test:$HOME/running/pxd_v1check.6bgbpd5y/native:$EQ/src_repo/src:$EQ/src_repo:$HOME/running/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval:$X:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "$(date) $(hostname) $*"
exec "$py" -u "scripts/$@"
