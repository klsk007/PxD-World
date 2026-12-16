#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
if [[ $1 == submit ]]; then
    shift
    for case in "$@"; do
        tag="nc22_${case/\//_}"
        np=48
        if [[ $case != */eq ]]; then np=24; fi
        jsub -q normal -n "$np" -R 'span[hosts=1]' -J "$tag" \
          -o "$PWD/$case/%J.out" -e "$PWD/$case/%J.err" \
          bash "$PWD/pw.sh" "$case" "$np" </dev/null
    done
    exit
fi
[[ $(hostname) != login* ]] || exit 2
cd "$1"
[[ ! -e scf.out ]] || { echo "Existing scf.out in $PWD" >&2; exit 1; }
mkdir -p out
ulimit -s unlimited
qe="$HOME/apps/qe-env"
export PATH="$qe/bin:$PATH"
export LD_LIBRARY_PATH="$qe/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export FI_PROVIDER=tcp UCX_TLS=self,sm,tcp
export OMPI_MCA_btl=self,vader,tcp OMPI_MCA_opal_cuda_support=false
export HDF5_USE_FILE_LOCKING=FALSE
echo "$(date) $(hostname) $*"
"$qe/bin/mpirun" --oversubscribe --bind-to none -np "$2" "$qe/bin/pw.x" -nk "$2" -in scf.in > scf.out 2>&1
grep 'JOB DONE' scf.out
