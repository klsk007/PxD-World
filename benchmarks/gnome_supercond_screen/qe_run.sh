#!/usr/bin/env bash
# From the benchmark root, bash qe_run.sh submit <MaterialId> [...]
set -eo pipefail
cd "$(dirname "$0")"
py="$HOME/running/eqv3_nep_v1/venv/bin/python"
ref="$PWD/../v22/epc"
export PYTHONPATH="$PWD/src:$PWD/scripts:$ref/src:$ref/scripts:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE PYTHONDONTWRITEBYTECODE=1
if [[ $1 == submit ]]; then
    shift
    np=${QE_NP:-72}
    [[ $# -gt 0 && $np =~ ^(24|36|54|72)$ ]] || exit 2
    for tag in "$@"; do
        [[ $tag =~ ^[0-9a-f]{10}$ && -s gpu/$tag/relaxed.traj && -s gpu/$tag/result.json ]]
        dir="$PWD/qe/$tag"
        mkdir -p "$dir"
        if [[ -e $dir/pw.claim || -e $dir/scf.out || -e $dir/out/eq.save || -e $dir/result.json ]]; then
            echo "Existing job or output, skipping $tag" >&2
            continue
        fi
        echo "Submit $tag"
        jsub -q normal -n "$np" -R 'span[hosts=1]' -J "qe_$tag" \
            -o "$dir/%J.out" -e "$dir/%J.err" \
            bash "$PWD/qe_run.sh" run "$tag" "$np" </dev/null
    done
    exit
fi
[[ $(hostname) == node* && $2 =~ ^[0-9a-f]{10}$ ]] || exit 2
tag=$2
if [[ $1 == run ]]; then
    np=$3
    [[ $np =~ ^(24|36|54|72)$ ]] || exit 2
    (
        cd "qe/$tag"
        ulimit -s unlimited
        envdir="$HOME/apps/qe-env"
        [[ -x "$envdir/bin/pw.x" && -x "$envdir/bin/mpirun" && ! -e scf.out && ! -e out/eq.save ]]
        # Prevent two scheduler launches from ever writing the same input.
        mkdir prepare.claim
        "$py" -u ../../qe_scf.py prepare "$tag"
        export PATH="$envdir/bin:$PATH"
        export LD_LIBRARY_PATH="$envdir/lib:${LD_LIBRARY_PATH:-}"
        export FI_PROVIDER=tcp UCX_TLS=self,sm,tcp
        export OMPI_MCA_btl=self,vader,tcp OMPI_MCA_opal_cuda_support=false
        mkdir -p out
        # This exclusive claim persists across failures and scheduler retries.
        mkdir pw.claim
        hostname > pw.claim/host
        echo "${JH_JOBID:-${LSB_JOBID:-${JCS_JOBID:-${JOB_ID:-}}}}" > pw.claim/job
        date +%s.%N > pw.claim/start
        trap 'date +%s.%N > pw.claim/end' EXIT
        "$envdir/bin/mpirun" --oversubscribe --bind-to none -np "$np" "$envdir/bin/pw.x" \
            -nk "$np" -in scf.in > scf.out 2>&1
        grep 'JOB DONE' scf.out
    )
elif [[ $1 != audit ]]; then
    exit 2
fi
exec "$py" -u qe_scf.py audit "$tag"
