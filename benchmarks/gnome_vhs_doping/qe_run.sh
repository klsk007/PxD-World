#!/usr/bin/env bash
# From a login shell in the benchmark root, bash qe_run.sh submit <formula> [...]
# To repeat only the analysis, bash qe_run.sh reaudit <formula> [...]
set -eo pipefail
cd "$(dirname "$0")"
py="$HOME/running/eqv3_nep_v1/venv/bin/python"
ref="$PWD/../v22/epc"
export PYTHONPATH="$PWD/src:$PWD/scripts:$ref/src:$ref/scripts:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE PYTHONDONTWRITEBYTECODE=1
if [[ $1 == submit || $1 == reaudit ]]; then
    action=run
    if [[ $1 == reaudit ]]; then action=audit; fi
    shift
    [[ $# -gt 0 ]] || exit 2
    for tag in "$@"; do
        [[ $tag =~ ^[A-Za-z][a-zA-Z0-9]*$ && -s gpu/$tag/relaxed.traj && -s gpu/$tag/result.json ]]
        dir="$PWD/qe/$tag"
        np=72
        if [[ $tag == *H12* ]]; then np=54; fi
        if [[ $action == audit ]]; then np=4; fi
        mkdir -p "$dir"
        if [[ $action == run && ( -e $dir/pw.claim || -e $dir/scf.out || -e $dir/out/eq.save || -e $dir/result.json ) ]]; then
            echo "Existing job or output, skipping $tag" >&2
            continue
        fi
        echo "Submit $action $tag"
        jsub -q normal -n "$np" -R 'span[hosts=1]' -J "vhq_$tag" \
            -o "$dir/%J.out" -e "$dir/%J.err" \
            bash "$PWD/qe_run.sh" "$action" "$tag" "$np" </dev/null
    done
    exit
fi
[[ $(hostname) == node* && $2 =~ ^[A-Za-z][a-zA-Z0-9]*$ ]] || exit 2
tag=$2
if [[ $1 == run ]]; then
    np=$3
    [[ $np == 72 || $np == 54 ]] || exit 2
    (
        cd "qe/$tag"
        ulimit -s unlimited
        envdir="$HOME/apps/qe-env"
        [[ -x "$envdir/bin/pw.x" && -x "$envdir/bin/projwfc.x" && -x "$envdir/bin/mpirun" ]]
        [[ ! -e scf.out && ! -e spin.out && ! -e out/eq.save && ! -e out/fm.save ]]
        mkdir prepare.claim
        "$py" -u ../../qe_scf.py prepare "$tag"
        export PATH="$envdir/bin:$PATH"
        export LD_LIBRARY_PATH="$envdir/lib:$LD_LIBRARY_PATH"
        export FI_PROVIDER=tcp UCX_TLS=self,sm,tcp
        export OMPI_MCA_btl=self,vader,tcp OMPI_MCA_opal_cuda_support=false
        mkdir -p out
        mkdir pw.claim
        hostname > pw.claim/host
        echo "${JH_JOBID:-${LSB_JOBID:-${JCS_JOBID:-${JOB_ID:-}}}}" > pw.claim/job
        date +%s.%N > pw.claim/start
        trap 'date +%s.%N > pw.claim/end' EXIT
        # Preserve the scalar wavefunctions. The spin audit has a separate prefix.
        for mode in scf spin; do
            "$envdir/bin/mpirun" --oversubscribe --bind-to none -np "$np" "$envdir/bin/pw.x" \
                -nk "$np" -in "$mode.in" > "$mode.out" 2>&1
            grep 'JOB DONE' "$mode.out"
            if [[ $mode == scf ]]; then
                date +%s.%N > pw.claim/nm_end
            else
                date +%s.%N > pw.claim/spin_end
            fi
        done
        "$envdir/bin/mpirun" --oversubscribe --bind-to none -np "$np" "$envdir/bin/projwfc.x" \
            -nk "$np" -in proj.in > proj.out 2>&1
        grep 'JOB DONE' proj.out
    )
elif [[ $1 != audit ]]; then
    exit 2
fi
exec "$py" -u qe_scf.py audit "$tag"
