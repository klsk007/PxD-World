#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
base=$PWD
if [[ $1 == submit ]]; then
    shift
    for formula in "$@"; do
        d="$base/runs/$formula"
        mkdir "$d/controls"
        date -u +%FT%TZ > "$d/controls/date"
        jsub -q normal -n 48 -R 'span[hosts=1]' -J "check_$formula" -o "$d/%J.log" -e "$d/%J.err" bash "$base/controls.sh" run "$formula" </dev/null | tee "$d/controls/receipt"
    done
    exit
fi
[[ $(hostname) == node* ]] || exit 4
ulimit -s unlimited
py="$HOME/running/eqv3_nep_v1/venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HDF5_USE_FILE_LOCKING=FALSE FI_PROVIDER=tcp UCX_TLS=self,sm,tcp
export OMPI_MCA_btl=self,vader,tcp OMPI_MCA_opal_cuda_support=false
envdir="$HOME/apps/qe-env"
cd "runs/$2"
if [[ $1 == dense ]]; then
    "$py" "$base/generate.py" dense
    exec >> dense/log 2>&1
fi
sha256sum -c "$base/pseudo.sha256"
echo "$(date -u +%FT%TZ) host $(hostname) ${JH_JOBID:-${LSB_JOBID:-${JCS_JOBID:-${JOB_ID:-}}}}" >> controls/events
trap 'rc=$?; echo "$(date -u +%FT%TZ) exit $rc" >> controls/events' EXIT
function check_pw() {
    local name=$1
    if [[ -s $name.done ]]; then sha256sum -c "$name.done"; return; fi
    [[ ! -e $name.out && -s $name.in ]]
    mkdir -p "out_$name"
    echo "$(date -u +%FT%TZ) begin $name pw 48 24" >> controls/events
    PATH="$envdir/bin:$PATH" LD_LIBRARY_PATH="$envdir/lib:${LD_LIBRARY_PATH:-}" \
       "$envdir/bin/mpirun" --oversubscribe --bind-to none -np 48 "$envdir/bin/pw.x" -nk 24 -in "$name.in" > "$name.out" 2>&1
    grep -q 'JOB DONE' "$name.out"
    if grep -Ei 'convergence NOT achieved|convergence not reached|Error in routine' "$name.out"; then exit 5; fi
    echo "$(date -u +%FT%TZ) end $name" >> controls/events
    sha256sum "$name.in" "$name.out" > "$name.done"
}
if [[ $1 == dense ]]; then
    for k in 16 24; do
        for s in 15 10 20; do
            check_pw "nm_k${k}s${s}"
            check_pw "fm_k${k}s${s}"
            if [[ $s == 15 ]]; then check_pw "fm0_k${k}s${s}"; fi
        done
    done
    exit
fi
if [[ $1 == run ]]; then check_pw raw; fi
if [[ -s relaxed.json ]]; then
    "$py" "$base/generate.py" spincheck
    for name in nm15 fm15 nm25 fm25 fm0; do check_pw "$name"; done
fi
