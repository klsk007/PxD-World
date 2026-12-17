#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
base=$PWD
if [[ $1 == submit ]]; then
    shift
    sha256sum -c pseudo.sha256
    sha256sum -c binaries.sha256
    for caseid in "$@"; do
        d="$base/runs/$caseid"
        test -s "$d/relax.in"
        mkdir "$d/submitted"
        date -u +%FT%TZ > "$d/submitted/date"
        jsub -q normal -n 72 -R 'span[hosts=1]' -J "v_$caseid" -o "$d/%J.log" -e "$d/%J.err" bash "$base/run.sh" run "$caseid" </dev/null | tee "$d/submitted/receipt"
    done
    exit
fi
[[ $(hostname) == node* ]] || exit 4
ulimit -s unlimited
py="$HOME/running/eqv3_nep_v1/venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HDF5_USE_FILE_LOCKING=FALSE
export FI_PROVIDER=tcp UCX_TLS=self,sm,tcp OMPI_MCA_btl=self,vader,tcp OMPI_MCA_opal_cuda_support=false
envdir="$HOME/apps/qe-env"
cd "runs/$2"
mkdir active.claim
trap 'rc=$?; echo "$(date -u +%FT%TZ) exit $rc" >> events; rmdir active.claim' EXIT
echo "$(date -u +%FT%TZ) host $(hostname) ${JH_JOBID:-${LSB_JOBID:-${JCS_JOBID:-${JOB_ID:-}}}}" >> events
sha256sum -c "$base/pseudo.sha256"
function launch_qe() {
    local name=$1 exe=$2 np=$3 nk=$4
    if [[ -s $name.done ]]; then sha256sum -c "$name.done"; return; fi
    [[ ! -e $name.out && -s $name.in ]]
    echo "$(date -u +%FT%TZ) begin $name $exe $np $nk" >> events
    local opts=()
    if [[ $nk -gt 0 ]]; then opts=(-nk "$nk"); fi
    PATH="$envdir/bin:$PATH" LD_LIBRARY_PATH="$envdir/lib:${LD_LIBRARY_PATH:-}" \
        "$envdir/bin/mpirun" --oversubscribe --bind-to none -np "$np" "$envdir/bin/$exe.x" \
        "${opts[@]}" -in "$name.in" > "$name.out" 2>&1
    grep -q 'JOB DONE' "$name.out"
    if grep -Ei 'convergence NOT achieved|convergence not reached|Error in routine' "$name.out"; then exit 5; fi
    echo "$(date -u +%FT%TZ) end $name" >> events
    sha256sum "$name.in" "$name.out" > "$name.done"
}
mkdir -p out_relax out_nm out_fm out_nm15 out_nm25 out
launch_qe relax pw 72 18
"$py" "$base/generate.py" fixed
for name in nm fm; do launch_qe "$name" pw 72 36; done
launch_qe fit pw 72 36
launch_qe scf pw 72 18
launch_qe ph ph 72 18
bash "$base/post.sh" "$py"
for name in nm15 nm25; do launch_qe "$name" pw 72 36; done
