#!/usr/bin/env bash
# Re-use the completed PW XML and collected wavefunctions from a slow-node diagnostic.
# Never address any production prefix. Execute from the validation root.
set -eo pipefail
cd "$(dirname "$0")"
base="$PWD"
[[ $2 == gamma12 || $2 == gamma16 ]]
d="$base/runs/MgZrH6Ru/$2"
cd "$d"
sha256sum -c scf.done
if [[ $1 == handoff ]]; then
    [[ ! -f ph.done && -f ph.out && ! -s dyn1 && ! -e audit.EXIT && ! -e transfer ]]
    mkdir transfer
    date -u +%FT%TZ > transfer/date
    # QE checks its own signal at safe boundaries. Keep all outputs for verification.
    touch audit.EXIT
    hosts="node29 node04 node05 node22 node14 node12 node24 node20 node27"
    jsub -q normal -n 48 -R 'span[hosts=1]' -m "$hosts" -J "re_$2" -o "$d/%J.log" -e "$d/%J.err" bash "$base/gamma_resume.sh" run "$2" </dev/null | tee transfer/receipt
    exit
fi
[[ $(hostname) == node* ]] || exit 4
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HDF5_USE_FILE_LOCKING=FALSE FI_PROVIDER=tcp UCX_TLS=self,sm,tcp
export OMPI_MCA_btl=self,vader,tcp OMPI_MCA_opal_cuda_support=false
envdir="$HOME/apps/qe-env"
cd transfer
echo "$(date -u +%FT%TZ) host $(hostname) ${JH_JOBID:-${LSB_JOBID:-${JCS_JOBID:-${JOB_ID:-}}}}" >> events
trap 'rc=$?; echo "$(date -u +%FT%TZ) exit $rc" >> events' EXIT
mkdir out
cp -a ../out/audit.save out/
cp ../ph.in .
echo "$(date -u +%FT%TZ) begin ph ph 48 24" >> events
PATH="$envdir/bin:$PATH" LD_LIBRARY_PATH="$envdir/lib:${LD_LIBRARY_PATH:-}" \
 "$envdir/bin/mpirun" --oversubscribe --bind-to none -np 48 "$envdir/bin/ph.x" -nk 24 -in ph.in > ph.out 2>&1
grep -q 'JOB DONE' ph.out
grep -q 'freq (   27)' dyn1
echo "$(date -u +%FT%TZ) end ph" >> events
sha256sum ph.in ph.out > ph.done
