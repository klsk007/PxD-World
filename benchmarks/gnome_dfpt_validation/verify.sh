#!/usr/bin/env bash
# Independent checks in material subdirectories. Use only already generated input.
set -eo pipefail
cd "$(dirname "$0")"
base=$PWD
case "$1" in
  submit)
    formula=$2; shift 2
    for testname in "$@"; do
        d="$base/runs/$formula/$testname"
        mkdir -p "$d"
        mkdir "$d/claimed"
        np=48
        if [[ $testname == gamma* ]]; then np=72; fi
        date -u +%FT%TZ > "$d/date"
        jsub -q normal -n "$np" -R 'span[hosts=1]' -J "${formula}_$testname" -o "$d/%J.log" -e "$d/%J.err" bash "$base/verify.sh" run "$formula" "$testname" "$np" </dev/null | tee "$d/receipt"
    done
    exit;;
  run) [[ $(hostname) == node* ]] || exit 4;;
  *) exit 1;;
esac
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HDF5_USE_FILE_LOCKING=FALSE FI_PROVIDER=tcp UCX_TLS=self,sm,tcp
export OMPI_MCA_btl=self,vader,tcp OMPI_MCA_opal_cuda_support=false
envdir="$HOME/apps/qe-env"
cd "runs/$2/$3"
sha256sum -c "$base/pseudo.sha256"
echo "$(date -u +%FT%TZ) host $(hostname) ${JH_JOBID:-${LSB_JOBID:-${JCS_JOBID:-${JOB_ID:-}}}}" >> events
trap 'rc=$?; echo "$(date -u +%FT%TZ) exit $rc" >> events' EXIT
np=$4
function qe_check() {
    local name=$1 exe=$2 pools=$3
    [[ ! -e $name.out && -s $name.in ]]
    echo "$(date -u +%FT%TZ) begin $name $exe $np $pools" >> events
    PATH="$envdir/bin:$PATH" LD_LIBRARY_PATH="$envdir/lib:${LD_LIBRARY_PATH:-}" \
       "$envdir/bin/mpirun" --oversubscribe --bind-to none -np "$np" "$envdir/bin/$exe.x" -nk "$pools" -in "$name.in" > "$name.out" 2>&1
    grep -q 'JOB DONE' "$name.out"
    if grep -Ei 'convergence NOT achieved|convergence not reached|Error in routine' "$name.out"; then exit 5; fi
    echo "$(date -u +%FT%TZ) end $name" >> events
    sha256sum "$name.in" "$name.out" > "$name.done"
}
if [[ $3 == gamma* ]]; then
    n=${3#gamma}
    [[ $n == 12 || $n == 16 ]]
    mkdir -p out
    sed "s/^8 8 8 0 0 0/$n $n $n 0 0 0/" ../scf.in > scf.in
    grep "^$n $n $n 0 0 0" scf.in
    qe_check scf pw 36
    cat > ph.in <<'EOS'
Independent zone-center dynamical matrix
&inputph
 prefix='audit', outdir='./out', fildyn='dyn1',
 tr2_ph=1.0d-14, ldisp=.false., trans=.true.,
/
0.0 0.0 0.0
EOS
    qe_check ph ph 36
else
    for f in *.in; do name=${f%.in}; mkdir -p "out_$name"; qe_check "$name" pw 24; done
fi
