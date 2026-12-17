#!/usr/bin/env bash
# Run inside the material directory on an allocated compute node, after ph.x.
set -eo pipefail
[[ $(hostname) == node* ]] || exit 4
base=$(cd ../.. && pwd)
py="${1:-$HOME/running/eqv3_nep_v1/venv/bin/python}"
envdir="$HOME/apps/qe-env"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HDF5_USE_FILE_LOCKING=FALSE
[[ -s ph.done ]]
"$py" "$base/phonons.py" prepare
for name in q2r grid path dos; do
    if [[ -s $name.done ]]; then sha256sum -c "$name.done"; continue; fi
    exe=matdyn
    if [[ $name == q2r ]]; then exe=q2r; fi
    echo "$(date -u +%FT%TZ) begin $name $exe 1 0" >> events
    PATH="$envdir/bin:$PATH" LD_LIBRARY_PATH="$envdir/lib:${LD_LIBRARY_PATH:-}" \
        "$envdir/bin/$exe.x" < "$name.in" > "$name.out" 2>&1
    grep -q 'JOB DONE' "$name.out"
    echo "$(date -u +%FT%TZ) end $name" >> events
    sha256sum "$name.in" "$name.out" > "$name.done"
done
"$py" "$base/phonons.py" collect
"$py" "$base/epc.py"
echo "$(date -u +%FT%TZ) analysis_complete" >> events
