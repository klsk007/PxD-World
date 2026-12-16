#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
py="$HOME/running/eqv3_nep_v1/venv/bin/python"
if [[ $1 == submit ]]; then
    shift
    slots=4
    if [[ $1 == bands24.py ]]; then slots=48; fi
    jsub -q normal -n "$slots" -R 'span[hosts=1]' -J nc_qc -o "$PWD/qc.%J.out" -e "$PWD/qc.%J.err" \
        bash "$PWD/audit.sh" "$@" </dev/null
    exit
fi
[[ $(hostname) != login* ]] || exit 2
export PYTHONPATH="$PWD/../epc/src:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$py" "$@"
