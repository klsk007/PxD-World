#!/usr/bin/env bash
# From PxD_EPC/v22/epc after training, the 24³ bands and both phonon sets.
set -eo pipefail
cd "$(dirname "$0")/.."
version=${1:-v22}
if [[ $version == v22 ]]; then
    "$HOME/running/eqv3_nep_v1/venv/bin/python" - <<'PY'
import hashlib, json
from pathlib import Path
p = Path('../train')
meta = json.loads((p/'training.json').read_text())
assert meta['complete'] and meta['decoder_parameters'] == 0
assert meta['checkpoint_sha256'] == hashlib.sha256((p/(meta['name']+'.pt')).read_bytes()).hexdigest()
PY
elif [[ $version != v21 ]]; then
    exit 2
fi
mkdir -p logs
# On this cluster L40s are shared. Prefer distinct nodes with free GPU memory.
mapfile -t hosts < <(jhosts -l | awk '
    /^HOST  / {host=$2; slots=0}
    /^ok / {slots=$3-$4}
    /NVIDIAL40 +-/ && ($6+0)>18000 && slots>=8 {print $6+0,host}
' | sort -nr | awk '{print $2}')
for scale in small large; do
    for name in h3s mgb2; do
        test -s "../qe/${name}_bands24.npz"
        test -s "../phonons/${name}_dfpt.npz"
        test -s "../phonons/${name}_ml.npz"
        label="${version}_${name}_${scale}"
        args=(density vertex validate dense)
        if [[ $scale == large ]]; then
            args=(density vertex dense --larger)
        fi
        where=()
        if (( ${#hosts[@]} )); then
            where=(-m "${hosts[0]}")
            hosts=("${hosts[@]:1}")
        fi
        echo "$label ${where[*]}"
        jsub -q gpu -n 8 -gpgpu "1 gmem=12000" -R 'span[hosts=1]' "${where[@]}" \
            -J "$label" -o "$PWD/logs/$label.%J.out" -e "$PWD/logs/$label.%J.err" \
            bash "$PWD/scripts/supercond.sh" v22_nc_epc.py "$name" "$version" "${args[@]}" </dev/null
    done
done
