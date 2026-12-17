#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
ids=$(python3 next_stage.py dense)
for id in $ids; do
    if [[ -s dense/$id/result.json ]]; then continue; fi
    echo "Submit $id"
    jsub -q gpu -n 8 -gpgpu '1 gmem=39000' -R 'span[hosts=1]' -J "gd$id" \
      -o "$PWD/logs/gd$id.%J.out" -e "$PWD/logs/gd$id.%J.err" \
      bash "$PWD/gpu.sh" dense_epc.py "$id" </dev/null
done
