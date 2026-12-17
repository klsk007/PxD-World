#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
i=0
for cif in cifs/*.cif; do
    tag=$(basename "$cif" .cif)
    echo "$tag"
    bash gpu.sh submit "vhA$i" screen.py --ids "$tag"
    i=$((i+1))
done