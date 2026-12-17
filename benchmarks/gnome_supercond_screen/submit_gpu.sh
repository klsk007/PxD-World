#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
for i in $(seq "${1:-0}" "${2:-11}"); do
    name=$(printf 'gn%02d' "$i")
    bash gpu.sh submit "$name" gpu_screen.py --checkpoint ../v22/train/PxD-World-v22-Paired-SADL.pt --index "$i" --shards 12 | tee -a submissions.log
done
