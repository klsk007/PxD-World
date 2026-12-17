#!/usr/bin/env bash
# Login-side resubmission at an intentional boundary. Never terminate active work.
set -eo pipefail
base=$(cd "$(dirname "$0")" && pwd)
d="$base/runs/NaZrH6Ru"
[[ -f "$d/handoff_ready" && ! -d "$d/active.claim" && -s "$d/relax.done" ]]
(cd "$d" && sha256sum -c relax.done)
[[ ! -e "$d/nm.out" && ! -e "$d/restartPW" ]]
cd "$base"
mkdir "$d/restartPW"
date -u +%FT%TZ > "$d/restartPW/date"
hosts=$(jhosts | awk '$1 ~ /^node/ && $1!="node19" && $2=="ok" {printf "%s ",$1}')
jsub -q normal -n 72 -R 'span[hosts=1]' -m "$hosts" -J v2_NaZrH6Ru -o "$d/%J.log" -e "$d/%J.err" bash "$base/run.sh" run NaZrH6Ru </dev/null | tee "$d/restartPW/receipt"
mkdir "$d/restartSpin"
date -u +%FT%TZ > "$d/restartSpin/date"
jsub -q normal -n 48 -R 'span[hosts=1]' -m "$hosts" -J spin_NaZrH6Ru -o "$d/%J.log" -e "$d/%J.err" bash "$base/controls.sh" spin NaZrH6Ru </dev/null | tee "$d/restartSpin/receipt"
