#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
if [[ $1 == submit ]]; then
    jsub -q normal -n 2 -R 'span[hosts=1]' -J vhsha -o "$PWD/logs/vhsha.%J.out" -e "$PWD/logs/vhsha.%J.err" bash "$PWD/archive_qe.sh" run </dev/null
    exit
fi
[[ $(hostname) == node* ]]
date -u
for dir in qe/*; do
    test -s "$dir/result.json"
    find "$dir/out" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
done > qe_save.tmp
mv qe_save.tmp qe_save.sha256
sha256sum qe_save.sha256
date -u