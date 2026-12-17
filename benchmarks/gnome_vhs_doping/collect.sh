#!/bin/bash
# Collect only completed jobs. Keep the original PW save trees and vertex cache on HPC.
set -eo pipefail
cd "$(dirname "$0")"
case "$1" in
    gpu) test "$(find gpu -name result.json | wc -l)" -eq 8
         files=(gpu submissions_A.log logs/vhA*);;
    qe)  files=(submissions_B.log)
         for res in qe/*/result.json; do
             dir=$(dirname "$res")
             files+=("$dir"/*.{json,err,out,in,npz} "$dir"/pw.claim "$dir"/out/{fm,eq}.save/data-file-schema.xml "$dir"/out/eq.save/atomic_proj.xml "$dir"/pdos.pdos_tot)
         done;;
    ifc_222) files=(ifc_222 submissions_F.log logs/vhF*);;
    dense) files=(dense submissions_C.log logs/vhC*);;
    *) exit 2;;
esac
tar -czf "$1.tgz" "${files[@]}"
sha256sum "$1.tgz" > "$1.tgz.sha256"