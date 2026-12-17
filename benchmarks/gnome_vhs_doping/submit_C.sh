#!/bin/bash
# Require checksummed final phonon and spin inputs. Run once per selected metal.
set -eo pipefail
cd "$(dirname "$0")"
name=$1
id=$2
test -s "qe/$name/result.json"
grep -q '"metallic": true' "qe/$name/result.json"
grep -Eq '"classification": "(weak|nonmagnetic)"' "qe/$name/result.json"
if [ -e "ifc_222/$name/result.json" ]; then
    gate=selected
else
    gate=gpu
fi
grep -q '"dynamically_stable": true' "$gate/$name/result.json"
test -s "$gate/$name/dense_modes.npz"
test ! -e "dense/$name"
if grep -qxF "$name" submissions_C.log; then exit 1; fi
echo "$name" | tee -a submissions_C.log
bash gpu.sh submit "vhC$id" dense_epc.py "$name" | tee -a submissions_C.log