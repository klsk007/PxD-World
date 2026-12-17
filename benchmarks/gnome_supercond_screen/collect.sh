#!/usr/bin/env bash
# Reproducible lightweight export. Keep the full wavefunctions on hpclogin.
set -eo pipefail
cd "$(dirname "$0")"
case "$1" in
gpu)
    python3 rank.py
    tar -cf gpu.tar gpu ranking.json verify_inputs.log submissions.log logs/gn* logs/gb*
    sha256sum gpu.tar > gpu.tar.sha256
    ;;
qe)
    tar -czf qe.tgz qe_submissions.log qe/*/{scf.in,scf.out,input.json,result.json,bands.npz,pw.claim,out/eq.save/data-file-schema.xml,3*.out,3*.err}
    sha256sum qe.tgz > qe.tgz.sha256
    ;;
dense)
    tar -cf dense.tar dense dense_submissions.log logs/gd*
    sha256sum dense.tar > dense.tar.sha256
    ;;
esac
