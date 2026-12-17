#!/bin/bash
# Run in gnome_vhs_doping on hpclogin. The checkpoint, parent QE saves,
# k-resolved raw vertices and real-space potential remain on the cluster.
set -eo pipefail
cd "$(dirname "$0")"
names=(0f97a7734c 1681f14701)
files=(rigid/submissions.log rigid/charge.json)
mkdir -p rigid/logs
cp logs/vh{Li,Na}.*.{out,err} rigid/logs/
files+=(rigid/logs)
for id in "${names[@]}"; do
    test -s "rigid/$id/result.json"
    cp "rigid/$id/vertices/000.npz" "rigid/$id/gamma.npz"
    cp "../gnome_supercond_screen/dense/$id/cartesian.npz" "rigid/$id/parent_cartesian.npz"
    files+=("rigid/$id/"*.json "rigid/$id/"*.npz)
done
tar -cf rigid.tar "${files[@]}"
sha256sum rigid.tar > rigid.tar.sha256
