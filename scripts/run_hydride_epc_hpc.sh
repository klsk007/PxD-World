#!/usr/bin/env bash
# Fine-tune closed-loop PxD-EPC on a high-pressure hydride superconductor dataset
# Warm-starts from EqV3 OMat-G (or hydride-adapted EqV3) + PxD-Bridge-Uni (DFT-1616).

set -euo pipefail

EQV3_CKPT="${EQV3_CKPT:-omat24_gradient.pt}"
PXD_BASE="${PXD_BASE:-pxd-bridge-eqv3-edengnn-dft1616.pt}"
EDEN_YAML="${EDEN_YAML:-../PxD-Bridge/src/pxd_bridge/data/eden-readout.yaml}"
MANIFEST="${1:-examples/hydride_manifest_template.json}"
OUT_DIR="${2:-runs/hydride_pxd_epc}"

mkdir -p "$OUT_DIR"

pxd-epc-train \
  --manifest "$MANIFEST" \
  --eqv3 "$EQV3_CKPT" \
  --pxd-weights "$PXD_BASE" \
  --eden-yaml "$EDEN_YAML" \
  --eqv3-mode top_blocks \
  --flow-steps 2 \
  --epochs 40 \
  --probes 2048 \
  --bridge-lr 1e-4 \
  --epc-lr 2e-4 \
  --device cuda \
  -o "$OUT_DIR/best_pxd_epc.pt" \
  --metrics-out "$OUT_DIR/history.json"
