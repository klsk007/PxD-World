"""Commensurate OMat24 phonons on the full target grids.

Run in a separate scratch directory. Only equilibrium geometry and atomic
masses are read from the input cards. No DFPT matrices enter these forces.
"""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ase.io import read

from pxd_epc.backbone import EqV3DifferentiableBackbone, OMAT_SHA256
from pxd_epc.realspace_phonons import finite_displacement_phonons, frozen_backbone_forces


class TargetBatches(torch.nn.Module):
    """Keep all edges of each target together for the attention softmax.

    Source embeddings remain available for every atom. Each checkpoint
    receives the exact rotation matrices of its own signed pass.
    """

    def __init__(self, attention, size):
        super().__init__()
        self.layer = attention
        self.size = size

    def block(self, x, source, target, distance, edge, envelope, w, wi, start):
        rotation = self.layer.so3_rotation
        original = rotation.wigner, rotation.wigner_inv
        select = (edge[1] >= start) & (edge[1] < start + self.size)
        try:
            rotation.wigner, rotation.wigner_inv = w[select], wi[select]
            result = self.layer(x, source[select], target[select], distance[select],
                                edge[:, select], None if envelope is None else envelope[select])
            return result[start:start + self.size]
        finally:
            rotation.wigner, rotation.wigner_inv = original

    def forward(self, x, source, target, distance, edge, envelope):
        from torch.utils.checkpoint import checkpoint
        rotation = self.layer.so3_rotation
        return torch.cat([
            checkpoint(self.block, x, source, target, distance, edge, envelope,
                       rotation.wigner, rotation.wigner_inv, start, use_reentrant=False)
            for start in range(0, len(x), self.size)
        ])


def check_and_batch(model, crystal, size):
    """Check the same force before and after attention batching."""
    small = crystal.repeat((2, 2, 2))
    small.positions[1, 0] += 0.01
    original = frozen_backbone_forces(model, small)
    for block in model.backbone.model.blocks:
        block.ga = TargetBatches(block.ga, 8)
    check = frozen_backbone_forces(model, small)
    err = np.max(abs(check - original))
    print("2x2x2 maximum force batching error eV/A", err, flush=True)
    np.testing.assert_allclose(original, check, atol=1e-5)
    for block in model.backbone.model.blocks:
        block.ga.size = size
    return err


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--qe", type=Path, default=Path("../../bench_routeA"))
    ap.add_argument("--omat", type=Path, default=Path.home() / "running/eqv3_nep_v1/omat24_gradient.pt")
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--tag", choices=["mgb2", "h3s"])
    ap.add_argument("--checkpoint-blocks", action="store_true")
    ap.add_argument("--h3s-target-batch", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    backbone = EqV3DifferentiableBackbone(args.omat, device="cuda", strict_sha256=True)
    backbone.eval().requires_grad_(False)
    if args.checkpoint_blocks:
        backbone.model.gradient_checkpointing_block_list = [True] * len(backbone.model.blocks)
    model = SimpleNamespace(dev="cuda", training=False, backbone=backbone)
    masses = {"Mg": 24.305, "B": 10.811, "S": 32.065, "H": 1.00794}
    for tag, folder, mesh in [("mgb2", "MgB2_dfpt", (6, 6, 4)),
                              ("h3s", "H3S_175GPa_dfpt", (6, 6, 6))]:
        if args.tag and args.tag != tag:
            continue
        crystal = read(args.qe / folder / "scf_dense.in", format="espresso-in")
        crystal.set_masses([masses[s] for s in crystal.get_chemical_symbols()])
        print(tag, mesh, crystal, flush=True)

        def force(atoms):
            f = frozen_backbone_forces(model, atoms)
            print("atoms", len(atoms), "max force", np.abs(f).max(),
                  "peak GiB", torch.cuda.max_memory_allocated() / 2**30, flush=True)
            return f

        check = None
        if tag == "h3s" and args.h3s_target_batch:
            check = check_and_batch(model, crystal, args.h3s_target_batch)
        modes = finite_displacement_phonons(crystal, force, repeats=mesh, step=0.01)
        if check is not None:
            modes["batch_error_eV_A"] = check
        phi = modes.pop("phi")
        # Store only rows for primitive sites. Every other row is a translation.
        origins = [np.flatnonzero((modes["site"] == a) &
                                  ((modes["images"] % mesh) == 0).all(1)).item()
                   for a in range(len(crystal))]
        modes["phi_origins"] = phi.reshape(-1, 3, len(modes["site"]), 3)[origins]
        modes.update(positions=crystal.positions, cell=crystal.cell.array,
                     backbone_sha256=OMAT_SHA256, mesh=mesh)
        np.savez_compressed(args.out / f"{tag}_ml.npz", **modes)
        print("Gamma", modes["energies_meV"][0], "min (excl. translations)",
              modes["energies_meV"].ravel()[3:].min(), flush=True)


if __name__ == "__main__":
    main()
