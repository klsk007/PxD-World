"""Command-line entry points for PxD-EPC training and joint E/F/stress/CHGCAR inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ase.io import read as ase_read
import numpy as np
import torch

from .graph import build_crystal_graph
from .model import EV_A3_TO_GPA, PxDEPCConfig, PxDEPCModel
from .trainer import AsymmetricEPCTrainer, EPCTrainConfig, load_samples_from_manifest
from .vasp_io import compute_sad_from_potcar, write_chgcar
from .wannier_epw import compute_epw_tc_and_conductivity, write_wannier90_hr


def train_main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        description="Fine-tune closed-loop PxD-EPC on hydride superconductor VASP manifests"
    )
    ap.add_argument("--manifest", required=True, help="Path to dataset JSON manifest")
    ap.add_argument("-o", "--output", required=True, help="Output PxD-EPC checkpoint (.pt)")
    ap.add_argument("--eqv3", default=None, help="EqV3 OMat-G or fine-tuned EqV3 checkpoint")
    ap.add_argument(
        "--pxd-weights",
        default=None,
        help="Warm-start Bridge/Decoder from PxD-Bridge-Uni or FlowRefiner (.pt)",
    )
    ap.add_argument("--eden-yaml", default=None, help="Path to eden-readout.yaml if using EdenGNN")
    ap.add_argument(
        "--eqv3-mode",
        choices=["frozen", "top_blocks", "full"],
        default="frozen",
        help="EqV3 backbone fine-tuning scope",
    )
    ap.add_argument("--flow-steps", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--probes", type=int, default=1024)
    ap.add_argument("--bridge-lr", type=float, default=1e-4)
    ap.add_argument("--epc-lr", type=float, default=2e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--metrics-out", default=None, help="Optional JSON history output")
    args = ap.parse_args(argv)

    cfg = PxDEPCConfig(
        flow_steps=args.flow_steps,
        backbone_type="eqv3" if args.eqv3 else "standalone",
        eqv3_train_mode=args.eqv3_mode,
        decoder_type="edengnn" if args.eden_yaml else "native",
    )
    model = PxDEPCModel(
        config=cfg,
        eqv3_checkpoint=args.eqv3,
        eden_yaml_path=args.eden_yaml,
        device=args.device,
    )
    if args.pxd_weights:
        info = model.load_pxd_bridge_checkpoint(args.pxd_weights)
        print(f"Warm-started from {args.pxd_weights}: {info}", flush=True)

    samples = load_samples_from_manifest(args.manifest)
    tcfg = EPCTrainConfig(
        epochs=args.epochs,
        probes_per_step=args.probes,
        bridge_lr=args.bridge_lr,
        epc_lr=args.epc_lr,
    )
    trainer = AsymmetricEPCTrainer(model=model, samples=samples, config=tcfg)
    history = trainer.fit(save_path=args.output)

    if args.metrics_out:
        Path(args.metrics_out).write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
    print(f"Saved best PxD-EPC checkpoint to {args.output}", flush=True)


def predict_main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        description="Simultaneously predict E, F, stress (GPa), N(E_F), and VASP CHGCAR"
    )
    ap.add_argument("structure", help="Input POSCAR / CIF / VASP structure")
    ap.add_argument("--ckpt", required=True, help="Trained PxD-EPC checkpoint (.pt)")
    ap.add_argument("--eqv3", default=None, help="EqV3 checkpoint if backbone_type='eqv3'")
    ap.add_argument("--eden-yaml", default=None, help="eden-readout.yaml if decoder_type='edengnn'")
    ap.add_argument("--potcar", default=None, help="PAW POTCAR (e.g. La + H_h) for total CHGCAR")
    ap.add_argument("--grid", nargs=3, type=int, default=None, metavar=("NX", "NY", "NZ"))
    ap.add_argument("--chgcar-out", default=None, help="Output VASP5 CHGCAR(.gz)")
    ap.add_argument("--json-out", default=None, help="Output JSON with E, F, stress, decomposition")
    ap.add_argument("--decompose-forces", action="store_true", help="Isolate density-feedback EPC forces")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    raw_state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = PxDEPCConfig(**raw_state["config"])
    model = PxDEPCModel(
        config=cfg,
        eqv3_checkpoint=args.eqv3,
        eden_yaml_path=args.eden_yaml,
        device=args.device,
    )
    model.load_epc_checkpoint(args.ckpt)
    model.eval()

    atoms = ase_read(args.structure)
    graph = build_crystal_graph(atoms, cutoff=cfg.cutoff, device=args.device)
    res = model.forward_graph(
        graph,
        compute_forces=True,
        compute_stress=True,
        decompose_forces=args.decompose_forces,
    )

    stress_voigt_gpa = res["stress"].detach().cpu().numpy() * EV_A3_TO_GPA
    hydrostatic_p_gpa = -float(np.mean(stress_voigt_gpa[:3]))

    report = dict(
        energy_eV=float(res["energy"].detach().item()),
        energy_base_eV=float(res["energy_base"].detach().item()),
        energy_epc_eV=float(res["energy_epc"].detach().item()),
        energy_screen_eV=float(res["energy_screen"].detach().item()),
        pressure_GPa=hydrostatic_p_gpa,
        stress_voigt_GPa=stress_voigt_gpa.tolist(),
        k_tf_invA=float(res["k_tf"].detach().item()),
        dos_ef_states_per_eV=float(res["dos_ef"].detach().item()) if "dos_ef" in res else None,
        forces_eV_A=res["forces"].detach().cpu().numpy().tolist(),
        charges_e=res["charges"].detach().cpu().numpy().tolist(),
    )
    if args.decompose_forces:
        report["forces_base_eV_A"] = res["forces_base"].detach().cpu().numpy().tolist()
        report["forces_epc_direct_eV_A"] = (
            res["forces_epc_direct"].detach().cpu().numpy().tolist()
        )
        report["forces_density_feedback_eV_A"] = (
            res["forces_density_feedback"].detach().cpu().numpy().tolist()
        )

    if args.grid is not None:
        shape = tuple(args.grid)
        deform = model.predict_grid_density(
            atoms, grid_shape=shape, coeff=res["coeff"].detach()
        )
        if args.chgcar_out:
            if args.potcar:
                sad, _ = compute_sad_from_potcar(atoms, shape, args.potcar)
                total_rho = sad + deform
            else:
                total_rho = deform
            write_chgcar(args.chgcar_out, atoms, total_rho)
            report["chgcar_out"] = str(args.chgcar_out)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"E_tot={report['energy_eV']:.6f} eV (dE_epc={report['energy_epc_eV']:.6f}, "
        f"E_scr={report['energy_screen_eV']:.6f}) | P={hydrostatic_p_gpa:.2f} GPa | "
        f"k_TF={report['k_tf_invA']:.3f} A^-1",
        flush=True,
    )


def epw_main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        description="Pure-GPU PxD-EPW superconducting T_c, Eliashberg alpha^2F(w), and EPC electrical conductivity sigma(T)"
    )
    ap.add_argument("structure", help="Input POSCAR / CIF / VASP structure")
    ap.add_argument("--ckpt", required=True, help="Trained PxD-ERC-Wannier checkpoint (.pt)")
    ap.add_argument("--fermi", type=float, required=True, help="Fermi energy E_F in eV")
    ap.add_argument("--eqv3", default=None, help="EqV3 checkpoint if backbone_type='eqv3'")
    ap.add_argument("--eden-yaml", default=None, help="eden-readout.yaml if decoder_type='edengnn'")
    ap.add_argument("--kmesh", nargs=3, type=int, default=[14, 14, 14], metavar=("KX", "KY", "KZ"))
    ap.add_argument("--supercell", nargs=3, type=int, default=[1, 1, 1], metavar=("SX", "SY", "SZ"))
    ap.add_argument("--temps", nargs="+", type=float, default=[100.0, 200.0, 300.0])
    ap.add_argument("--smearing", type=float, default=0.25, help="Fermi-surface Gaussian smearing (eV)")
    ap.add_argument("--hr-out", default=None, help="Optional path to export predicted wannier90_hr.dat")
    ap.add_argument("--json-out", default=None, help="Optional JSON output file")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    raw_state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = PxDEPCConfig(**raw_state["config"])
    model = PxDEPCModel(
        config=cfg,
        eqv3_checkpoint=args.eqv3,
        eden_yaml_path=args.eden_yaml,
        device=args.device,
    )
    model.load_epc_checkpoint(args.ckpt)
    if model.wannier_head is None:
        raise RuntimeError(f"Checkpoint {args.ckpt} does not contain a trained EquivariantWannierHead.")

    atoms = ase_read(args.structure)
    if args.hr_out:
        r_v, deg_v, hr_t = model.predict_wannier_hr(atoms)
        write_wannier90_hr(args.hr_out, r_v, deg_v, hr_t.detach().cpu().numpy())

    report = compute_epw_tc_and_conductivity(
        model,
        model.wannier_head,
        atoms,
        fermi_eV=args.fermi,
        k_mesh=tuple(args.kmesh),
        supercell=tuple(args.supercell),
        temperatures_K=tuple(args.temps),
        fs_smearing_eV=args.smearing,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    tc10 = report["superconductivity"]["mu_star_0.10"]
    tr_last = report["epc_conductivity_vs_T"][-1]
    print(
        f"lambda={tc10['lambda_epc']:.3f} | omega_log={tc10['omega_log_meV']:.1f} meV | "
        f"T_c(mu*=0.10)={tc10['tc_allen_dynes_K']:.1f} K | "
        f"sigma({tr_last['temperature_K']:.0f}K)={tr_last['sigma_isotropic_S_m']:.3e} S/m | "
        f"rho({tr_last['temperature_K']:.0f}K)={tr_last['resistivity_uOhm_cm']:.2f} uOhm*cm",
        flush=True,
    )
