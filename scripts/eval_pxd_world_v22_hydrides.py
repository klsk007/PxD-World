"""Full-grid audit of non-blind hydride validation modes used for model selection.

A held-out perturbation shares its reference geometry with the training set.
The result is a validation metric only, never a material transfer result.
"""
import json
from pathlib import Path
import socket

import numpy as np
import torch

from eval_pxd_world_v21_dft1616 import MODES, reconstruct_both
from train_pxd_world_v22_paired import BASE, CHECKPOINT, HYD, SEED, read_hydride, susceptibility
from train_pxd_world_v21_dft1616 import digest, load_eval, predict_coeff, write
from world_v2_packed import cell_factors, packed_forward
from pxd_epc.sadl import SusceptibilitySADLLoss, extract_polar_susceptibility_features


def audit_sadl(model, pair):
    """Compare packed features to a per-frame Hartree solve and check the SADL gradient."""
    s, ref = pair
    df = s.atoms.get_scaled_positions() - ref.atoms.get_scaled_positions()
    s.u = torch.tensor((df - np.rint(df)) @ ref.atoms.cell.array, device="cuda", dtype=torch.float32)
    hartree = model.bridge.flow_refiner.hartree
    for endpoint in pair:
        factors = cell_factors(hartree, endpoint.pos, endpoint.cell)
        endpoint.factors = tuple(t.cuda() for t in factors)
        for key in ("z", "pos", "edge", "vec", "cell", "forces"):
            setattr(endpoint, key, getattr(endpoint, key).cuda())
        torch.manual_seed(SEED)
        _, even, odd = model.backbone(endpoint.z, endpoint.pos, endpoint.cell)
        endpoint.features = tuple(x.detach() for x in (*even, *odd))
    model.scf_layer.requires_grad_(True)
    model.train()
    model.base.eval()
    h = []
    hook = model.bridge.register_forward_hook(lambda module, inputs, result: h.append(result[0]))
    try:
        coeff, _, _, _, _, ktf = packed_forward(model, pair)
    finally:
        hook.remove()
    polar, endpoint = susceptibility(model, pair, h[0], coeff, ktf)
    penalty, _ = SusceptibilitySADLLoss()(polar, endpoint, center=False)
    grads = torch.autograd.grad(penalty, tuple(model.scf_layer.parameters()), allow_unused=True)
    norm = float(torch.cat([g.flatten() for g in grads if g is not None]).norm())
    model.eval().requires_grad_(False)
    with torch.no_grad():
        native = []
        for frame in pair:
            z = frame.z
            hidden, info = model.bridge(*frame.features, z, frame.pos, frame.cell, frame.edge,
                                        frame.vec, physical_basis=model.decoder)
            screening = info["screening"]
            f = model.scf_layer.functional(hidden, info["s_1"], z, frame.edge, frame.vec,
                                           frame.pos, frame.cell, screening, hartree)
            c = screening["coeff"] + model.scf_layer(f)["delta_coeff_scf"]
            q, p = model.decoder.exact_multipole_moments(c, z)
            fields = hartree.solve_electrostatics(q, p, screening["k_tf"], frame.pos, frame.cell)
            native.append(dict(h_1=hidden, coeff=c, dipoles_cart=p, field_cart=fields["field_cart"]))
        h_ref, z_ref = extract_polar_susceptibility_features(
            *native, s.u, delta_forces=s.forces - ref.forces)
        torch.testing.assert_close(z_ref, endpoint)
        rel = float((h_ref - polar).norm() / h_ref.norm())
    assert np.isfinite(norm) and norm > 0 and rel < 1e-3
    return dict(id=s.name, polar_feature_relative_l2=rel, sadl_gradient_l2=norm,
                penalty=float(penalty.detach()))


@torch.no_grad()
def score_frames(model, frames):
    results = {}
    for sid, s in frames.items():
        torch.manual_seed(SEED)
        coeff = predict_coeff(model, s.atoms)
        rho, _ = reconstruct_both(model.decoder, s.atoms, s.shape, [coeff[m][0] for m in MODES])
        q = rho.reshape(2, -1)
        q -= q.mean(axis=1, keepdims=True)
        # DFT minus SAD labels are also quadrature-neutralized at both endpoints.
        results[sid] = dict(zip(MODES, (q - s.target[None]) * s.pct_scale))
    return results


def main():
    if socket.gethostname().startswith("login") or not torch.cuda.is_available():
        raise RuntimeError("Run via jsub -q gpu")
    train = json.loads(Path("training.json").read_text())
    assert train["complete"] and train["checkpoint_sha256"] == digest(CHECKPOINT)
    audit = train["paired_records"]
    val = {sid: d["ref_id"] for sid, d in audit.items() if d["split"] == "val"}
    ids = set(val) | set(val.values())
    assert len(val) == 12 and len(ids) == 18
    records = [r for r in json.loads(HYD.read_text()) if r["id"] in ids]
    assert all(audit[r["id"]]["chgcar"] == digest(r["chgcar"]) for r in records)
    frames = {r["id"]: read_hydride(r) for r in records}
    report = dict(
        checkpoint_sha256=digest(CHECKPOINT), parent_sha256=digest(BASE),
        role="model selection validation only, training references reused",
        units="100 * full-grid mean absolute density error * volume / N_e",
        n_pairs=len(val), n_grids=len(frames), cases={}, summary={},
    )
    for label, path in (("v21", BASE), ("v22", CHECKPOINT)):
        model = load_eval(path, "cuda")
        result = score_frames(model, frames)
        if label == "v22":
            sid = next(k for k in val if "rattle" in k)
            report["sadl_audit"] = audit_sadl(model, (frames[sid], frames[val[sid]]))
        del model
        for mode in MODES:
            rows = {}
            for sid, ref in val.items():
                err, err0 = result[sid][mode], result[ref][mode]
                rows[sid] = dict(ref_pct=float(abs(err0).mean()), pert_pct=float(abs(err).mean()),
                                 delta_pct=float(abs(err - err0).mean()))
            key = f"{label}_{mode}"
            report["cases"][key] = rows
            report["summary"][key] = {
                k: float(np.mean([v[k] for v in rows.values()])) for k in rows[sid]
            }
    for k, v in report["summary"]["v21_frozen_trial"].items():
        np.testing.assert_allclose(v, report["summary"]["v22_frozen_trial"][k], rtol=0, atol=1e-4)
    write(Path("hydride_validation.json"), report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
