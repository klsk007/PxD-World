"""Rebuild the parent EPC once from existing QE saves, then sweep all fillings.

Run from the benchmark root on a compute node via gpu.sh. The original
screen saved k-integrated Grams only. These cannot be reweighted for a
shifted Fermi level. We use them to check the regenerated vertices.
"""
import sys
import socket
import json
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
import numpy as np
import torch
from ase.io import read

SRC = Path("../gnome_supercond_screen").resolve()
sys.path.insert(0, str(SRC))
from dense_epc import (epc, v22_dense, save, digest, deformation_response, check_modes,
                       CHECKPOINT, REPS, MESH, WIDTHS, SIGMA_MRY, MU)


def main(name):
    start = perf_counter()
    assert name in ("0f97a7734c", "1681f14701")
    assert "login" not in socket.gethostname() and torch.cuda.is_available()
    out = Path("rigid")/name
    out.mkdir(parents=True, exist_ok=True)
    parent = SRC/"dense"/name
    ref = json.loads((parent/"result.json").read_text())
    saved = SRC/"qe"/name/"out"/"eq.save"
    gpu = SRC/"gpu"/name
    ckpt = Path("../v22/train/PxD-World-v22-Paired-SADL.pt")
    inputs = dict(script=SRC/"dense_epc.py", engine=Path(epc.__file__),
                  integration=Path(v22_dense.__file__), checkpoint=ckpt,
                  modes=gpu/"dense_modes.npz", cartesian=parent/"cartesian.npz",
                  qe_xml=saved/"data-file-schema.xml", spectra=parent/"spectra.json")
    checks = {k+"_sha256":digest(p) for k,p in inputs.items()}
    for k,v in checks.items():
        if ref[k] != v:
            raise ValueError(f"Input hash mismatch: {k}: {v} vs {ref[k]}")
    checks["parent_result_sha256"] = digest(parent/"result.json")
    checks["driver_sha256"] = digest(__file__)
    meta = dict(id=name, started_utc=datetime.now(timezone.utc).isoformat(),
                host=socket.gethostname(), device=torch.cuda.get_device_name(),
                inputs=checks, kmesh=MESH, qmesh=MESH, supercell=REPS,
                sigma_mRy=SIGMA_MRY, mu_star=MU, new_dft_runs=0,
                model_evaluations=54, displaced_dft_probes=0, dfpt_runs=0, wannier90_runs=0)
    wave = epc.QEWave(saved)
    atoms = read(gpu/"relaxed.traj")
    with np.load(inputs["modes"]) as f:
        modes = dict(f)
    check_modes(modes)
    np.testing.assert_array_equal(wave.symbols, atoms.get_chemical_symbols())
    np.testing.assert_array_equal(wave.symbols, modes["symbols"])
    np.testing.assert_allclose(wave.cell, atoms.cell, atol=1e-6)
    offset = (wave.positions-atoms.positions) @ np.linalg.inv(wave.cell)
    np.testing.assert_allclose(offset, np.rint(offset), atol=5e-7, rtol=0)
    np.testing.assert_allclose(atoms.positions, modes["positions"], atol=1e-8)
    np.testing.assert_allclose(wave.weights, 1/wave.nk, atol=1e-12)
    assert wave.nk == np.prod(MESH)
    pp = {s: saved/f"{s}.upf" for s in sorted(set(wave.symbols))}
    meta["upf_sha256"] = {s:digest(p) for s,p in pp.items()}
    assert meta["upf_sha256"] == ref["upf_sha256"]
    pseud = {s:epc.NCUPF.read(p) for s,p in pp.items()}
    kb = epc.KBCorrection(wave, atoms.positions, [pseud[s] for s in wave.symbols])
    np.testing.assert_allclose(sum(p.zval for p in kb.upfs), wave.nelec)
    rho = wave.density()
    meta["nelec"] = float(wave.nelec)
    meta["pw_fermi_eV"] = float(wave.fermi)
    t1 = perf_counter()
    path = out/"potential.npy"
    if path.exists() and "--resume" in sys.argv:
        cached = json.loads((out/"potential.json").read_text())
        assert cached["inputs"] == checks and digest(path)==cached["potential_sha256"]
        dv = np.load(path)
        t2 = t1+cached["timings_s"]["deformation"]
        t3 = t2+cached["timings_s"]["local_vertex"]
        meta["cache"] = cached
    else:
        drho, audit = deformation_response(atoms,wave.shape,ckpt)
        torch.cuda.empty_cache()
        save(out/"density.json", audit)
        t2 = perf_counter()
        dv = epc.nc_local_derivatives(wave.cell, atoms.positions, kb.upfs, REPS,
                rho,drho,ecutrho_Ry=wave.ecutrho_Ry,device="cuda")
        del drho
        np.save(path,dv)
        t3 = perf_counter()
    meta["density_sha256"] = digest(out/"density.json")
    meta["potential_sha256"] = digest(path)
    meta["timings_s"] = dict(load=t1-start,deformation=t2-t1,local_vertex=t3-t2)
    if "cache" not in meta:
        save(out/"potential.json",meta)
    print("Potential ready", meta["timings_s"])
    t4 = perf_counter()
    ws = epc.WignerSeitz(wave.cell, atoms.positions, REPS, dv.shape[1:])
    meta["timings_s"]["wigner_seitz"] = perf_counter()-t4
    import rigid_sweep
    meta["inputs"]["sweep_sha256"] = digest(rigid_sweep.__file__)
    rigid_sweep.run(wave, ws, dv, kb, modes, out, parent, ref, meta)
    meta["timings_s"]["total_this_invocation"] = perf_counter()-start
    meta["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    save(out/"result.json", meta)
    print(name, "finished",meta["timings_s"])


if __name__=="__main__":
    main(sys.argv[1])
