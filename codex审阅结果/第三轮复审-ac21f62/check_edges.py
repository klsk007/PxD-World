"""Extra checks for ac21f62. Run with python check_edges.py PATH_TO_REPO."""
import sys
import tempfile
import io
import json
import contextlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from ase import Atoms
from ase.io import write
from ase.geometry import find_mic

repo = Path(sys.argv[1]).resolve()
sys.dont_write_bytecode = True
sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
from pxd_epc import PxDEPCModel
from pxd_epc.trainer import HydrideSample
import run_hydride_ablation as abl


def skew():
    torch.manual_seed(20)
    cell = [[6, 0, 0], [3, 3 * np.sqrt(3), 0], [0, 0, 6]]
    a = Atoms("HeH", scaled_positions=[[0, 0, 0], [0, 0, 0.25]], cell=cell, pbc=True)
    b = a.copy()
    b.positions[1] += np.array([0.49, 0.48, 0.0]) @ a.cell.array
    df = np.array([[-1., 0, 0], [1., 0, 0]])
    ref = HydrideSample("A_100GPa_ref", a, forces=np.zeros_like(df))
    val = HydrideSample("A_100GPa_mode_03", b, forces=df, ref_id=ref.sample_id, split="val")
    u, _ = find_mic(b.positions - a.positions, a.cell, a.pbc)
    candidates = [(b.positions[1] - a.positions[1]) - np.array([i, j, k]) @ a.cell.array
                  for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)]
    assert np.allclose(min(candidates, key=np.linalg.norm), u[1])
    check = {"ase_and_enumeration_disp_A": float(np.linalg.norm(u)),
             "ase_and_enumeration_k_eV_A2": float(-np.sum(df * u) / np.sum(u*u))}
    try:
        res = abl.evaluate_full_benchmark(PxDEPCModel().eval(), [ref, val])
        mode = res["optical_mode_decomposition"][0]
        check.update(repo_disp_A=mode["disp_norm_A"], repo_k_eV_A2=mode["k_mode_dft_eV_A2"])
    except ValueError as exc:
        check["rejected"] = str(exc)
    return check


def groups():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        frames = []
        for k, split in enumerate(["train", "val"]):
            poscar = "H%d.vasp" % k
            atoms = Atoms("H2", positions=[[0, 0, 0], [0.85 + .1*k, 0, 0]], cell=[6]*3, pbc=True)
            write(tmp / poscar, atoms, format="vasp")
            frames.append(dict(id=("AB"[k] + "_100GPa_ref"), structure=poscar,
                               forces=[[.2, 0, 0], [-.2, 0, 0]], split=split))
        manifest = tmp / "manifest.json"
        manifest.write_text(json.dumps(frames), encoding="utf8")
        check = {}
        for flags in (["--test-groups"], ["--test-groups", "B_100GPa"]):
            out = tmp / ("out%d" % len(flags))
            args = ["run_hydride_ablation.py", "--manifest", str(manifest), "--out-dir", str(out),
                    "--arms", "0", "--device", "cpu"] + flags
            try:
                with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                    abl.main()
                check[" ".join(flags)] = json.loads((out / "res_arm0.json").read_text(encoding="utf8"))["eval_split"]
            except (ValueError, SystemExit) as exc:
                check[" ".join(flags)] = "rejected: " + str(exc)
        return check


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(json.dumps({"skew_cell": skew(), "eval_split": groups()}, indent=2, allow_nan=False))
