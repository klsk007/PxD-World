"""All four arms on six synthetic frames. This tests plumbing only, not physical accuracy."""
from pathlib import Path
import argparse
import contextlib
import hashlib
import io
import json
import sys
import tempfile
from unittest.mock import patch
import numpy as np
import torch
from ase import Atoms

p = argparse.ArgumentParser()
p.add_argument("repo", type=Path)
p.add_argument("--output", type=Path, required=True)
args = p.parse_args()
repo = args.repo.resolve()
sys.path[:0] = [str(repo/"src"), str(repo/"scripts")]
sys.dont_write_bytecode = True
torch.set_num_threads(2)
from pxd_epc.vasp_io import write_chgcar
import run_hydride_ablation as abl

with tempfile.TemporaryDirectory() as folder:
    d = Path(folder)
    frames = []
    for n, group in enumerate(("A_100GPa", "B_110GPa", "C_120GPa")):
        for j, suffix in enumerate(("ref", "mode_01")):
            sid = group + "_" + suffix
            bond = .9 + .07*n + .03*j
            a = Atoms("H2", positions=[[0,0,0],[bond,0.,0.]],cell=[6.]*3,pbc=True)
            rho = np.zeros((4,4,4))
            rho[0,0,0],rho[1,0,0] = .001*(1+j),-.001*(1+j)
            write_chgcar(d/(sid+".CHGCAR"), a, rho+2./216.)
            np.savez(d/(sid+".npz"),deformation_density=rho)
            f = .04*(n+1) - .01*j
            frames.append(dict(id=sid, chgcar=sid+".CHGCAR", deform_npz=sid+".npz",
                ref_id=(group+"_ref" if j else None), energy=-1.+f, dos_ef=.4,
                forces=[[f,0,0],[-f,0,0]], stress=[0.]*6, nelect=2.))
    manifest = d/"manifest.json"
    manifest.write_text(json.dumps(frames),encoding="utf8")
    argv = ["run_hydride_ablation.py","--manifest",str(manifest),"--out-dir",str(d),
            "--arms","0,1,2,3","--epochs","1","--probes","8","--select-metric","joint",
            "--val-groups","B_110GPa","--test-groups","C_120GPa","--device","cpu"]
    with patch.object(sys,"argv",argv), contextlib.redirect_stdout(io.StringIO()):
        abl.main()
    raw = json.loads((d/"ablation_results.json").read_text(encoding="utf8"))
    json.dumps(raw,allow_nan=False)
    out = dict(partition=raw["partition_summary"],arms={})
    for arm in range(4):
        res = json.loads((d/f"res_arm{arm}.json").read_text(encoding="utf8"))
        summary = dict(eval_split=res["eval_split"], n=res["n_evaluated_samples"],
                       paired=len(res["optical_mode_decomposition"]))
        assert summary==dict(eval_split="test",n=2,paired=1)
        if arm==0:
            summary["pretrained"]=res["is_pretrained_zero_shot"]
        else:
            path, = d.glob(f"arm{arm}_*.pt")
            summary["epoch"]=res["selected_epoch"]
            summary["checkpoint_sha_match"]=hashlib.sha256(path.read_bytes()).hexdigest()==res["checkpoint_sha256"]
            assert summary["epoch"]==1 and summary["checkpoint_sha_match"]
        out["arms"][str(arm)] = summary
args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
