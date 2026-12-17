"""Offline validation from the benchmark directory. Never starts QE or GPU jobs."""
import os,subprocess,sys
from pathlib import Path
from hashlib import sha256
import json

os.chdir(Path(__file__).resolve().parent)
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                  PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=os.pathsep.join(["../../src","../../scripts"]))
def run(*args):
    subprocess.run([sys.executable,"-B",*args],check=True)
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))

def verify():
    from check_q import check
    import numpy as np
    from ase.io import read
    for base,out in [("gpu","q_check.json"),("ifc_222","q_check_222.json")]:
        for tag,saved in load(out)["candidates"].items():
            fresh=check(Path(base)/tag)
            assert fresh["files_sha256"]==saved["files_sha256"]
            for key,r in fresh["meshes"].items():
                old=saved["meshes"][key]
                assert old["dynamically_stable"]==r["dynamically_stable"]
                np.testing.assert_allclose(old["min_nontranslation_meV"],r["min_nontranslation_meV"],atol=1e-6)
            print(base,tag,"verified q sampling")
    for name,rec in load("manifest.json").items():
        row=load(f"gpu/{name}/result.json")
        assert row["checkpoint_sha256"]==sha(Path("../../checkpoints/PxD-World-v22-Paired-SADL.pt"))
        init=read(f"cifs/{name}.cif")
        inp=Path("../gnome_supercond_screen/gpu")/rec["parent_id"]/"relaxed.traj"
        assert sha(inp)==rec["parent_traj_sha256"]
        copy=read(inp).repeat(tuple(rec["repeats"]))
        copy[rec["site_index_0based"]].symbol=rec["substitute"]
        np.testing.assert_array_equal(copy.numbers,init.numbers)
        np.testing.assert_allclose(copy.cell.array @ copy.cell.array.T,init.cell.array @ init.cell.array.T,atol=1e-7)
        delta=copy.get_scaled_positions()-init.get_scaled_positions()
        np.testing.assert_allclose(delta,np.rint(delta),atol=1e-6)
    for upf in Path("pseudo").glob("*.upf"):
        assert sha(upf)==load("pseudo.json")[upf.stem]["sha256"]
    run("rigid_analyze.py","0f97a7734c","1681f14701")
    run("rigid_verify.py")
    run("qe_verify.py")
    run("qe_spin.py")
    run("dos_features.py")
    cases=[p.parent.name for p in sorted(Path("dense").glob("*/result.json"))]
    run("dense_epc.py","--verify",*cases)
    run("spectral_checks.py")
    run("ifc_sensitivity.py")
    print("Verified",len(cases),"ordered EPC calculations")

def checksum(save=False):
    if save:
        files=[p for p in sorted(Path(".").rglob("*")) if p.is_file() and p.name!="SHA256SUMS"
               and "__pycache__" not in p.parts and not p.name.endswith("preview.png")]
        Path("SHA256SUMS").write_bytes("".join(f"{sha(p)}  {p.as_posix()}\n" for p in files).encode("utf8"))
    lines=Path("SHA256SUMS").read_text(encoding="utf8").splitlines()
    for line in lines:
        h,f=line.split("  ",1)
        if sha(Path(f))!=h:
            raise ValueError(f"Checksum mismatch {f}")
    print(len(lines),"verified file checksums")

if __name__=="__main__":
    if "--seal" in sys.argv or "--check" in sys.argv:
        checksum("--seal" in sys.argv)
    else:
        verify()

