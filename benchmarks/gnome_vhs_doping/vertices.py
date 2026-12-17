"""Fetch both original vertex archives and verify the aggregate hashes in result.json."""
import subprocess,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
def run(tag):
    root=Path("rigid")/tag
    dest=root/"vertices"
    topo=hashlib.sha256()
    if "--fetch" in sys.argv:
        assert not dest.exists()
        subprocess.run(["scp","-O","-i","C:/Users/DELL/.ssh/hpclogin_sdiat_ed25519","-r",
           "xin.chen@hpclogin.sdiat.cn:/public/home/xin.chen/running/PxD_EPC/gnome_vhs_doping/rigid/"+tag+"/vertices",str(root)+"/"],check=True)
    assert len(list(dest.glob("*.npz")))==216
    rows={}
    for i in range(216):
        path=dest/f"{i:03d}.npz"
        h=hashlib.sha256(path.read_bytes())
        rows[path.name]=h.hexdigest()
        topo.update(h.digest())
    result=json.loads((root/"result.json").read_text())
    assert topo.hexdigest()==result["vertex_hashes_sha256"]
    assert rows["000.npz"]==hashlib.sha256((root/"gamma.npz").read_bytes()).hexdigest()
    print(tag,"verified 216 q-point vertex archives",topo.hexdigest(),flush=True)
    return dict(files=rows,aggregate_sha256=topo.hexdigest(),directory=dest.as_posix())
keys=["0f97a7734c","1681f14701"]
with ThreadPoolExecutor(max_workers=2) as workers:
    results=dict(zip(keys,workers.map(run,keys)))
Path("rigid/vertices.json").write_bytes((json.dumps(results,indent=2)+"\n").encode())
