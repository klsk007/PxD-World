"""Mirror QE restart data and model potential caches, with file-by-file SHA-256 checks."""
from pathlib import Path
import json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from summarize import get,export,digest,REMOTE
cache=Path("raw_cache")
def copy(path):
    dest=cache/path
    source="xin.chen@hpclogin.sdiat.cn:"+REMOTE+"/"+path
    if "--fetch" in sys.argv and not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(["scp","-O","-i","C:/Users/DELL/.ssh/hpclogin_sdiat_ed25519","-r",
                        source,dest.parent.as_posix()+"/"],check=True)
    assert dest.exists()
    if path.endswith(".npy"):
        files={path:get(Path(path).parent/"result.json")["potential_sha256"]}
    else:
        files={p:h for h,p in (s.split("  ") for s in Path("qe_save.sha256").read_text().splitlines())
               if p.startswith(path+"/")}
    assert files
    sizes=[]
    for f,h in files.items():
        assert digest(cache/f)==h,f
        sizes.append((cache/f).stat().st_size)
    print(path,len(files),"verified files",sum(sizes),"bytes",flush=True)
    return dict(checked_files=len(files),bytes=sum(sizes),local_path=dest.as_posix())

paths=[p.parent.as_posix()+"/out" for p in sorted(Path("qe").glob("*/result.json"))]
paths+=[f"rigid/{tag}/potential.npy" for tag in ("0f97a7734c","1681f14701")]
with ThreadPoolExecutor(max_workers=3) as pool:
    data=dict(zip(paths,pool.map(copy,paths)))
export("raw_archive.json",data)
