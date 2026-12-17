"""Stream missing QE wavefunctions, densities and saved UPFs from this run over SSH."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import time

HOST="xin.chen@hpclogin.sdiat.cn"
KEY="C:/Users/DELL/.ssh/hpclogin_sdiat_ed25519"
ROOT="/public/home/xin.chen/running/PxD_EPC/gnome_supercond_screen"
def transfer(uid):
    path=Path("qe")/uid/"out"/"eq.save"
    def valid(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest() == hashes[p.as_posix()]
    files=[Path(p) for p in hashes if Path(p).parent==path]
    need={p.as_posix() for p in files if not p.exists() or not valid(p)}
    assert len(files)>=217 and all(re.fullmatch("qe/[a-f0-9]{10}/out/eq.save/[A-Za-z0-9.-]+",p) for p in need)
    if need:
        cmd="cd "+ROOT+" && tar -cf - "+" ".join(sorted(need))
        with subprocess.Popen(["ssh","-T","-i",KEY,HOST,cmd],stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout,mode="r|",bufsize=1024*1024) as archive:
                for item in archive:
                    assert item.isfile() and item.name in need
                    out=Path(item.name)
                    temp=out.with_suffix(".transfer")
                    h=hashlib.sha256()
                    with archive.extractfile(item) as src,temp.open("wb") as dst:
                        while buf:=src.read(1024*1024):
                            h.update(buf)
                            dst.write(buf)
                    assert h.hexdigest()==hashes[item.name],item.name
                    temp.replace(out)
                    need.remove(item.name)
            assert proc.wait()==0 and not need
    print(uid,"verified",len(files),flush=True)
    return uid,dict(files=len(files),bytes=sum(p.stat().st_size for p in files))

if __name__=="__main__":
    start=time.monotonic()
    hashes={p:d for d,p in (line.split() for line in Path("qe_save.sha256").read_text().splitlines())}
    uids=[p.parent.name for p in Path("qe").glob("*/result.json")]
    assert len(uids)==12
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=dict(pool.map(transfer,uids))
    report=dict(verified=results,seconds=time.monotonic()-start,sha256=hashlib.sha256(Path("qe_save.sha256").read_bytes()).hexdigest())
    Path("qe_archive.json").write_text(json.dumps(report,indent=2)+"\n")
