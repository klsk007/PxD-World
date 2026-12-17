"""Compute the tail of a slow shard in reverse, promoting only unclaimed results."""
import sys
from pathlib import Path
import subprocess
import json
import socket
assert "login" not in socket.gethostname()
from tempfile import mkdtemp
Path("balance").mkdir(exist_ok=True)
stage = Path(mkdtemp(dir="balance"))
if sys.argv[1] == "--ids":
    candidates = sys.argv[2:]
else:
    index, count = map(int, sys.argv[1:])
    candidates = [p.stem for p in sorted(Path("cifs").glob("*.cif"))[index::12][::-1][:count]]
ids = [i for i in candidates if not (Path("gpu")/i).exists()]
if ids:
    cmd = [sys.executable, "-u", "gpu_screen.py", "--checkpoint",
           "../v22/train/PxD-World-v22-Paired-SADL.pt", "--out", str(stage), "--ids", *ids]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if line.startswith("done "):
                _, uid, status, *_ = line.split()
                to = Path("gpu")/uid
                if not to.exists() and status in ("stable","unstable"):
                    (stage/uid).rename(to)
                    print("promoted", uid, flush=True)
    sys.exit(proc.returncode)
