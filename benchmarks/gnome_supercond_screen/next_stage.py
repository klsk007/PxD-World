"""Print the DFT or EPC shortlist. Require complete upstream results."""
from pathlib import Path
import json
import sys
from rank import rank
m = json.loads(Path("manifest.json").read_text())
gpu = {r["id"]:json.loads((Path("gpu")/r["id"]/"result.json").read_text()) for r in m["selected"]}
assert all(r["status"] in ("stable","unstable","unconverged") for r in gpu.values())
ranked = rank(m,gpu)
ids = [r["id"] for r in ranked[:12]]
if sys.argv[1]=="dense":
    scf = {uid:json.loads((Path("qe")/uid/"result.json").read_text()) for uid in ids}
    assert all(r["converged"] and r["id"]==uid for uid,r in scf.items())
    ids = [uid for uid in ids if scf[uid]["metallic"]][:8]
else:
    assert sys.argv[1]=="qe"
print(" ".join(ids))
