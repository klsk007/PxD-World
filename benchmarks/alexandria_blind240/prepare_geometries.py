"""Run locally once. Whitelist only public identities, dimension and coordinates."""
import json, hashlib
from pathlib import Path
src=Path("alexandria_blind240_dataset.json").read_bytes()
rows=json.loads(src)["materials"]
clean=[{k:r[k] for k in ("mat_id","symbols","positions","cell","dim")} for r in rows]
assert len(clean)==len(set(r["mat_id"] for r in clean))==240
assert sum(r["dim"]=="2D" for r in clean)==80
dst=Path("blind240_geometries.json")
dst.write_bytes(json.dumps(clean,sort_keys=True,allow_nan=False).encode())
print(hashlib.sha256(src).hexdigest(),hashlib.sha256(dst.read_bytes()).hexdigest())
