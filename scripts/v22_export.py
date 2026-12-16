"""Collect files from a finished v22/epc stage without copying wavefunctions or POTCARs."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

for version in sys.argv[1:]:
    if version not in {"v21", "v21_large", "v22", "v22_large"}:
        raise ValueError(version)
    with tarfile.open(version+"_bundle.tar.gz", "w:gz") as bundle:
        for name in ("mgb2", "h3s"):
            root = Path(version, name)
            result = json.loads((root/"dense.json").read_text())
            cart = root/"cartesian.npz"
            assert result["cartesian_sha256"] == hashlib.sha256(cart.read_bytes()).hexdigest()
            assert result["kmesh"] == [24]*3
            if version == "v22":
                bundle.add(root/"dense.json", f"{name}_dense_epc.json")
            bundle.add(cart, f"{version}_{name}_cartesian.npz")
            keep = {k: v for k, v in result.items() if k not in ("converged", "frozen_trial", "qpoints")}
            for data in ["density", "optical"]+([] if version.endswith("_large") else ["validation"]):
                keep[data] = json.loads((root/f"{data}.json").read_text())
            path = root/"controls.json"
            path.write_text(json.dumps(keep, indent=2, allow_nan=False)+"\n")
            bundle.add(path, f"controls/{version}_{name}.json")

