"""Reproject the Li/Mg Cartesian Grams using the shorter, still passing IFC."""
import os,sys
from pathlib import Path
sys.path[1:1]=["../../src","../../scripts"]
from dense_epc import project,reduced,digest
from summarize import get,export,TC
import numpy as np

name="LiMgZr2H12Ru2"
gpu=Path("gpu")/name
out=Path("dense")/name
audit=get("q_check.json")["candidates"][name]["meshes"]["12x12x12"]
assert audit["dynamically_stable"]
assert get(gpu/"result.json")["files_sha256"]["dense_modes.npz"]==digest(gpu/"dense_modes.npz")
dense=get(out/"result.json")
assert dense["cartesian_sha256"]==digest(out/"cartesian.npz")
with np.load(gpu/"dense_modes.npz") as modes,np.load(out/"cartesian.npz") as tensor:
    old=reduced(project(tensor,modes))
record=dict(name=name,reference="1x2x2 force constants, same 3x6x6 k and q, 1x2x2 electronic response",
            main="2x2x2 force constants",modes_sha256=digest(gpu/"dense_modes.npz"),
            cartesian_sha256=dense["cartesian_sha256"],short_IFC=old,
            delta_Tc_short_minus_main_K=[s[TC]-p[TC] for s,p in zip(old,dense["results"],strict=True)])
export("ifc_sensitivity.json",record)
print(name,[(r["sigma_mRy"],r["lambda_epc"],r[TC]) for r in old],record["delta_Tc_short_minus_main_K"])

