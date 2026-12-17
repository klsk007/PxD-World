"""Recalculate charge closure, DOS, Lowdin PDOS and both moment/energy checks.

Run python qe_verify.py [Formula ...] on the archived files without MPI or GPU.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np
from scipy.constants import physical_constants
from scipy.special import erfc


def checked(path, wanted):
    if sha256(path.read_bytes()).hexdigest() != wanted:
        raise ValueError(f"SHA-256 mismatch for {path}")


def verify(root, tag):
    folder = root / "qe" / tag
    row = json.loads((folder / "result.json").read_text())
    eq = folder / "out/eq.save/data-file-schema.xml"
    fm = folder / "out/fm.save/data-file-schema.xml"
    spin = row["spin"]
    for name, wanted in row["sha256"].items():
        if name in ("charge-density.hdf5", "atomic_proj.xml"):
            path = eq.parent / name
            if not path.exists():
                continue
        elif name == eq.name:
            path = eq
        else:
            path = folder / name
        checked(path, wanted)
    checked(fm, spin["xml_sha256"])
    inp = row["input"]
    for name in ("scf", "spin", "proj"):
        checked(folder / f"{name}.in", inp[f"{name}_in_sha256"])
    if inp != json.loads((folder / "input.json").read_text()):
        raise ValueError("Mismatched input metadata")
    fu = row["fu_per_cell"]
    nm, mag = (ET.parse(path).find("output") for path in (eq, fm))
    for saved in (nm, mag):
        if saved.findtext("convergence_info/scf_conv/convergence_achieved") != "true":
            raise ValueError("Unconverged XML")
    if nm.findtext("magnetization/lsda") != "false" or mag.findtext("magnetization/lsda") != "true":
        raise ValueError("Mismatched spin settings")
    if int(nm.find("atomic_structure").get("nat")) != 9*fu:
        raise ValueError("Bad cell normalization")
    ry = physical_constants["Rydberg constant times hc in eV"][0]
    energy = float(nm.findtext("total_energy/etot"))
    de = float(mag.findtext("total_energy/etot")) - energy
    np.testing.assert_allclose(de*2e3*ry/fu, spin["delta_E_meV_fu"], atol=1e-9)
    for moment in ("absolute", "total"):
        np.testing.assert_allclose(float(mag.findtext("magnetization/"+moment))/fu,
                                   spin[moment + "_magnetization_muB_fu"], atol=1e-12)
    stress = np.fromstring(nm.findtext("stress"), sep=" ").reshape(3, 3)
    p = (stress.trace()/3*physical_constants["Hartree energy"][0]*1e-9
         / physical_constants["Bohr radius"][0]**3)
    np.testing.assert_allclose(p, row["pressure_GPa"], rtol=1e-7, atol=1e-9)
    eigen = np.asarray([np.fromstring(x.text, sep=" ")
                        for x in nm.findall("band_structure/ks_energies/eigenvalues")])*2*ry
    with np.load(folder / "bands.npz") as b:
        energies = b["energies_eV"]
        raw = eq.parent / "atomic_proj.xml"
        if raw.is_file():
            states = {int(i) for i in re.findall(r"state\s*#\s*(\d+):\s*atom\s+\d+\s*\(\s*H\s*\)",
                                                 (folder / "proj.out").read_text())}
            if len(states) != 6*fu:
                raise ValueError("Wrong H orbital count")
            amplitudes = np.array([[np.fromstring(p.text, sep=" ").reshape(-1, 2)
                                    for p in block if int(p.get("index")) in states]
                                   for block in ET.parse(raw).findall("EIGENSTATES/PROJS")])
            np.testing.assert_allclose(np.sum(amplitudes**2, axis=(1, 3)), b["weight_H_s"])
        np.testing.assert_allclose(eigen, energies, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(energies - row["qe_fermi_eV"], b["energies_rel_eV"])
        mesh = np.array(inp["k_mesh"])
        np.testing.assert_allclose(b["kweights"], 1/len(energies))
        k = b["kpoints"] * mesh
        np.testing.assert_allclose(k, np.rint(k), rtol=0, atol=1e-7)
        if np.unique(np.rint(k) % mesh, axis=0).shape[0] != len(k) or len(k) != np.prod(mesh):
            raise ValueError("Bad k mesh")
        for item in row["dos"]:
            sigma = item["sigma_mRy"] * ry/1000
            z = (energies - item["gaussian_fermi_eV"]) / sigma
            np.testing.assert_allclose(erfc(z).sum()/len(z), inp["nelec"], rtol=0, atol=1e-8)
            kernel = 2*np.exp(-z*z)/(len(z)*sigma*np.sqrt(np.pi)*fu)
            np.testing.assert_allclose(kernel.sum(), item["dos_both_spins_eV_fu"], rtol=1e-7)
            pdos = item["orbital_PDOS_states_eV_fu"]
            for name, value in pdos.items():
                np.testing.assert_allclose((kernel*b["weight_"+name]).sum(), value, rtol=1e-7, atol=1e-10)
            if item["sigma_mRy"] == 20:
                np.testing.assert_allclose(row["N_EF_states_eV_fu"], kernel.sum(), rtol=1e-7)
                np.testing.assert_allclose(row["H_PDOS_EF_states_eV_fu"], pdos["H_s"])
    print(tag, "verified SCF, spin, pressure, charge, DOS and PDOS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*")
    root = Path(__file__).resolve().parent
    tags = parser.parse_args().tags or sorted(p.parent.name for p in (root / "qe").glob("*/result.json"))
    if not tags:
        parser.error("No QE results found")
    for tag in tags:
        verify(root, tag)
