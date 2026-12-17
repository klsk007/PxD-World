"""Offline spin decomposition from the saved collinear SCF XML.

The species sums only include QE's site integration regions. They cannot
replace the whole-cell magnetization in the magnetic screening step.
"""
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.constants import physical_constants
from scipy.special import erfc

HARTREE_EV = physical_constants["Hartree energy in eV"][0]


def spin_detail(folder):
    row = json.loads((folder / "result.json").read_text())
    fu = row["fu_per_cell"]
    xml = folder / "out/fm.save/data-file-schema.xml"
    digest = sha256(xml.read_bytes()).hexdigest()
    if digest != row["spin"]["xml_sha256"]:
        raise ValueError(f"Invalid XML hash for {folder.name}")
    out = ET.parse(xml).find("output")
    mag = out.find("magnetization")
    sites, by_species = [], {}
    for atom in mag.findall("Scalar_Site_Magnetic_Moments/SiteMagnetization"):
        species = atom.get("species")
        value = float(atom.text)
        sites.append(dict(index=int(atom.get("atom")), species=species, moment_muB=value))
        by_species[species] = by_species.get(species, 0.) + value/fu
    band = out.find("band_structure")
    krows = band.findall("ks_energies")
    weights = np.array([float(k.find("k_point").get("weight")) for k in krows])
    np.testing.assert_allclose(weights, 1/len(krows), rtol=1e-8)
    nk, nbnd = len(krows), int(band.findtext("nbnd_up"))
    ef = float(band.findtext("fermi_energy"))
    sigma = float(band.find("smearing").get("degauss"))
    if band.findtext("smearing").strip() != "gaussian" or band.findtext("lsda") != "true":
        raise ValueError("Expected a Gaussian-smeared LSDA calculation")
    def array(key):
        return np.array([np.fromstring(k.findtext(key), sep=" ") for k in krows]).reshape(nk, 2, nbnd)
    rel = array("eigenvalues") - ef
    occ = array("occupations")
    np.testing.assert_allclose(occ, erfc(rel/sigma)/2, atol=1e-7)
    ne = weights @ occ.sum(axis=2)
    np.testing.assert_allclose(ne.sum(), row["input"]["nelec"], atol=1e-7, rtol=0)
    np.testing.assert_allclose(ne[0]-ne[1], float(mag.findtext("total")), atol=1e-5)
    kernel = np.exp(-(rel/sigma)**2) / (sigma * HARTREE_EV * np.sqrt(np.pi))
    dos = weights @ kernel.sum(axis=2) / fu
    result = dict(xml_path=f"qe/{folder.name}/out/fm.save/data-file-schema.xml",
                  xml_sha256=digest, gaussian_mRy=sigma*2000, fermi_eV=ef*HARTREE_EV,
                  site_moments=sites, site_sum_by_species_muB_fu=by_species,
                  site_note="Partial QE site integrations, interstitial magnetization excluded.",
                  N_EF_both_spins_states_eV_fu=float(dos.sum()))
    for i, spin in enumerate(("up", "down")):
        bands = rel[:, i] * HARTREE_EV
        result[spin] = dict(
            N_EF_states_eV_fu=float(dos[i]), electrons_fu=float(ne[i]/fu),
            bands_straddling_fermi_one_based=(np.flatnonzero(
                (bands.min(axis=0) < 0) & (bands.max(axis=0) > 0))+1).tolist(),
            band_ranges_within_1eV=[
                dict(band_one_based=j+1, min_rel_eV=float(col.min()), max_rel_eV=float(col.max()))
                for j, col in enumerate(bands.T) if col.min() <= 1.0 and col.max() >= -1.0])
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    results = {p.parent.name: spin_detail(p.parent) for p in sorted((root / "qe").glob("*/result.json"))}
    if not results:
        raise SystemExit("No audited SCFs")
    (root / "spin_analysis.json").write_bytes((json.dumps(results, indent=2, allow_nan=False) + "\n").encode())
