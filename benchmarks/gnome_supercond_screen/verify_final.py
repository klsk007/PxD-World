"""Independent end-to-end checks of archived files, spectral integrals and exports."""
import csv
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from scipy.constants import e, k, physical_constants
from scipy.stats import rankdata


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check():
    assert __debug__
    d=json.loads(Path("summary.json").read_text())
    for p,h in d["sha256"].items():
        assert digest(p)==h,p
    for p,h in d["source"].items():
        assert digest(Path("raw")/p)==h["sha256"]
    for h,p in (line.split() for line in Path("qe_save.sha256").read_text().splitlines()):
        assert digest(p)==h,p
    for i,r in d["qe"].items():
        save=Path("qe",i,"out","eq.save")
        assert len(list(save.glob("wfc*.hdf5")))==216
        bands=ET.parse(save/"data-file-schema.xml").find("output/band_structure")
        energies=np.array([np.fromstring(x.text,sep=" ") for x in bands.findall("ks_energies/eigenvalues")])
        with np.load(Path("qe",i,"bands.npz")) as record:
            np.testing.assert_allclose(np.sort(energies,axis=1)*physical_constants["Hartree energy in eV"][0],
                                       np.sort(record["energies_eV"],axis=1),rtol=2e-7)
    with open("candidates_ranked.csv",encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    assert [r["id"] for r in rows]==[r["id"] for r in d["ranked"]]
    assert all(float(a["fast_score"])>=float(b["fast_score"]) for a,b in zip(rows,rows[1:]))
    assert set(d["qe"])=={r["id"] for r in rows[:12]}
    assert set(d["dense"])=={r["id"] for r in rows if r["dense_evaluated"]=="True"}
    for i,r in d["dense"].items():
        assert digest(r["relaxed_cif"])==d["gpu"][i]["files_sha256"]["relaxed.cif"]
        data=json.loads(Path(r["spectra_file"]).read_text())
        energies=np.array(data["frequencies_meV"]).ravel()
        for spectral,row in zip(data["results"],r["results"],strict=True):
            sticks=np.array(spectral["alpha2F_weights_meV_qnu"]).ravel()
            assert np.all(sticks>=-1e-14)
            mask=energies>.1
            assert np.max(np.abs(sticks[~mask]))<1e-14
            w=energies[mask]
            a=sticks[mask]
            lam=2*math.fsum(a/w)
            log=math.exp(2*math.fsum(a/w*np.log(w))/lam)
            ratio=(2*math.fsum(a*w)/lam)**.5/log
            kelvin=log*e/(1000*k)
            mu=r["mu_star"]
            f1=(1+(lam/(2.46*(1+3.8*mu)))**1.5)**(1/3)
            f2=1+(ratio-1)/(1+(1.82*(1+6.3*mu)*ratio/lam)**2)
            tc=f1*f2*kelvin/1.2*math.exp(-1.04*(1+lam)/(lam-mu*(1+.62*lam)))
            np.testing.assert_allclose([lam,kelvin,tc],[row["lambda_epc"],row["omega_log_K"],row["tc_allen_dynes_K"]],rtol=1e-8)
    for idx,s in enumerate(["15","20","25"]):
        x=[float(r["fast_score"])*float(r[f"N_EF_both_spins_{s}mRy"]) for r in rows if r["id"] in d["dense"]]
        for metric,key in [("lambda_epc","lambda_epc"),("tc_allen_dynes_K","tc_K")]:
            y=[float(r[f"{metric}_{s}mRy"]) for r in rows if r["id"] in d["dense"]]
            rho=np.corrcoef(rankdata(x),rankdata(y))[0,1]
            np.testing.assert_allclose(rho,d["correlations_by_mRy"][s]["spearman"]["fast_x_DOS"][key])
    with Image.open("gnome_screening_summary.png") as png:
        assert png.width==4200 and abs(png.info["dpi"][0]-600)<.1
        png.verify()
    files=[p for p in sorted(Path(".").rglob("*")) if p.is_file() and not
           ("__pycache__" in p.parts or p.suffix in {".tgz",".tar"} or
            p.name in {"SHA256SUMS","preview.png"} or p.name.endswith((".tar.sha256",".tgz.sha256")))]
    # Use the authenticated transfer manifest for wavefunctions already rehashed above.
    saved={p:h for h,p in (line.split() for line in Path("qe_save.sha256").read_text().splitlines())}
    Path("SHA256SUMS").write_bytes("".join(f"{saved.get(p.as_posix()) or digest(p)}  {p.as_posix()}\n" for p in files).encode())
    print("Validated archived QE files, bands, numerical integrals, CSV ranks, Spearman statistics and PNG.")
    print(len(files),"checksums in SHA256SUMS")


if __name__=="__main__":
    check()
