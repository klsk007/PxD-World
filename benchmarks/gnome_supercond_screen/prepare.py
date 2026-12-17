"""Select and verify all qualifying entries from the Dec 2024 Google GNoME snapshot."""
import csv
import hashlib
import json
import math
import re
import time
import zipfile
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve
from ase.io import read
from fetch_dojo import ELEMENTS

URL = "https://storage.googleapis.com/gdm_materials_discovery/gnome_data/"
FILES = {"stable_materials_summary.csv": "85b07d27a8d9e6b1f195f5677801ae12",
         "by_id.zip": "99f55313aaf7a912cf87f3be3426323f"}


def digest(file, alg="sha256"):
    with open(file, "rb") as stream:
        return hashlib.file_digest(stream, alg).hexdigest()


def main():
    start = time.monotonic()
    raw = Path("raw")
    raw.mkdir(exist_ok=True)
    source = {}
    for file, md5 in FILES.items():
        path = raw/file
        if not path.exists():
            urlretrieve(URL+file, path)
        assert digest(path, "md5") == md5
        source[file] = dict(md5=md5, sha256=digest(path), url=URL+file, bytes=path.stat().st_size)
    upfs = json.loads(Path("pseudo.json").read_text())
    for symbol, entry in upfs.items():
        assert digest(Path("pseudo", symbol+".upf")) == entry["sha256"]
    counts, qualified, missing = Counter(), [], []
    with (raw/"stable_materials_summary.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            counts["catalog"] += 1
            de = float(row["Decomposition Energy Per Atom"])
            if not de <= .025:
                continue
            counts["decomp_le_25_meV"] += 1
            comp = {k:int(n) for k,n in re.findall(r"([A-Z][a-z]?)(\d+)",row["Composition"])}
            n = int(row["NSites"])
            assert sum(comp.values()) == n
            if not set(comp).issubset(ELEMENTS):
                continue
            counts["whitelist"] += 1
            light = sum(comp.get(k,0) for k in "BCNH")/n
            if light < .45:
                continue
            counts["light_fraction_ge_045"] += 1
            if n > 10:
                continue
            counts["sites_le_10"] += 1
            sg = int(row["Space Group Number"])
            if sg < 75:
                continue
            counts["sg_ge_75"] += 1
            system = row["Crystal System"]
            if system not in {"cubic","hexagonal","tetragonal"}:
                continue
            counts["target_systems"] += 1
            if not set(comp).issubset(upfs):
                missing.append([row["MaterialId"], sorted(set(comp)-set(upfs))])
                continue
            counts["upfs"] += 1
            gap = float(row["Bandgap"] or 'nan')
            qualified.append(dict(id=row["MaterialId"], formula=row["Reduced Formula"],
                                  composition=comp, nsites=n, sg=sg, system=system,
                                  symbol=row["Space Group"], light_fraction=light,
                                  decomp_eV_atom=de, all_hull_eV_atom=float(row["Decomposition Energy Per Atom All"]),
                                  catalog_gap_eV=gap if math.isfinite(gap) else None,
                                  volume_A3=float(row["Volume"])))
    chosen = {}
    for row in sorted(qualified, key=lambda t: (t["all_hull_eV_atom"], t["decomp_eV_atom"], t["id"])):
        chosen.setdefault((row["formula"],row["sg"]), row)
    counts["formula_sg_unique"] = len(chosen)
    cifs = Path("cifs")
    cifs.mkdir(exist_ok=True)
    with zipfile.ZipFile(raw/"by_id.zip") as z:
        for row in chosen.values():
            out = cifs/(row["id"]+".cif")
            out.write_bytes(z.read("by_id/"+row["id"]+".CIF"))
            atoms = read(out)
            assert len(atoms)==row["nsites"] and Counter(atoms.get_chemical_symbols())==row["composition"], row
            assert abs(atoms.get_volume()-row["volume_A3"]) < 0.001, row
            row["cif_sha256"]=digest(out)
            counts["verified_cifs"] += 1
    assert {p.stem for p in cifs.glob("*.cif")}=={t["id"] for t in chosen.values()}
    Path("inputs.sha256").write_bytes("".join(
        f"{r['cif_sha256']}  cifs/{r['id']}.cif\n" for r in chosen.values()).encode())
    manifest = dict(counts=counts, sources=source, whitelist=ELEMENTS, missing_upfs=missing,
                    selected=list(chosen.values()), preparation_seconds=time.monotonic()-start)
    Path("manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    print(counts, missing, flush=True)


if __name__ == "__main__":
    main()
