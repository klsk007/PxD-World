"""Fetch scalar PBE NC PseudoDojo standard files for the GNoME whitelist."""
from concurrent.futures import ThreadPoolExecutor
from base64 import b64decode
from hashlib import sha1, sha256
import json
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

COMMIT = "823b18f7701b6303e0e69114eaa645173f706600"
REPO = "PseudoDojo/ONCVPSP-PBE-SR"
ELEMENTS = """La Y Sc Lu Mg Ca Sr Ba Li Na K Be Al Ga In Sn Pb Bi Ti Zr Hf V Nb Ta Mo W
Tc Re Ru Os Rh Ir Pd Pt Cu Ag Au Zn Cd Si Ge P As S Se Te H B C N""".split()
ROOT = Path(__file__).resolve().parent


def check_header(data, element):
    h = ET.fromstring(data).find("PP_HEADER").attrib
    if (h["element"].strip(), h["pseudo_type"], h["relativistic"],
            h["functional"], h["has_so"]) != (element, "NC", "scalar", "PBE", "F"):
        raise ValueError(f"Invalid scalar PBE NC UPF {element}: {h}")
    return dict(sha256=sha256(data).hexdigest(), z_valence=float(h["z_valence"]),
                nlcc=h["core_correction"] == "T", n_beta=int(h["number_of_proj"]))


def fetch():
    with urlopen(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1") as f:
        tree = json.load(f)
    blobs = {v["path"]: v["sha"] for v in tree["tree"] if v["type"] == "blob"}
    directory = ROOT / "pseudo"
    directory.mkdir(exist_ok=True)

    def get(element):
        key = f"{element}/{element}_std.upf"
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{key}"
        upf = directory / f"{element}.upf"
        if upf.is_file():
            data = upf.read_bytes()
        else:
            try:
                with urlopen(url) as stream:
                    data = stream.read()
            except OSError:
                with urlopen(f"https://api.github.com/repos/{REPO}/git/blobs/{blobs[key]}") as stream:
                    data = b64decode(json.load(stream)["content"])
        digest = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if blobs[key] != digest:
            raise ValueError(f"Git blob mismatch for {element}")
        record = dict(url=url, git_blob=digest, **check_header(data, element))
        if not upf.exists():
            upf.write_bytes(data)
        print(element, digest, flush=True)
        return element, record

    with ThreadPoolExecutor(max_workers=6) as pool:
        metadata = dict(pool.map(get, sorted(ELEMENTS)))
    (ROOT / "pseudo.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (ROOT / "pseudo.sha256").write_bytes("".join(
        f"{v['sha256']}  pseudo/{element}.upf\n" for element, v in metadata.items()).encode())


if __name__ == "__main__":
    fetch()
