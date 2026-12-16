"""Recreate the PseudoDojo PBE scalar-relativistic set from pinned Git blobs."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET


COMMIT = "823b18f7701b6303e0e69114eaa645173f706600"
BASE = f"https://raw.githubusercontent.com/PseudoDojo/ONCVPSP-PBE-SR/{COMMIT}"
DIGESTS = {
    "B": "0684ccd9b6b3fded340d7b690c90745f075018366eb4e6c876736eb56111f799",
    "Mg": "15cdd9380687a47a1f4bc4ab5fe1f0c6d9c50891350fd8534c8f292b3ce0be14",
    "H": "38add5ec2a81b907d7ae0891de1d8353c5d60f4b53b27ed854f05c2a955d7ddf",
    "S": "7dcddbca51ad05414445cc784264d39f139300f47897ae96740f49d6ba96daa7",
}


def pseudo_metadata(root, *, fetch=False):
    output = {}
    for symbol, expected in DIGESTS.items():
        url = f"{BASE}/{symbol}/{symbol}_std.upf"
        file = root / "pseudo" / f"{symbol}.upf"
        if fetch and not file.exists():
            with urlopen(url) as stream:
                raw = stream.read()
        else:
            raw = file.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {file}")
        header = ET.fromstring(raw).find("PP_HEADER").attrib
        if (header["element"].strip(), header["functional"], header["pseudo_type"],
                header["relativistic"]) != (symbol, "PBE", "NC", "scalar"):
            raise ValueError(f"Unexpected UPF metadata for {file}")
        if fetch and not file.exists():
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(raw)
        output[symbol] = dict(url=url, sha256=expected, z_valence=float(header["z_valence"]),
                              nlcc=header["core_correction"] == "T",
                              beta_count=int(header["number_of_proj"]))
    return output


if __name__ == "__main__":
    print(pseudo_metadata(Path(__file__).resolve().parent, fetch=True))
