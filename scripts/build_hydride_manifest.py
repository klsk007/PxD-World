"""Compile completed high-pressure hydride VASP runs into a PxD-EPC JSON manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-dir", required=True)
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    suite = Path(args.suite_dir).resolve()
    out_path = Path(args.output).resolve()
    index = json.loads((suite / "suite_index.json").read_text(encoding="utf-8"))

    manifest = []
    skipped = 0
    for item in index:
        g_dir = suite / "groups" / item["group"]
        sub_dir = g_dir / item["sub"]
        if not (sub_dir / "COMPLETE").is_file():
            skipped += 1
            continue

        rec = dict(
            id=item["id"],
            outcar=str(sub_dir / "OUTCAR"),
            split=item["split"],
            ref_id=item["ref_id"],
        )
        if (sub_dir / "DOSCAR").is_file():
            rec["doscar"] = str(sub_dir / "DOSCAR")
        if item["write_chgcar"]:
            chg = sub_dir / "CHGCAR.gz"
            if not chg.is_file():
                skipped += 1
                continue
            rec["chgcar"] = str(chg)
            rec["potcar"] = str(g_dir / "POTCAR")
        manifest.append(rec)

    # Ensure no perturbation record carries a dangling ref_id whose reference run failed to complete
    valid_ids = {rec["id"] for rec in manifest}
    filtered = []
    dangling = 0
    for rec in manifest:
        if rec["ref_id"] is not None and rec["ref_id"] not in valid_ids:
            dangling += 1
            skipped += 1
            continue
        filtered.append(rec)
    manifest = filtered

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    n_train = sum(1 for x in manifest if x["split"] == "train")
    n_val = sum(1 for x in manifest if x["split"] == "val")
    n_test = sum(1 for x in manifest if x["split"] == "test")
    n_chg = sum(1 for x in manifest if "chgcar" in x)
    print(
        f"Wrote {len(manifest)} completed VASP records (train={n_train}, val={n_val}, test={n_test}, "
        f"with_chgcar={n_chg}, skipped={skipped}, dangling_ref={dangling}) -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
