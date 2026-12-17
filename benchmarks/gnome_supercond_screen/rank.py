"""Prespecified shortlist. Preserve the unweighted GPU predictor for comparison."""
import json
from pathlib import Path


def rank(manifest, gpu):
    rows = []
    for m in manifest['selected']:
        uid = m['id']
        if gpu[uid]['status'] != 'stable':
            continue
        assert gpu[uid]['input_sha256'] == m['cif_sha256']
        gap = m['catalog_gap_eV']
        # Catalog gaps are approximate. Downweight apparent insulators,
        # leave unknowns fully eligible. No band gap is inferred here.
        weight = 1.0 if gap is None or gap <= 0.2 else (0.2/gap)**2
        raw = gpu[uid]['score']
        rows.append(dict(id=uid, formula=m['formula'], catalog_gap_eV=gap, gap_weight=weight,
                         softening_optical=gpu[uid]['softening_optical'],
                         omega_opt_meV=gpu[uid]['omega_opt_meV'], raw_score=raw,
                         fast_score=weight*raw))
    rows.sort(key=lambda r: (-r['fast_score'], r['id']))
    for i, row in enumerate(rows, start=1):
        row['rank'] = i
    return rows


if __name__ == '__main__':
    data = json.loads(Path('manifest.json').read_text())
    gpu = {m['id']:json.loads((Path('gpu')/m['id']/'result.json').read_text()) for m in data['selected']}
    assert all(r['status'] in ('stable','unstable','unconverged') for r in gpu.values())
    result = rank(data, gpu)
    Path('ranking.json').write_text(json.dumps(result, indent=2)+'\n')
    print(' '.join(r['id'] for r in result[:12]))
