#!/usr/bin/env python3
"""Independent composition audit. Run in bench_public_epw. No scoring or inference.

Input the five-field geometry export only. Compare material IDs and exact integer
stoichiometries with the training manifests specified by the two launch scripts.
Validation and test partitions are reported separately. The audit never selects,
filters or replaces any benchmark structures or changes any predictions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from ase.data import chemical_symbols
from ase.io.vasp import read_vasp_configuration
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher


def canonical(species):
    counts = Counter(species)
    divisor = math.gcd(*counts.values())
    return ''.join(sym + (str(n // divisor) if n != divisor else '')
                   for sym, n in sorted(counts.items()))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def xyz_species(path):
    # Keep file offsets to re-read coordinates only for overlapping formulas.
    frames = []
    with path.open('rb') as inp:
        while True:
            offset = inp.tell()
            line = inp.readline()
            if not line:
                break
            if not line.strip():
                continue
            n = int(line)
            header = inp.readline().decode()
            assert 'Properties=species:S:1' in header, path
            names = [inp.readline().split()[0].decode() for _ in range(n)]
            frames.append((canonical(names), offset, re.findall(r'agm\d+', header)))
    return frames


def outcar_species(path):
    syms = []
    with path.open() as inp:
        for line in inp:
            if 'VRHFIN' in line:
                syms.append(line.split('=')[1].split(':')[0].strip())
            if 'ions per type' in line:
                counts = [int(x) for x in line.split('=')[1].split()]
                assert len(syms) == len(counts) == len(set(syms)), path
                return canonical(dict(zip(syms, counts)))
    raise ValueError(path)


def poscar_atoms(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as inp:
        return read_vasp_configuration(inp)


def as_structure(path, offset=None):
    if path.suffix == '.extxyz':
        with path.open('rb') as inp:
            inp.seek(offset)
            n = int(inp.readline())
            header = inp.readline().decode()
            assert 'Properties=species:S:1:pos:R:3' in header
            cell = np.fromstring(re.search(r'Lattice="([^"]+)"', header)[1],
                                 sep=' ').reshape(3, 3)
            sites = [inp.readline().decode().split()[:4] for _ in range(n)]
        return Structure(cell, [s[0] for s in sites],
                         np.array([s[1:] for s in sites], float), coords_are_cartesian=True)
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as src:
            cart = 'positions' in src
            key = 'positions' if cart else 'scaled_positions'
            return Structure(src['cell'], src['numbers'], src[key], coords_are_cartesian=cart)
    if path.name == 'OUTCAR':
        path = path.with_name('POSCAR')
    a = poscar_atoms(path)
    return Structure(a.cell.array, a.get_chemical_symbols(), a.positions,
                     coords_are_cartesian=True)


def audit(root, geometry_file):
    data = json.loads(geometry_file.read_bytes())
    assert len(data) == len({r['mat_id'] for r in data}) == 240
    assert all(set(r) == {'mat_id', 'dim', 'symbols', 'positions', 'cell'} for r in data)
    by_formula = defaultdict(list)
    for r in data:
        by_formula[canonical(r['symbols'])].append(r['mat_id'])
    by_id = {r['mat_id']: r for r in data}
    db = root / 'multisc_04c7ecc/public_epc_databases'
    stage1 = db / 'manifests/pxd_epc_hpc_full_manifest.json'
    hr = db / '06_hpc_wannier_export_bundle/exported_wannier_hr/manifest_wannier_hr.json'
    bands = db / '05_wannier_band_spectra/manifest_wannier_bands.json'
    hyd = sorted((root / 'hydride_wannier_v1/groups').glob('*/group_validation.json'))
    assert len(hyd) == 9
    manifests = [stage1, hr, bands, *hyd]
    summary = {
        'geometry_file_sha256': digest(geometry_file),
        'manifest_sha256': {str(p.relative_to(root)): digest(p) for p in manifests},
        'method': ('Exact agm identifiers in sample names and packed frame headers. '
                   'Alphabetical element counts divided by their integer GCD, computed from '
                   'geometry species regardless of dimensionality or cell size. '
                   'Reported counts refer to manifest records, not batches. '
                   'The stage 2 manifest sizes match the trainer log after deduplication. '
                   'This does not audit any pretraining corpus.'),
        'near_match_method': ('For train composition hits only, pymatgen StructureMatcher '
                              'with primitive_cell=True, scale=False, ltol=0.10, stol=0.20, '
                              'angle_tol=3 degrees, attempt_supercell=False. Three-dimensional '
                              'periodicity includes vacuum. Diagnostic only. Neither a hit nor '
                              'a miss establishes structural identity.'),
        'benchmark_size': len(data),
        'unique_benchmark_compositions': len(by_formula),
        'repeated_benchmark_compositions': {k: v for k, v in by_formula.items() if len(v) > 1},
        'partitions': {},
    }
    components = defaultdict(lambda: defaultdict(Counter))
    agms = defaultdict(set)
    hit_ids = defaultdict(list)
    hits = defaultdict(list)
    xyz_cache = {}
    matcher = StructureMatcher(primitive_cell=True, scale=False, ltol=0.10,
                               stol=0.20, angle_tol=3, attempt_supercell=False)

    def record(row, source, formula, path, offset=None, frame_ids=()):
        split, sid = row['split'], row['id']
        components[split][source][formula] += 1
        ids = set(re.findall(r'agm\d+', sid)).union(frame_ids)
        agms[split].update(ids)
        for mid in sorted(ids.intersection(by_id)):
            hit_ids[split].append({'mat_id': mid, 'source': source, 'sample_id': sid})
        for mid in by_formula.get(formula, ()):
            a = by_id[mid]
            pair = {'mat_id': mid, 'dim': a['dim'], 'canonical_formula': formula,
                    'source': source, 'sample_id': sid, 'path': str(path.relative_to(root))}
            if 'frame' in row:
                pair['frame'] = int(row['frame'])
            if split == 'train':
                s1 = Structure(a['cell'], a['symbols'], a['positions'], coords_are_cartesian=True)
                if path.name == 'OUTCAR' and not path.with_name('POSCAR').is_file():
                    pair['near_match'] = None
                else:
                    s2 = as_structure(path, offset)
                    pair['near_match'] = bool(matcher.fit(s1, s2))
                    pair['site_counts'] = [len(s1), len(s2)]
            hits[split].append(pair)

    for row in json.loads(stage1.read_bytes()):
        path = (stage1.parent / (row.get('outcar') or row.get('structure')
                                 or row['chgcar'])).resolve()
        offset, frame_ids = None, []
        if path.suffix == '.extxyz':
            if path not in xyz_cache:
                xyz_cache[path] = xyz_species(path)
            formula, offset, frame_ids = xyz_cache[path][int(row['frame'])]
            if row['domain'] == 'alexandria_lowdim_pbe':
                assert frame_ids == re.findall(r'agm\d+', row['id']), row['id']
        elif path.name == 'OUTCAR':
            formula = outcar_species(path)
        else:
            formula = canonical(poscar_atoms(path).get_chemical_symbols())
        record(row, 'stage1', formula, path, offset, frame_ids)
    for manifest in [hr, bands, *hyd]:
        rows = json.loads(manifest.read_bytes())
        if manifest in hyd:
            rows = rows['records']
        for row in rows:
            if manifest == bands:
                path = manifest.parent / row['band_npz']
                with np.load(path, allow_pickle=False) as src:
                    formula = canonical([chemical_symbols[z] for z in src['numbers']])
                source = 'stage2_bands'
            else:
                path = manifest.parent / row['poscar']
                formula = canonical(poscar_atoms(path).get_chemical_symbols())
                source = 'stage2_hr' if manifest == hr else 'stage2_hydrides'
            record(row, source, formula, path)
    assert set(components) == {'train', 'val', 'test'}
    for split in ['train', 'val', 'test']:
        sources = components[split]
        common = {r['mat_id'] for r in hits[split]}
        summary['partitions'][split] = {
            'rows': {s: sum(c.values()) for s, c in sources.items()},
            'unique_compositions': len(set().union(*(set(c) for c in sources.values()))),
            'unique_agm_ids': len(agms[split]),
            'benchmark_id_hits': len({x['mat_id'] for x in hit_ids[split]}),
            'id_matches': hit_ids[split],
            'benchmark_composition_hits': len(common),
            'unique_composition_hits': len({x['canonical_formula'] for x in hits[split]}),
            'benchmark_hits_by_dim': dict(Counter(by_id[mid]['dim'] for mid in sorted(common))),
            'benchmark_hits_by_source': {s: len({r['mat_id'] for r in hits[split]
                                                if r['source'] == s}) for s in sources},
            'composition_matches': hits[split],
        }
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path,
                        default=Path('/path/to/hpc_home/running/PxD_EPC'))
    parser.add_argument('--geometries', type=Path, default=Path('blind240_geometries.json'))
    parser.add_argument('--out', type=Path, default=Path('training_split_audit.json'))
    opts = parser.parse_args()
    result = audit(opts.project.resolve(), opts.geometries)
    opts.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for split, part in result['partitions'].items():
        print(split, {k: v for k, v in part.items() if not k.endswith('matches')})
