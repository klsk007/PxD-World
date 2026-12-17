"""Check the narrowest electronic width on two dense meshes."""
import json
from ase import Atoms
from generate import pw,ROOT,CASES,put
for f in CASES:
    d=ROOT/'runs'/f
    rec=json.loads((d/'relaxed.json').read_text())
    a=Atoms(rec['symbols'],cell=rec['cell_A'],scaled_positions=rec['fractional'],pbc=True)
    cold=d/'narrow'
    cold.mkdir(exist_ok=True)
    for k in (16,24):
        for seed in ('nm','fm'):
            tag=f'{seed}_k{k}s5'
            put(cold/(tag+'.in'),pw(a,tag,k,.005))
    fine=d/'fine'
    fine.mkdir(exist_ok=True)
    for seed in ('nm','fm','fm0'):
        tag=seed+'_k32s5'
        inp=pw(a,tag,32,.005)
        if seed=='fm0': inp=inp.replace('=0.15,','=0.0,')
        put(fine/(tag+'.in'),inp)
