"""Local: prepare starting cells. On a compute node: read converged final block, prepare fixed-cell jobs."""
from pathlib import Path
import json, sys, hashlib, re
import numpy as np
from ase.io import read
from ase import Atoms
import spglib

ROOT = Path(__file__).resolve().parent
PSEUDO = '/public/home/xin.chen/running/PxD_EPC/gnome_supercond_screen/pseudo'
CASES = ['LiZrH6Ru','NaZrH6Ru','MgZrH6Ru']
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def describe(a):
    cell = (a.cell.array,a.get_scaled_positions(),a.numbers)
    bonds = a.get_distances(8,range(2,8),mic=True)
    return dict(volume_A3=a.get_volume(),a_A=(4*a.get_volume())**(1/3),ru_h_A=bonds.mean(),
                ru_h_all_A=bonds.tolist(),cell_A=a.cell.array.tolist(),fractional=cell[1].tolist(),
                symbols=a.get_chemical_symbols(),spacegroup=spglib.get_spacegroup(cell,symprec=1.e-5),
                spacegroup_at_0p002A=spglib.get_spacegroup(cell,symprec=.002))

def put(f,data):
    if f.exists() and f.read_bytes()!=data.encode(): raise FileExistsError(f)
    f.write_bytes(data.encode())

def pw(a,tag,k,sigma=.02):
    relax=tag=='relax'
    tmp='out' if tag in ('fit','scf') else 'out_'+tag
    spin=tag.startswith('fm')
    extra=" starting_magnetization(2)=0.15, starting_magnetization(4)=0.15,\n" if spin else ""
    if tag=='fit': extra+=" la2F=.true.,\n"
    eps='1.0d-10' if relax else '1.0d-12'
    symbols=a.get_chemical_symbols()
    ne=sum(json.loads((ROOT/'pseudo.json').read_text())[s]['z_valence'] for s in symbols)
    nbnd=int(np.ceil(ne/2))+12
    s=f"""&CONTROL
 calculation='{'vc-relax' if relax else 'scf'}', prefix='audit', outdir='./{tmp}',
 pseudo_dir='{PSEUDO}',
 tprnfor=.true., tstress=.true., disk_io='low',
"""
    if relax: s+=' forc_conv_thr=1.0d-4, etot_conv_thr=1.0d-6, nstep=100,\n'
    s+=f"""/
&SYSTEM
 ibrav=0, nat=9, ntyp=4, nbnd={nbnd},
 ecutwfc=96.0, ecutrho=384.0,
 occupations='smearing', smearing='gauss', degauss={sigma:.5f}, nspin={2 if spin else 1},
{extra}/
&ELECTRONS
 conv_thr={eps}, electron_maxstep=200, mixing_beta=0.40,
/
"""
    if relax: s+="""&IONS
 ion_dynamics='bfgs',
/
&CELL
 cell_dynamics='bfgs', press=0.0, press_conv_thr=0.2, cell_dofree='all',
/
"""
    s+='ATOMIC_SPECIES\n'
    for i in [0,1,2,8]:
        s+=f'{symbols[i]} {a.get_masses()[i]:.8f} {symbols[i]}.upf\n'
    s+='CELL_PARAMETERS angstrom\n'
    def row(x): return ' '.join('%.14f'%v for v in x)+'\n'
    for x in a.cell.array: s+=row(x)
    s+='ATOMIC_POSITIONS crystal\n'
    for name,x in zip(symbols,a.get_scaled_positions()): s+=name+' '+row(x)
    return s+f'K_POINTS automatic\n{k} {k} {k} 0 0 0\n'

def prepare():
    screen=ROOT.parent/'gnome_supercond_screen'
    lib=json.loads((screen/'pseudo.json').read_text())
    small={s:lib[s] for s in ('Li','Na','Mg','Zr','H','Ru')}
    for s,m in small.items():
        assert digest(screen/'pseudo'/(s+'.upf'))==m['sha256']
    put(ROOT/'pseudo.json',json.dumps(small,indent=2)+'\n')
    put(ROOT/'pseudo.sha256',''.join(m['sha256']+'  '+PSEUDO+'/'+s+'.upf\n' for s,m in small.items()))
    for tag in CASES:
        folder=screen/'top_cifs' if tag!=CASES[2] else ROOT.parent/'gnome_vhs_doping'/'doped_cifs'
        f,=folder.glob(tag+'*.cif')
        raw=read(f)
        p=raw.get_scaled_positions()
        assert describe(raw)['spacegroup_at_0p002A']=='F-43m (216)' and len(raw)==9
        # Average all 18 H fractional components over the Td orbit, preserving site order.
        x=np.minimum(p[2:8],1-p[2:8]).mean()
        sym=p.copy()
        sym[0],sym[1],sym[8]=.75,.25,0
        sym[2:8]=np.where(p[2:8]<.5,x,1-x)
        a=raw.copy()
        a.set_cell(describe(raw)['a_A']/2*(1-np.eye(3)))
        a.set_scaled_positions(sym)
        ds=((sym-p+.5)%1-.5)@a.cell.array
        assert describe(a)['spacegroup']=='F-43m (216)' and np.max(abs(ds))<.002
        path=ROOT/'runs'/tag
        path.mkdir(exist_ok=True,parents=True)
        put(path/'initial.json',json.dumps(dict(source=f.relative_to(ROOT.parent).as_posix(),
            sha256=digest(f),raw=describe(raw),sym=describe(a),
            max_internal_projection_A=np.linalg.norm(ds,axis=1).max()),indent=2)+'\n')
        put(path/'relax.in',pw(a,'relax',8))

def fixed():
    log=Path('relax.out').read_text()
    assert 'JOB DONE' in log and 'bfgs converged' in log.lower() and 'convergence NOT achieved' not in log
    block=log.rsplit('Begin final coordinates',1)[1].split('End final coordinates')[0]
    lines=block.splitlines()
    def card(name,n):
        idx=next(i for i,x in enumerate(lines) if x.strip().startswith(name))
        return lines[idx].lower(),[x.split() for x in lines[idx+1:idx+n+1]]
    uc,c=card('CELL_PARAMETERS',3)
    up,p=card('ATOMIC_POSITIONS',9)
    assert 'angstrom' in uc and 'crystal' in up, (uc,up)
    a=Atoms([r[0] for r in p],cell=np.array(c,float),scaled_positions=np.array([r[1:4] for r in p],float),pbc=True)
    desc=describe(a)
    assert desc['spacegroup']=='F-43m (216)',desc
    put(Path('relaxed.json'),json.dumps(desc,indent=2)+'\n')
    for tag,k,sig in [('nm',12,.02),('fm',12,.02),('fit',16,.02),('scf',8,.02),('nm15',12,.015),('nm25',12,.025)]:
        put(Path(tag+'.in'),pw(a,tag,k,sig))
    put(Path('ph.in'),"""0 GPa cubic hydride | interpolated electron phonon
&inputph
 prefix='audit', outdir='./out', fildyn='dyn', fildvscf='dvscf',
 tr2_ph=1.0d-14, ldisp=.true., trans=.true., nq1=4, nq2=4, nq3=4,
 electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10,
/
""")
    # Optional one-shot scheduler handoff at a completed step only.
    flag=Path('handoff_after_relax')
    if flag.exists():
        flag.rename('handoff_ready')
        print('Relaxation completed. Reallocate next step via run.sh run.',flush=True)
        sys.exit(75)

def controls():
    for formula in CASES:
        path=ROOT/'runs'/formula
        initial=json.loads((path/'initial.json').read_text())
        raw=read(ROOT.parent/initial['source'])
        put(path/'raw.in',pw(raw,'relax',8).replace('out_relax','out_raw').replace('ibrav=0,','ibrav=0, nosym=.true.,'))

def spincheck():
    rec=json.loads(Path('relaxed.json').read_text())
    a=Atoms(rec['symbols'],cell=rec['cell_A'],scaled_positions=rec['fractional'],pbc=True)
    for tag,s in [('fm15',.015),('fm25',.025),('fm0',.020)]:
        inp=pw(a,tag,12,s)
        if tag=='fm0': inp=inp.replace('=0.15,','=0.0,')
        put(Path(tag+'.in'),inp)

def dense():
    rec=json.loads(Path('relaxed.json').read_text())
    a=Atoms(rec['symbols'],cell=rec['cell_A'],scaled_positions=rec['fractional'],pbc=True)
    for n in (16,24):
        for s in (15,10,20):
            for seed in ('nm','fm','fm0') if s==15 else ('nm','fm'):
                tag=f'{seed}_k{n}s{s}'
                inp=pw(a,tag,n,s/1000.)
                if seed=='fm0': inp=inp.replace('=0.15,','=0.0,')
                put(Path(tag+'.in'),inp)

if __name__=='__main__':
    {'prepare':prepare,'fixed':fixed,'controls':controls,'spincheck':spincheck,'dense':dense}[sys.argv[1]]()
