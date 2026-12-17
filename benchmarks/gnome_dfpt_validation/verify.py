"""Independent consistency and completeness checks. Pass --remote for direct end-to-end SHA-256 verification."""
from pathlib import Path
import sys,subprocess,math,hashlib,csv
import numpy as np
from scipy.constants import electron_volt, Boltzmann
from generate import ROOT,CASES,digest
from audit import load
from collect import SSH,REMOTE
from report import manifest
def validate():
    doc=load(ROOT/'summary.json')
    assert doc['complete']
    files=0
    for f in CASES:
        m=doc['materials'][f]
        d=ROOT/'runs'/f
        assert m['relaxed']['spacegroup']=='F-43m (216)'
        assert len(m['spin'])==12 and len(m['completed_q'])==8
        for key,orig in m['reference']['source_files_sha256'].items():
            assert digest(ROOT.parent/key)==orig
        t=m['stages']
        assert t['relax']['passed_final_thresholds'] and t['raw']['passed_final_thresholds']
        assert t['fit']['n_k']==145 and t['scf']['n_k']==29 and t['nm']['n_k']==72
        assert all(x['done'] and x['version']=='7.6' for x in t.values())
        for marker in d.rglob('*.done'):
            for record in marker.read_text().splitlines():
                h,p=record.split()
                assert digest(marker.parent/p)==h
                files+=1
        for jid,job in m['jobs'].items():
            assert job['wall_s'] and job['queue_s']>=0
            assert job['exit_code']=={'329339':75,'329342':1,'329354':1,'329355':1}.get(jid,0)
        s=m['stability']
        assert s['grid']['n_modes_checked']==46653 and s['path']['n_q']==422 and s['direct']['n_q']==8
        assert s['dos']['normalized_to_27_within_1pct'] and not s['dos']['n_nonfinite']
        assert s['stable_on_sampled_points']==(f!='MgZrH6Ru')
        z=m['epc']
        assert z['stable_on_sampled_points']==s['stable_on_sampled_points']
        assert sum(z['stars']['multiplicities'])==64 and len(z['results'])==10
        with np.load(d/'epc.npz') as raw:
            en=raw['frequencies_meV']
            assert en.shape==(1728,27) and np.isfinite(en).all()
            for j,sigma in enumerate(raw['sigma_mRy']):
                entry=z['results'][str(sigma)]
                areas=raw['alpha2F_weights_meV'][j]
                assert np.isfinite(areas).all() and not areas[en<=0].any()
                mask=areas!=0
                w=en[mask]*electron_volt/(1000*Boltzmann)
                wt=2*areas[mask]/en[mask]
                lam=math.fsum(wt)
                wl=np.exp(np.average(np.log(w),weights=wt))
                rms=np.sqrt(np.average(w*w,weights=wt))
                np.testing.assert_allclose([lam,wl,rms],[entry[k] for k in ('lambda_epc','omega_log_K','omega_2_K')],rtol=1.e-9)
                if s['stable_on_sampled_points']:
                    ratio=rms/wl
                    f1=(1+(lam/(2.46*1.38))**1.5)**(1/3)
                    f2=1+(ratio-1)/(1+(1.82*1.63*ratio/lam)**2)
                    tc=f1*f2*wl*math.exp(-1.04*(1+lam)/(.938*lam-.10))/1.2
                    np.testing.assert_allclose(tc,entry['tc_allen_dynes_K'],rtol=1.e-9)
                    assert abs(entry['matdyn_sum']['replay_minus_lambda_epc'])<.001
                else:
                    assert entry['tc_allen_dynes_K'] is None
        print(f,m['verdict'],'| 12 spin pairs, 173 response groups, 10 broadenings | DOS integral',s['dos']['integral'])
    assert sum(1 for x in csv.DictReader((ROOT/'imaginary_modes.csv').open()))==sum(r['stability'][k]['n_imaginary'] for r in doc['materials'].values() for k in ('direct','grid','path'))
    print('Verified',files,'QE input/output hashes against completion records')
    manifest(True)
def remote():
    records=[]
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        name=line.split('  ',1)[1]
        if name.startswith('runs/') and name.endswith('/soft/soft.json'): continue
        if name.startswith('runs/') or name in ('binaries.sha256','pseudo.sha256','pseudo.json','generate.py','run.sh','controls.sh','epc.py','verify.sh','post.sh','phonons.py','handoff.sh','gamma_resume.sh'):
            records.append(line)
    cmd='cd '+REMOTE+' && sha256sum -c pseudo.sha256 && sha256sum -c binaries.sha256 && sha256sum -c --quiet -'
    subprocess.run([*SSH,cmd],input=('\n'.join(records)+'\n').encode(),check=True)
    print('All',len(records),'remote artifacts match local copies')
if __name__=='__main__':
    validate()
    if '--remote' in sys.argv: remote()
