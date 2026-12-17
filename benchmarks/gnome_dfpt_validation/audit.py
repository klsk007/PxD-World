"""Assemble verified QE XML, DFPT outputs and archived comparison data. No physics from incomplete jobs."""
from pathlib import Path
from datetime import datetime, timezone
import re,json,hashlib,sys
import xml.etree.ElementTree as ET
import numpy as np
from ase import Atoms
from scipy.constants import physical_constants
from generate import describe,digest,CASES,ROOT
from epc import RY_EV,fit_file,plot_curve
from phonons import modes,read_structure,analyze
from collect import REMOTE
HA=2*RY_EV
BOHR=physical_constants['Bohr radius'][0]*1.e10
KBAR=physical_constants['Hartree energy'][0]/(BOHR*1.e-10)**3/1e8
FIELDS=('N_EF_both_eV','lambda_epc','omega_log_K','omega_2_K','tc_allen_dynes_K')
def load(path):
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else None
def save(p,v):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1)+'\n',encoding='utf8',newline='\n')
    tmp.replace(p)
def text(p):
    return p.read_text(errors='replace') if p.is_file() else ''
def percent(x,y):
    return 100*(x/y-1) if x is not None and y else None
def event_data(d):
    logs=[d/'events',d/'controls/events']
    jobs={}
    times={}
    for path in [d,d/'submitted',d/'controls',d/'dense',*sorted(d.glob('restart*'))]:
        for job in re.findall(r'Job <(\d+)>',text(path/'receipt')):
            jobs[job]={'submitted_utc':text(path/'date').strip(),'receipt':str((path/'receipt').relative_to(ROOT).as_posix())}
    for p in logs:
        job=None
        for line in text(p).splitlines():
            parts=line.split()
            t,op=parts[:2]
            if op=='host':
                job=parts[3]
                jobs.setdefault(job,{}).update(host=parts[2],started_utc=t)
            if op=='begin':
                times[parts[2]]=dict(started_utc=t,job=job,exe=parts[3]+'.x',np=int(parts[4]),pools=int(parts[5]))
            if op=='end': times[parts[2]]['ended_utc']=t
            if op=='exit':
                # The Mg dense control shared this log for seven seconds with the first control.
                jid='329342' if job=='329346' and t=='2026-12-17T15:19:27Z' else job
                jobs[jid].update(ended_utc=t,exit_code=int(parts[2]))
    for jid,j in jobs.items():
        slog=text(d/(jid+'.log')) or text(d.parent/(jid+'.log'))
        for key,pat in [('cpu_seconds',r'CPU time:\s+([\d.]+) sec'),('max_memory_GB',r'Max Memory:\s+([\d.]+) GB')]:
            match=re.search(pat,slog)
            if match: j[key]=float(match[1])
        if jid=='329342': j['note']='Control wrapper exited 1 after all six verified PW results. Exits and .done hashes are recorded separately.'
        if jid=='329339': j['note']='Planned handoff after BFGS to avoid unusually slow node19. No relaxation interrupted.'
        if jid in ('329354','329355'): j['note']='Extra Gamma test handed off to a different node via QE EXIT after a converged SCF. The transfer job uses a copy of the original save.'
    for j in [*jobs.values(),*times.values()]:
        for start,end,key in [('started_utc','ended_utc','wall_s'),('submitted_utc','started_utc','queue_s')]:
            if j.get(end) and j.get(start):
                j[key]=(datetime.fromisoformat(j[end])-datetime.fromisoformat(j[start])).total_seconds()
    return jobs,times
def vector(s):
    return np.fromstring(s,sep=' ')
def pw_result(d,name,log):
    tmp='out' if name=='scf' else 'out_'+name
    xml=d/tmp/'audit.save/data-file-schema.xml'
    if not xml.exists() or name=='fit': raise ValueError(name)
    root=ET.parse(xml)
    assert root.find('general_info/creator').get('VERSION')=='7.6'
    out=root.find('output')
    def val(p,default=None):
        v=out.findtext(p)
        return float(v) if v is not None else default
    cell=np.array([vector(x.text) for x in out.find('atomic_structure/cell')])*BOHR
    atom=out.find('atomic_structure/atomic_positions')
    a=Atoms([x.get('name') for x in atom],positions=np.array([vector(x.text) for x in atom])*BOHR,cell=cell,pbc=True)
    fm=name.startswith('fm')
    forces=vector(out.findtext('forces')).reshape(9,3)*2
    stress=vector(out.findtext('stress')).reshape(3,3)*KBAR
    rec=dict(xml=xml.relative_to(ROOT).as_posix(),xml_sha256=digest(xml),energy_Ha=val('total_energy/etot'),
        smearing_energy_Ha=val('total_energy/demet'),mag_total_muB=val('magnetization/total') if fm else 0.,
        mag_abs_muB=val('magnetization/absolute') if fm else 0.,fermi_eV=HA*val('band_structure/fermi_energy'),
        n_k=int(val('band_structure/nks')),symmetry_ops=int(val('symmetries/nsym',1)),pressure_kbar=np.trace(stress)/3,
        stress_kbar=stress.tolist(),max_force_Ry_Bohr=np.linalg.norm(forces,axis=1).max(),forces_Ry_Bohr=forces.tolist(),
        scf_error_Ha=val('convergence_info/scf_conv/scf_error'),scf_converged=out.findtext('convergence_info/scf_conv/convergence_achieved')=='true')
    rec['site_spin_muB']=[dict(symbol=x.get('species'),index=int(x.get('atom')),value=float(x.text))
                           for x in out.findall('magnetization/Scalar_Site_Magnetic_Moments/SiteMagnetization')]
    assert rec['scf_converged'] and abs(float(re.findall(r'!\s+total energy\s+=\s*(\S+)',log)[-1])-2*rec['energy_Ha']) < 1.e-7
    if name in ('raw','relax','release'):
        rec['geometry']=describe(a)
        rec['bfgs_converged']='bfgs converged' in log
        rec['passed_final_thresholds']=bool(rec['bfgs_converged'] and abs(rec['pressure_kbar'])<=.2 and rec['max_force_Ry_Bohr']<=1.e-4)
    return rec

def compare(ref,qe):
    out={}
    for sigma in ('15','20','25'):
        row=ref['results'][sigma]
        q=qe['results'][sigma] if qe else {}
        data={k:{'PxD':row[k],'QE':q.get(k),'error_percent':percent(row[k],q.get(k))} for k in FIELDS}
        data['lambda_by_band']={'PxD':row['lambda_by_band'],'QE':q.get('lambda_by_band')}
        if q:
            a=np.array(plot_curve(np.array(ref['frequencies_meV']),np.array(row['alpha2F_weights_meV']))[0])
            b=np.array(q['plot_alpha2F'])
            data['display_spectra_cosine']=float(a@b/np.linalg.norm(a)/np.linalg.norm(b)) if np.linalg.norm(b)>0 else None
        out[sigma]=data
    return out
def material(formula,ref):
    d=ROOT/'runs'/formula
    jobs,times=event_data(d)
    initial=load(d/'initial.json')
    assert initial['sha256']==ref['source_files_sha256'][initial['source']]
    for name in [f.stem for f in d.glob('*.in')]:
        item=times.setdefault(name,{})
        log=text(d/(name+'.out'))
        done=(d/(name+'.done')).is_file()
        if done:
            for line in text(d/(name+'.done')).splitlines():
                h,p=line.split()
                assert digest(d/p)==h
            assert 'JOB DONE' in log
        item.update(done=done,qe_input=text(d/(name+'.in')),input_sha256=digest(d/(name+'.in')))
        if log:
            out=d/(name+'.out')
            item.update(output=out.relative_to(ROOT).as_posix(),output_bytes=out.stat().st_size,
                output_sha256=digest(out),version=(re.findall(r'Program\s+\S+\s+v\.([\d.]+)',log) or [None])[0],
                wall_report=(re.findall(r'^\s*(?:PWSCF|PHONON|Q2R|MATDYN)\s*:.*WALL.*$',log,re.M|re.I) or [''])[-1].strip())
        if done and item['exe']=='pw.x' and name!='fit': item.update(pw_result(d,name,log))
        if done and name=='ph':
            blocks=log.split('Calculation of q =')[1:]
            metrics=[]
            for b in blocks:
                counts=[int(v) for v in re.findall(r'iter #\s*(\d+) total cpu time',b)]
                conv=b.count('Convergence has been achieved')
                reps=b.count('Representation #')
                if conv!=reps or not counts: raise ValueError('Incomplete DFPT response')
                metrics.append(dict(q_2pi_alat=vector(b.splitlines()[0]).tolist(),representations=reps,
                    converged=conv,iterations=len(counts),max_iterations=max(counts),
                    last_cumulative_ph_time_s=float(re.findall(r'total cpu time :\s*([.\d]+) secs',b)[-1])))
            assert len(metrics)==8 and sum(x['converged'] for x in metrics)==173
            item.update(response=metrics,underflow_notices=log.count('IEEE_UNDERFLOW_FLAG'),
                        denormal_notices=log.count('IEEE_DENORMAL'))
        if done and name=='fit':
            item['energy_Ha']=float(re.findall(r'!\s+total energy\s+=\s*(\S+)',log)[-1])/2
            item['n_k']=int(re.search(r'number of k points=\s*(\d+)',log)[1])
            item['pressure_kbar']=float(re.findall(r'\bP=\s*([-\d.]+)',log)[-1])
    def ok(tag): return times.get(tag,{}).get('done',False)
    structure=load(d/'relaxed.json')
    if structure:
        assert ok('relax')
        for k in ('a_A','ru_h_A'): assert abs(structure[k]-times['relax']['geometry'][k])<2e-6
        structure.update(delta_volume_percent=percent(structure['volume_A3'],ref['volume_A3']),
            delta_a_percent=percent(structure['a_A'],ref['a_A']),delta_ru_h_percent=percent(structure['ru_h_A'],ref['ru_h_A']))
        if ok('raw'):
            g=times['raw']['geometry']
            structure['unconstrained_minus_cubic']=dict(delta_volume_percent=percent(g['volume_A3'],structure['volume_A3']),
                delta_a_A=g['a_A']-structure['a_A'],delta_ru_h_A=g['ru_h_A']-structure['ru_h_A'],
                delta_free_energy_meV=(times['raw']['energy_Ha']-times['relax']['energy_Ha'])*HA*1000)
    spin={}
    for key,suffix in [('15','15'),('20',''),('25','25')]+[(f'k{k}s{s}',f'_k{k}s{s}') for k in (16,24) for s in (10,15,20)]:
        if ok('fm'+suffix) and ok('nm'+suffix):
            fm,nm=times['fm'+suffix],times['nm'+suffix]
            spin[key]=dict(total_muB=fm['mag_total_muB'],absolute_muB=fm['mag_abs_muB'],
                delta_E_meV=(fm['energy_Ha']-nm['energy_Ha'])*HA*1000,nm_pressure_kbar=nm['pressure_kbar'],
                nm_max_force_Ry_Bohr=nm['max_force_Ry_Bohr'])
            if ok('fm0'+suffix):
                z=times['fm0'+suffix]
                spin[key].update(delta_E_vs_zero_seed_lsda_meV=(fm['energy_Ha']-z['energy_Ha'])*HA*1000,
                    zero_seed_absolute_muB=z['mag_abs_muB'])
    epc=load(d/'epc.json')
    stability=load(d/'stability.json')
    completed=[]
    if ok('scf'):
        at,symbols,mass=read_structure(d/'scf.in')
        for i in range(1,9):
            logfile=d/'elph_dir'/f'elph.inp_lambda.{i}'
            if text(logfile).count('lambda(')!=270: continue
            q,freq,vec=modes(d/f'dyn{i}',1,at)
            q=np.round(q*4)/4
            data=dict(index=i,q_frac=q[0].tolist(),cm1=freq[0].tolist())
            if i==1:
                temp=analyze(q,freq,vec,symbols,mass,direct=True)
                data['translations']=temp['translations']
                data['diagnosis']=temp
                data['gamma_optical_min_meV']=temp['minimum']['meV']
                data['N_EF_both_eV']={str(j*5):2*float(text(d/'elph_dir'/f'a2Fq2r.{50+j}.1').splitlines()[0].split()[2])/RY_EV for j in range(1,11)}
            completed.append(data)
    checks_extra={}
    for p in [d/'gamma12',d/'gamma16',d/'soft',d/'released',d/'gamma12/transfer',d/'gamma16/transfer',d/'narrow',d/'fine']:
        if not (p/'receipt').exists(): continue
        otherjobs,steps=event_data(p)
        jobs.update(otherjobs)
        checks_extra[p.relative_to(d).as_posix()]=dict(stages=steps)
        for tag,item in steps.items():
            item.update(qe_input=text(p/(tag+'.in')),done=(p/(tag+'.done')).exists())
            if (p/(tag+'.out')).exists():
                item.update(input_sha256=digest(p/(tag+'.in')),output=(p/(tag+'.out')).relative_to(ROOT).as_posix(),
                            output_sha256=digest(p/(tag+'.out')))
            if item['done']:
                assert 'JOB DONE' in text(p/(tag+'.out'))
            if p.name.startswith('gamma') and tag=='scf' and item['done']:
                item.update(pw_result(p,tag,text(p/(tag+'.out'))))
        if (p.name.startswith('gamma') or p.name=='transfer') and (p/'ph.done').is_file() and 'freq (' in text(p/'dyn1'):
            gamma=p.parent if p.name=='transfer' else p
            at,symbols,mass=read_structure(gamma/'scf.in')
            q,ff,u=modes(p/'dyn1',1,at)
            checks_extra[gamma.name]['diagnosis']=analyze(q,ff,u,symbols,mass,direct=True)
            checks_extra[gamma.name]['matrix']=(p/'dyn1').relative_to(ROOT).as_posix()
        if p.name=='soft': checks_extra[p.name]['analysis']=load(p/'soft.json')
        if p.name in ('narrow','fine'):
            for tag,item in steps.items():
                if item['done']: item.update(pw_result(p,tag,text(p/(tag+'.out'))))
            for mesh in (16,24,32):
                key=f'k{mesh}s5'
                fm,nm=(steps.get(seed+'_'+key,{}) for seed in ('fm','nm'))
                if fm.get('done') and nm.get('done'):
                    spin[key]=dict(total_muB=fm['mag_total_muB'],absolute_muB=fm['mag_abs_muB'],
                        delta_E_meV=(fm['energy_Ha']-nm['energy_Ha'])*HA*1000,nm_pressure_kbar=nm['pressure_kbar'],
                        nm_max_force_Ry_Bohr=nm['max_force_Ry_Bohr'])
                    if steps.get('fm0_'+key,{}).get('done'):
                        zero=steps['fm0_'+key]
                        spin[key].update(delta_E_vs_zero_seed_lsda_meV=(fm['energy_Ha']-zero['energy_Ha'])*HA*1000,
                            zero_seed_absolute_muB=zero['mag_abs_muB'])
        if p.name=='released' and (p/'release.done').exists():
            rec=pw_result(p,'release',text(p/'release.out'))
            rec['energy_below_cubic_meV']=(times['relax']['energy_Ha']-rec['energy_Ha'])*HA*1000
            checks_extra[p.name]['analysis']=rec
    verdict='Pending'
    if completed and completed[0]['diagnosis']['n_imaginary']: verdict='Fail'
    if stability and not stability['stable_on_sampled_points']: verdict='Fail'
    elif epc and spin.get('20'):
        # Diagnostic criteria for this comparison, not a claim of experimental viability.
        x=epc['results']['20']
        if spin['20']['delta_E_meV']<-.1 and spin['20']['absolute_muB']>.05: verdict='Fail'
        elif any(s['absolute_muB']>.05 for s in spin.values()): verdict='Caveat'
        elif not x['tc_allen_dynes_K'] or not times['relax']['passed_final_thresholds']: verdict='Caveat'
        else:
            tc=x['tc_allen_dynes_K']
            checks=[abs(percent(ref['results']['20']['tc_allen_dynes_K'],tc))<20,
                abs(percent(ref['results']['20']['lambda_epc'],x['lambda_epc']))<20,
                all(abs(percent(epc['results'][s]['tc_allen_dynes_K'] or 0,tc))<15 for s in ('15','25')),
                abs(x['negative_lambda'])<.01*x['lambda_epc'],abs(percent(x['direct_4']['lambda_epc'],x['lambda_epc']))<20,
                abs(spin['20']['absolute_muB'])<.01]
            verdict='Pass' if all(checks) else 'Caveat'
    comparison=compare(ref,epc)
    if completed and not epc:
        for k,z in comparison.items():
            dos=z['N_EF_both_eV']
            dos['QE']=completed[0]['N_EF_both_eV'][k]
            dos['error_percent']=percent(dos['PxD'],dos['QE'])
    return dict(verdict=verdict,jobs=jobs,stages=times,initial=initial,relaxed=structure,spin=spin,completed_q=completed,
        interpretation={'physical_harmonic_spectrum_on_sampled_points':stability and stability['stable_on_sampled_points'],
            'epc_scope':'Nonmagnetic harmonic estimate at 20 mRy SCF smearing' if stability and stability['stable_on_sampled_points'] else 'No validated stable branch. Any EPC moments are positive-frequency diagnostics only.',
            'magnetic_warning':any(s['absolute_muB']>.05 for s in spin.values()),
            'low_smearing_control':spin.get('k32s5')},
        stability=stability,epc=epc,extra_checks=checks_extra,comparison=comparison,reference={k:ref[k] for k in
        ('source_id','a_A','ru_h_A','volume_A3','min_12_meV','upf_sha256','source_files_sha256','old_qe_pressure_GPa')})

def main():
    ref=load(ROOT/'reference.json')
    materials={f:material(f,ref['materials'][f]) for f in CASES}
    extra=materials['MgZrH6Ru']['extra_checks']
    complete=(all(m['epc'] and len(m['spin'])==12 and m['stages']['raw']['done'] and m['stages']['fm0']['done'] for m in materials.values())
              and all('diagnosis' in extra.get('gamma'+n,{}) for n in ('12','16'))
              and all(extra.get(x,{}).get('analysis') for x in ('soft','released')))
    for f,m in materials.items():
        print(f,m['verdict'],len(m['completed_q']),'q',m['spin'].get('20'),m['relaxed'] and m['relaxed'].get('unconstrained_minus_cubic'))
    data=dict(complete=complete,assembled_utc=datetime.now(timezone.utc).isoformat(),remote=REMOTE,cluster='hpclogin.sdiat.cn',
      pseudo=load(ROOT/'pseudo.json'),binaries=text(ROOT/'binaries.sha256').splitlines(),reference_sha256=digest(ROOT/'reference.json'),
      protocol={'QE':'7.6 PBE SR, Gaussian, 96/384 Ry','pressure_target_GPa':0,'mu_star':.10,
        'volume':'one formula unit per primitive cell, a=(4V)^(1/3)','spin':'same-cell FM-seeded minus NM smeared total energy in meV/f.u.',
        'errors':'100*(PxD/QE-1). Null for unavailable or invalid denominators. Mg moments compare positive-frequency diagnostics only.',
        'spin_keys':'Plain numbers are SCF mRy at 12^3, kNsW means N^3 and W mRy. Energies are per formula unit.',
        'reference':'reference.json includes raw stick areas and source hashes. PxD k,q 6³. OMat24 IFCs recomputed on 12³.',
        'lambda_by_band_meV':['[0,30)','[30,100)','[100,infinity)'],'N_EF_both_eV':'states/eV/f.u., both spins',
        'stage_status':'Only .done and verified outputs are complete. XML in Hartree atomic units. No imposed wall time.',
        'format_probe':dict(job=329344,host='node05',started_utc='2026-12-17T15:16:23Z',ended_utc='2026-12-17T15:26:52Z',
           cpu_s=613.29,wall_s=629,note='Only the first Li q point was used to check QE file formats. Excluded from all physical results.')},
        materials=materials)
    save(ROOT/'summary.json',data)
    return data,ref
if __name__=='__main__': main()
