"""Regenerate the README, publication plot and integrity manifest from verified local results."""
import json,sys
from pathlib import Path
import numpy as np
import audit
from generate import ROOT,CASES,digest
from figure import figure,fmt
import diagnostics

def cell(x,y,n=3):
    return fmt(x,n)+' / '+fmt(y,n)
def match(z,key,n):
    v=z[key]
    e=v['error_percent']
    return cell(v['PxD'],v['QE'],n)+(f' ({e:+.1f}%)' if e is not None else '')
def line(a):
    return '| '+' | '.join(map(str,a))+' |'
def bands(xs):
    return ' / '.join(fmt(x,3) for x in xs) if xs is not None else '—'
def readme(data,ref):
    m=data['materials']
    lines=['# Ambient-pressure audit of cubic AZrH₆Ru','',
        ('Complete' if data['complete'] else '**In progress.** Only verified stages are included.')+'  ·  '+data['assembled_utc'][:16].replace('T',' ')+' UTC  ·  [Data](summary.json)  ·  [Files](SHA256SUMS)','']
    add=lines.append
    def table(head,body):
        add('');add(line(head));add(line(['---']+['---:']*(len(head)-1)))
        for arr in body:
            assert len(arr)==len(head)
            add(line(arr))
        add('')
    for f,r in m.items():
        q=r['epc'];s=r['stability'];sp=r['spin'].get('20')
        msg=f"**{f} · {r['verdict']}.** "
        if s:
            msg+=f"Lowest non-translational energies are {s['min_12_meV']:.4f} meV on 12³ and {s['min_path_meV']:.4f} meV on the FCC path. "
        else:
            msg+=f"{len(r['completed_q'])}/8 irreducible q points have complete linewidth files. "
        if r['verdict']=='Fail':
            msg+='An imaginary optical mode invalidates a harmonic superconducting temperature for this cubic structure. '
        elif q:
            row=q['results']['20']; old=r['comparison']['20']
            msg+=f"At 20 mRy, QE gives {fmt(row['tc_allen_dynes_K'])} K and PxD gives {fmt(old['tc_allen_dynes_K']['PxD'])} K. "
            msg+='QE at 15 / 20 / 25 mRy gives '+' / '.join(fmt(q['results'][t]['tc_allen_dynes_K']) for t in ('15','20','25'))+' K. '
        if sp: msg+=f"At 12³ and 20 mRy the FM seed ends at |M| = {sp['absolute_muB']:.7f} μB."
        if 'k32s5' in r['spin']:
            low=r['spin']['k32s5']
            msg+=f" At 32³ and 5 mRy the net moment is {low['total_muB']:.4f} μB and the FM solution lies {-low['delta_E_vs_zero_seed_lsda_meV']:.4f} meV/f.u. below the zero-seed spin solution."
        add(msg);add('')
    add('![DFPT, spectral and spin audit](dfpt_validation_summary.png)');add('')
    add('## Geometry and spin at 0 GPa')
    add('')
    add('Pairs give OMat24 / PBE. The conventional lattice parameter is (4V)⅓. Ru–H is the mean of six minimum-image distances. Pressure and largest atomic force norm come from the final variable-cell SCF in the QE XML.')
    rows=[];spin=[];free=[]
    for f,r in m.items():
        p=r['reference']; x=r['relaxed'] or {}; t=r['stages']['relax']; g=r['stages'].get('raw',{})
        rows.append([f,cell(p['a_A'],x.get('a_A'),5),cell(p['ru_h_A'],x.get('ru_h_A'),5),fmt(x.get('delta_volume_percent'),4),fmt(t.get('pressure_kbar'),5),fmt(t.get('max_force_Ry_Bohr'),8),x.get('spacegroup','—')])
        diff=x.get('unconstrained_minus_cubic',{})
        free.append([f,fmt(r['initial']['max_internal_projection_A'],7),g.get('geometry',{}).get('spacegroup_at_0p002A','—'),fmt(diff.get('delta_a_A'),8),fmt(diff.get('delta_ru_h_A'),8),fmt(diff.get('delta_free_energy_meV'),6)])
        for width in ('15','20','25','k16s5','k16s10','k16s15','k16s20','k24s5','k24s10','k24s15','k24s20','k32s5'):
            if width not in r['spin']: continue
            z=r['spin'][width]
            k,w=width[1:].split('s') if 's' in width else ('12',width)
            spin.append([f,k+'³',w,fmt(z['total_muB'],7),fmt(z['absolute_muB'],7),fmt(z['delta_E_meV'],7),fmt(z.get('delta_E_vs_zero_seed_lsda_meV'),7)])
    table(['Cell','a (Å)','Ru–H (Å)','ΔV (%)','P (kbar)','Fmax (Ry/bohr)','Group'],rows)
    add('All CIFs resolve to #216 at 0.002 Å. Li and Mg retain a small shear in the source. The production runs restore the Td site orbit and FCC metric at fixed initial volume, then relax all cell and ionic degrees of freedom with QE symmetry. Independent nosym runs start at the literal CIFs. The following differences subtract the cubic result from the unprojected run. Agreement tests sensitivity to the initial shear. A stationary structure can still be a saddle.')
    table(['Cell','Initial internal shift, max (Å)','Free run, 0.002 Å','Δa (Å)','ΔRu–H (Å)','ΔE (meV)'],free)
    add('The first energy column compares smeared total energies with identical k points and width. The last compares two nspin = 2 runs, one with a 0.15 seed on Zr and Ru and one with zero seed. This separates the small energy offset between spin implementations from the magnetic energy gain. Each primitive cell has one formula unit.')
    table(['Cell','k','SCF mRy','M (μB)','Mabs (μB)','FM − NM (meV)','FM − zero seed (meV)'],spin)
    mg=m[CASES[-1]]
    add('At 5 mRy Li is marginal. Its FM − NM energy changes sign between 16³ and 24³ and reaches only −0.0350 meV on 32³. The 24³ and 32³ moments agree within 0.003 μB. This very small energy scale precludes a definitive magnetic ground-state claim.');add('')
    add('Na and Mg show lower-energy FM solutions at 15 mRy. At 16³ the reported site moments on Zr / Ru are 0.1652 / 0.0136 μB for Na and 0.1537 / 0.0089 μB for Mg. These projections do not include all interstitial spin. The solutions indicate an itinerant magnetic tendency. A Stoner parameter and the zero-smearing ground state have not been established. The 20 mRy nonmagnetic phonons and the linewidth broadening ladder do not sample this change of electronic state. A collinear FM seed cannot exclude antiferromagnetism, noncollinearity or another ordering vector.')
    add('');add('![Spin and frozen-mode cross-checks](magnetism_and_soft_mode.png)')
    add('');add('## Harmonic stability');add('')
    rows=[]
    for f,r in m.items():
        s=r['stability'] or {};g=r['completed_q']
        a=g[0]['diagnosis'] if g else {}
        rows.append([f,fmt(r['reference']['min_12_meV'],5),fmt(s.get('min_12_meV'),5),fmt(s.get('min_path_meV'),5),fmt(a.get('minimum',{}).get('cm1'),5),s.get('grid',{}).get('n_imaginary','—'),s.get('path',{}).get('n_imaginary','—')])
    table(['Cell','OMat 12³ meV','QE 12³ meV','QE path meV','Γ optical min cm⁻¹','12³ negative modes','Path negative modes'],rows)
    add('Negative frequencies denote imaginary modes. Translation exclusion uses mass-weighted eigenvector overlap at Γ, including the case where optical modes sort below translations. Raw ph.x frequencies, crystal-ASR interpolation, all soft q coordinates and species weights are in summary.json. The 12³ mesh samples the Brillouin zone and does not bound unsampled points.')
    for f,r in m.items():
        s=r['stability']
        if s:
            for mesh in ('direct','grid','path'):
                obj=s[mesh]['minimum']
                add('');add(f"{f} {mesh} minimum is {obj['cm1']:.5f} cm⁻¹ at ({', '.join(fmt(t,5) for t in obj['q_frac'])}), branch {obj['mode_1based']}, H mass weight {obj['mass_weight']['H']:.2%}.")
    if mg['completed_q']:
        add('');add('### Hydrogen instability in MgZrH₆Ru');add('')
        add('The raw Γ triplet T₁ at 129.083767i cm⁻¹ is entirely hydrogen motion. The translations are modes 4–6. The soft subspace contains a nearly rigid rotation of the RuH₆ octahedron with a small alternating axial component. The OMat24 Γ triplet with matching polarization is positive at 30.18–30.30 meV. This is a sign error in the harmonic curvature at Γ, where the OMat24 supercell samples the mode directly.')
        extra=mg['extra_checks']
        if mg['stability']:
            grid=mg['stability']['grid']
            neg=grid['imaginary']
            nh=sum(x['dominant']=='H' for x in neg)
            add('');add(f"Of 1,728 interpolated q points, {len(set(x['q_index_1based'] for x in neg))} have negative modes. H carries at least half the mass weight in {nh} of {len(neg)} negative modes. The other {len(neg)-nh} have stronger metal participation. Only Γ has a negative eigenvalue among the eight directly sampled q points. The extent of the interpolated soft region needs a finer direct mesh. [Every negative mode](imaginary_modes.csv) is listed by reciprocal coordinates, signed energy and eigenvector weights.")
        for tag in ('gamma12','gamma16'):
            diag=extra.get(tag,{}).get('diagnosis')
            if diag:
                add('');add(f"Independent {tag[5:]}³ k-point DFPT gives {diag['minimum']['cm1']:.6f} cm⁻¹ at Γ, with H mass weight {diag['minimum']['mass_weight']['H']:.2%}.")
        soft=extra.get('soft',{}).get('analysis')
        if soft:
            add('');add(f"The squared overlap of the OMat24 and QE soft-mode subspaces averages {soft['omat_gamma']['mean_squared_subspace_overlap']:.3%}. For the same distortion, the archived OMat24 Hessian gives +{soft['omat_gamma']['K_eV_A2']:.6f} eV/Å². The DFT energy and force differences below test the curvature directly at both the relaxed and projected starting structures.")
            table(['Geometry','k','Max H shift (Å)','Mean ΔE (meV)','E curvature (eV/Å²)','Force curvature (eV/Å²)','From forces (cm⁻¹)'],
                [[z['geometry'],z['k'],z['amplitude_A'],fmt(z['average_delta_E_meV'],6),fmt(z['K_energy_eV_A2'],6),fmt(z['K_force_eV_A2'],6),fmt(z['force_cm1'],3)] for z in soft['pairs'].values()])
            for label,val in soft['extrapolated'].items():
                add(f"At {label[1:]}³, extrapolating the two curvatures to zero amplitude gives {val['energy_cm1']:.3f} cm⁻¹ from energies and {val['force_cm1']:.3f} cm⁻¹ from forces.");add('')
        rel=extra.get('released',{}).get('analysis')
        if rel:
            add(f"Starting 0.04 Å along this mode and relaxing without imposed symmetry gives {rel['geometry']['spacegroup_at_0p002A']} at 0.002 Å tolerance, {rel['energy_below_cubic_meV']:.5f} meV/f.u. below cubic, P = {rel['pressure_kbar']:.4f} kbar and Fmax = {rel['max_force_Ry_Bohr']:.7f} Ry/bohr. Its own phonons and superconductivity are untested.");add('')
            add('[DFT-relaxed CIFs](dft_cifs/) include the [distorted Mg cell](dft_cifs/MgZrH6Ru_I-4.cif). Each file lists all nine sites explicitly.');add('')
        add('The 8³ frozen energy curvature differs from direct DFPT by about 10% in frequency magnitude. The near-identical 12³ and 16³ direct results rule out a sign reversal from k sampling at the target smearing. The residual magnitude discrepancy remains unresolved. The electronic and vibrational checks use the same static PBE approximation.');add('')
    add('');add('## Quantitative EPC comparison');add('')
    add('Entries give PxD / QE and signed 100 × (PxD / QE − 1) in percent. N(EF) is for both spins in states/eV per formula unit. Frequencies are in kelvin. Dashes indicate missing or undefined quantities. For unstable cells, λ and frequencies are diagnostics over the positive spectrum only. No physical Tc or relative Tc error is defined.')
    rows=[];spec=[];ladder=[]
    for f,r in m.items():
        for sig,v in r['comparison'].items():
            rows.append([f,sig]+[match(v,k,n) for k,n in zip(audit.FIELDS,[3,4,2,2,2])])
            spec.append([f,sig,bands(v['lambda_by_band']['PxD']),bands(v['lambda_by_band']['QE']),fmt(v.get('display_spectra_cosine'),4)])
        if r['epc']:
            for sig,z in r['epc']['results'].items():
                ladder.append([f,sig,fmt(z['N_EF_both_eV'],4),fmt(z['lambda_epc'],5),fmt(z['omega_log_K']),fmt(z['omega_2_K']),fmt(z['tc_allen_dynes_K']),fmt(z['direct_4']['lambda_epc'],4),fmt(z['negative_lambda'],4)])
    table(['Cell','mRy','N(EF)','λ','ωlog','ω₂ (rms)','Tc (K)'],rows)
    if data['complete']:
        add('The 20 mRy Tc errors are +3.29% for Li and −8.16% for Na. For Li, higher predicted λ compensates for a lower ωlog. For Na, the predicted λ is within 0.3% of QE, while extra coupling below 30 meV reduces ωlog by about 8.5%. Thus agreement in integrated coupling can hide a shift in spectral weight.')
        add('')
        add('Mg has no physical cubic harmonic λ, ωlog or Tc. Even with the imaginary modes discarded, modes below 5 meV contribute 3.183 to the formal λ at 20 mRy. This sensitivity to nearly zero frequencies makes the truncated moments unsuitable for ranking. The code records any formal Tc from that truncation only in explicitly marked diagnostic fields.')
        add('')
        def summary_row(f):
            e=m[f]['epc']
            z=e['results']['20']
            return [f]+[cell(i.get('lambda_epc'),i.get('tc_allen_dynes_K'),4) for i in (z['direct_4'],z,z['tetrahedron_12'])]
        table(['20 mRy λ / Tc (K)','Direct stars 4³','Interpolated 12³','Tetrahedron 12³'],[summary_row(f) for f in CASES])
    if ladder:
        table(['Cell','mRy','N(EF)','λ','ωlog','ω₂','Tc','Direct λ 4³','Negative λ sum'],ladder)
    add('Partial λ uses unsmoothed mode sums below 30 meV, from 30 to below 100 meV and at least 100 meV. Cosine similarity compares the two displayed α²F curves with identical 2 meV Gaussian smoothing. It measures shape separately from amplitude.')
    table(['Cell','mRy','PxD low / mid / high','QE low / mid / high','Cosine'],spec)
    add('The original screen uses 6³ k and q and 2³ OMat24 force constants. The QE calculation uses the relaxed primitive cell and a 16³ fit, 8³ coarse SCF and 4³ DFPT mesh. Differences combine changes in geometry, integration, phonons and electronic vertices. The 12³ interpolation adds no independent DFPT samples. Signed negative linewidths are retained and quantified. Large mesh dependence or negative weight warrants a caveat.')
    if data['complete']:
        add('');add('All 173 perturbation groups per cell converged. MPI ranks reported IEEE underflow or denormal flags in ph.x. The retained eigenvalues, linewidths and primary sums were checked for finite values. The direct and 12³ λ values provide an independent quadrature check. The raw uncorrected Γ translations are nonzero, so the DOS and dispersion use the crystal acoustic sum rule.')
        add('');add('A fixed-density check selects the 6³ submesh of the new 12³ bands. Differences from the original 6³ screen include geometric and self-consistency effects. The difference between the middle columns isolates sampling at unchanged density.')
        table(['N(EF), 20 mRy','Archive 6³','Subset 6³','Relaxed 12³','Fit 16³'],[
            [f,fmt(r['comparison']['20']['N_EF_both_eV']['PxD'],4),*[fmt(r['epc']['dos_mesh_check']['results']['20'][k]['N_EF_both_eV'],4) for k in ('6','12')],fmt(r['comparison']['20']['N_EF_both_eV']['QE'],4)]
            for f,r in m.items()])
    add('');add('## Reproduction');add('')
    add('All files are relative to benchmarks/gnome_dfpt_validation. Use Python 3.12 with NumPy, SciPy, ASE, spglib and Matplotlib. The reference script reads the two original archives and validates their checksums. To refresh an existing calculation on the configured Windows host, run')
    add('');add('~~~powershell\npython -B reference.py\npython -B collect.py\npython -B soft.py collect\npython -B report.py\npython -B verify.py --remote\n~~~');add('')
    add('For an offline check from this directory run python -B verify.py. The verifier tests source and QE hashes, run completeness, DOS normalization, spectral moments and Allen–Dynes factors from the stored mode weights.');add('')
    add('For a fresh calculation use an empty directory under the designated remote validation root. Run the following commands from the local validation directory. Replace the remote subdirectory name for a new run. The scheduler receives no wall-time limit.')
    add('');add('~~~powershell')
    add("""python -B generate.py prepare
python -B generate.py controls
$key = 'C:/Users/DELL/.ssh/hpclogin_sdiat_ed25519'
$hostNameQE = 'xin.chen@hpclogin.sdiat.cn'
$base = '/public/home/xin.chen/running/PxD_EPC/gnome_dfpt_validation/replay'
ssh -i $key $hostNameQE "mkdir $base && mkdir -p $base/runs/{Li,Na,Mg}ZrH6Ru"
scp -i $key generate.py run.sh post.sh controls.sh verify.sh pseudo.sha256 pseudo.json binaries.sha256 phonons.py epc.py "${hostNameQE}:$base/"
foreach ($f in 'LiZrH6Ru','NaZrH6Ru','MgZrH6Ru') {
    scp -i $key "runs/$f/initial.json" "runs/$f/relax.in" "runs/$f/raw.in" "${hostNameQE}:$base/runs/$f/"
}
ssh -i $key $hostNameQE "source /etc/profile; cd $base && bash run.sh submit LiZrH6Ru NaZrH6Ru MgZrH6Ru"
# Once the main jobs have finished, run independent geometry and spin controls
ssh -i $key $hostNameQE "source /etc/profile; cd $base && bash controls.sh submit LiZrH6Ru NaZrH6Ru MgZrH6Ru"
# After the controls
python -B narrow.py
foreach ($f in 'LiZrH6Ru','NaZrH6Ru','MgZrH6Ru') {
    ssh -i $key $hostNameQE "source /etc/profile; cd $base && mkdir runs/$f/dense && jsub -q normal -n 48 -R 'span[hosts=1]' -J ${f}_dense bash $base/controls.sh dense $f"
    ssh -i $key $hostNameQE "mkdir $base/runs/$f/narrow $base/runs/$f/fine"
    foreach ($kind in 'narrow','fine') {
        $inputs = (Get-ChildItem "runs/$f/$kind/*.in").FullName
        scp -i $key @inputs "${hostNameQE}:$base/runs/$f/$kind/"
    }
    ssh -i $key $hostNameQE "source /etc/profile; cd $base && bash verify.sh submit $f narrow fine"
}
ssh -i $key $hostNameQE "source /etc/profile; cd $base && mkdir -p runs/MgZrH6Ru/{soft,released}"
$inputs = (Get-ChildItem "runs/MgZrH6Ru/soft/*.in").FullName
scp -i $key @inputs runs/MgZrH6Ru/soft/manifest.json "${hostNameQE}:$base/runs/MgZrH6Ru/soft/"
scp -i $key runs/MgZrH6Ru/released/release.in "${hostNameQE}:$base/runs/MgZrH6Ru/released/"
ssh -i $key $hostNameQE "source /etc/profile; cd $base && bash verify.sh submit MgZrH6Ru gamma12 gamma16 soft released"
~~~""")
    add('')
    add('The commands above replay the archived frozen distortions. To regenerate them from the archived eigenvectors, run python -B soft.py prepare and python -B distort.py. The collector targets the original directory and the replay directory is separate. Only jsub jobs run QE. Large wavefunctions remain remote.')
    add('')
    add('## Interpretation and provenance');add('')
    add('All EPC results use nonmagnetic DFPT and μ* = 0.10 with both Allen–Dynes factors. The logarithmic and rms frequencies use partial λ as weights. See [QE phonon inputs](https://www.quantum-espresso.org/Doc/INPUT_PH.html) and [QE 7.6 source](https://github.com/QEF/q-e/tree/qe-7.6/PHonon/PH) for implementation details. No anharmonic, quantum nuclear, thermodynamic stability or experimental claim follows from this screen.')
    add('')
    add('For these comparisons a sampled imaginary mode beyond the three translations fails the cubic harmonic test. A lower-energy FM solution at the target width also fails the nonmagnetic test if it gains more than 0.1 meV and retains more than 0.05 μB. Any moment exceeding 0.05 μB on a sensitivity test triggers a caveat. Other pass criteria chosen here include a converged structure, less than 20% error in both central Tc and λ, less than 15% Tc variation to either neighboring width, less than 20% direct-to-interpolated λ drift and less than 1% negative λ weight.')
    add('')
    add('All six PseudoDojo UPFs matched the local reference archives and the remote staged hashes. Job 329339 handed off after completed Na relaxation on a slow node. The Mg controls wrapper 329342 returned 1 after saving all six individually converged PW outputs. Their completion records, hashes and XML were checked independently. Job 329344 used only Li Γ for file-format testing and supplies no physical data. The extra Mg Γ tests used a clean QE stop request on slow nodes after the SCF runs. Jobs 329367 and 329371 reuse those SCF files. No main DFPT run was stopped.')
    add('')
    for f,r in m.items(): add(f"- {f} jobs "+', '.join(sorted(r['jobs'])))
    return '\n'.join(lines)+'\n'

def manifest(verify=False):
    target=ROOT/'SHA256SUMS'
    files=[p for p in ROOT.rglob('*') if p.is_file() and p!=target and '__pycache__' not in p.parts]
    entries=''.join(f'{digest(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in sorted(files,key=lambda x:x.as_posix()))
    if verify:
        if entries!=target.read_text(encoding='utf8'): raise ValueError('Inventory or content differs from SHA256SUMS')
        print('Verified',len(files),'artifacts')
    else: target.write_text(entries,encoding='utf8',newline='\n')

def build():
    data,ref=audit.main()
    figure(data,ref)
    diagnostics.plot(data)
    (ROOT/'README.md').write_text(readme(data,ref),encoding='utf8',newline='\n')
    manifest()
    manifest(True)
    return data
if __name__=='__main__':
    if 'verify' in sys.argv: manifest(True)
    else: build()
