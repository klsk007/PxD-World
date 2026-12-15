"""Render the technical report after the one-way local score join."""
from pathlib import Path
from collections import Counter
import json, math
import numpy as np
from score_converged import T,L,W,TR,LR,F,C,arrays,scores,OUT,FIG

def load(f): return json.loads(Path(f).read_bytes())
x=load(OUT)
rows=x['per_material']
g=x['paired_comparison']
s=g['all_blind']
a=load('training_split_audit.json')
manifest=load('blind240_prediction_manifest.json')
assert manifest['verified']==x['ok_count']==len(rows)==240
assert manifest['sha256']==x['provenance']['prediction_files_sha256']
ref=arrays(rows,'dfpt_ref')
fast=arrays(rows,F)
pred=arrays(rows,C)
new=[r[C] for r in rows]
re=[r['relaxation'] for r in rows]
gamma=[r for r in rows if r[F]['supercell']==[1]*3]
b=a['partitions']['train']
overlap={h['mat_id']:h for h in b['composition_matches']}
names={'all_blind':'All','dim_3D':'3D','dim_2D':'2D','both_stable':'Stable in both','fast_stable':'Fast stable','converged_stable':'Expanded stable',
       'fast_gamma':'Stored Γ only','fast_rule_gamma':'Replayed Γ rule','fast_expanded':'Stored expanded','fast_rule_expanded':'Replayed expanded',
       'nsites_ge_7':'7–10 atoms','composition_unseen':'Composition unseen'}
def pair(v,key,sub,dec=3):
    def val(k):
        t=v[k][key][sub]
        return '—' if t is None else f'{t:.{dec}f}'
    return val('fast')+' → '+val('converged')
def auc(v):
    return ' → '.join(f"{v[k]['discovery_screening']['Tc_ge_10K']['roc_auc']:.3f}" for k in ['fast','converged'])
def interval(v,key,dec=3):
    d=v['paired_delta'][key]
    return f"{d['estimate']:+.{dec}f} [{d['ci95'][0]:+.{dec}f}, {d['ci95'][1]:+.{dec}f}]"
def vec(x):
    return '×'.join(str(i) for i in x)
def span(z):
    vals=np.percentile(z,[0,50,100])
    return ' / '.join(f'{v:g}' for v in vals)
def line(*e): return '| '+' | '.join(map(str,e))+' |'
def tab(header,values):
    return '\n'.join([line(*header),line(*['---']*len(header))]+[line(*v) for v in values])
def diff_summary(x,y):
    a,b=np.abs(x-ref[0]),np.abs(y-ref[0])
    return f"{np.sum(b<a)} lower, {np.sum(b>a)} higher, {np.sum(b==a)} unchanged"
result=tab(['Cohort','n','MedAE (K)','MAE (K)','RMSE (K)','Bias (K)','ρ(Tc)','AUC ≥10 K'],
        [[name,g[k]['n'],*[pair(g[k],T,col+'_K',2) for col in ('medae','mae','rmse','bias')],pair(g[k],T,'spearman_r'),auc(g[k])] for k,name in names.items()])
part=tab(['Cohort','λ MAE','ρ(λ)','ωlog MAE (meV)','ρ(ωlog)'],
        [[name,pair(g[k],L,'mae'),pair(g[k],L,'spearman_r'),pair(g[k],W,'mae_meV',2),pair(g[k],W,'spearman_r')] for k,name in names.items()])
ci=tab(['Cohort','ΔMedAE (K)','ΔMAE (K)','Δρ(Tc)','Δρ(λ)','ΔAUC ≥10 K'],
        [[names[k],*[interval(g[k],key,2 if 'K' in key and 'AUC' not in key else 3) for key in ('Tc_MedAE_K','Tc_MAE_K','Tc_rho','lambda_rho','AUC_10K')]]
         for k in ['all_blind','dim_3D','dim_2D','both_stable','fast_gamma','fast_rule_gamma','composition_unseen']])
def diag(label,z):
    stats=scores(ref,np.array(z))
    return [label,f"{stats[T]['medae_K']:.2f}",f"{stats[T]['mae_K']:.2f}",f"{stats[T]['spearman_r']:.3f}",
        f"{stats[L]['spearman_r']:.3f}",f"{stats['discovery_screening']['Tc_ge_10K']['roc_auc']:.3f}"]
ds=[diag('Fast',fast),diag('Expanded, primary',pred),
    diag('Expanded, ordinary double delta',arrays(new,'ordinary_double_delta')),
    diag('Transport spectrum only',arrays(new,'transport_moments'))]
diagnosis=tab(['Calculation','MedAE (K)','MAE (K)','ρ(Tc)','ρ(λ)','AUC ≥10 K'],ds)
flags=[sum(r[m][L]>1.5 and r[m][LR]<=.05 for r in rows) for m in [F,C]]
orig_counts=Counter(tuple(p['supercell']) for p in new)
slabs=[r for r in rows if r['dim']=='2D']
def periodic(r):
    return [x for j,x in enumerate(r[C]['supercell_lengths_A']) if j!=r['vacuum_axis']]
shortest=np.array([min(periodic(r)) for r in rows])
def force(k): return np.array([z[k] for z in re])
before=force('fmax_before')
after=force('fmax_after')
status=Counter(z['reason'] for z in re)
def contacts():
    return tab(['Benchmark ID','Dimension','Reduced species counts','Training source','Near match'],
         [[mid,h['dim'],h['canonical_formula'],h['source'].replace('_',' '),'yes' if any(z['near_match'] for z in b['composition_matches'] if z['mat_id']==mid) else 'no']
         for mid,h in sorted(overlap.items())])
def ad_reference():
    # Reference consistency only, never called in either prediction stage.
    la=ref[1]
    wk=np.array([r['dfpt_ref']['wlog_K'] for r in rows])
    den=.938*la-.10
    mc=wk/1.2*np.exp(-1.04*(1+la)/np.where(den>0,den,np.inf))*(den>0)
    return f"For the {np.sum(ref[0]>1)} supplied references above 1 K the median absolute difference from the simplified expression evaluated at the reference λ and ωlog is {np.median(np.abs(mc-ref[0])[ref[0]>1]):.3f} K. The source JSON does not contain ω₂ or the full DFPT spectrum, so an exact per-row reconstruction of f₂ from the release fields alone is unavailable."
def qs():
    return tab(['Dimension','n','Supercell atoms','q points','Primitive k points','All periodic lengths ≥7.5 Å','All periodic lengths ≥8 Å'],
             [[dim,len(z),span([r[C]['supercell_atoms'] for r in z]),span([r[C]['q_count'] for r in z]),span([math.prod(r[C]['k_mesh']) for r in z]),
               sum(min( periodic(r))>=7.5 for r in z),sum(min(periodic(r))>=8. for r in z)] for dim,z in [('3D',[r for r in rows if r['dim']=='3D']),('2D',slabs),('All',rows)]])
def tc_detail():
    indices=np.argsort(-np.abs(pred[0]-ref[0]))[:8]
    return tab(['ID','Formula','Dim','DFPT K','Fast K','Expanded K','λ','λtr','Imag.','Final fmax'],
        [[rows[i]['mat_id'],rows[i]['reduced_formula'],rows[i]['dim'],*[f'{v[0,i]:.2f}' for v in (ref,fast,pred)],f"{new[i][L]:.3f}",f"{new[i][LR]:.3f}",
           new[i]['n_imag_optical'],f"{after[i]:.4f}"] for i in indices])
def smear():
    spread=np.ptp([[u[T] for u in p['smearings']] for p in new],axis=1)
    return f"The per-material range across the three widths has a median of {np.median(spread):.2f} K and a 90th percentile of {np.percentile(spread,90):.2f} K. {np.sum(spread>10)} entries span more than 10 K."
def controls():
    out=[]
    for system in ['MgB2','H3S']:
        for suffix in ['0.14','0.1','0.08','fine0.08','fine0.065','fine0.055']:
            y=load('controls/'+system+'_'+suffix+'.json')
            out.append([system,'0.15–0.25' if 'fine' in suffix else '0.10–0.20',suffix.replace('fine',''),vec(y['k_mesh']),
                        f"{y[L]:.4f}",f"{y[T]:.2f}",f"{y['ordinary_double_delta'][L]:.4f}",y['n_imag_optical']])
    return tab(['Route B','σ range (eV)','Spacing (Å⁻¹)','k mesh','λ','Tc (K)','Ordinary λ','Imag.'],out)
def relax_check():
    z=load('controls/relax_gamma.json')
    parts=[]
    for k,h in z.items():
        x0=np.array(h['ideal'])
        d,r=[np.array(h[u]) for u in ('displaced','recovered')]
        parts.append(f"{k} changed from {np.sqrt(np.mean((d-x0)**2)):.3f} to {np.sqrt(np.mean((r-x0)**2)):.3f} meV RMS deviation from the sorted ideal Γ optical frequencies. The imaginary-mode counts were {sum(d<0)} and {sum(r<0)}.")
    return ' '.join(parts)
def transition():
    return tab(['Fast stability','Expanded stable','Expanded imaginary'],
        [[label,*[sum((r[F]['n_imag_optical']==0)==i and (r[C]['n_imag_optical']==0)==j for r in rows) for j in (True,False)]]
         for label,i in [('Stable',True),('Imaginary',False)]])
def solver_counts():
    import hashlib
    return [manifest['versions'].get(hashlib.sha256(Path('epw_integrate'+s+'.py').read_bytes()).hexdigest(),0) for s in ('','_lapack')]

def flagged_table():
    return tab(['Material','Formula','Fast λ / λtr','Expanded λ / λtr','DFPT Tc (K)','Fast Tc (K)','Expanded Tc (K)'],
        [[r['mat_id'],r['reduced_formula'],*[f"{r[m][L]:.3f} / {r[m][LR]:.3f}" for m in (F,C)],*[f"{r[m][T]:.2f}" for m in ('dfpt_ref',F,C)]]
         for r in rows if r[F][L]>1.5 and r[F][LR]<=.05])
non_gamma=np.array([sum(sum(q['lambda_modes']) for q in p['q_modes'][1:])/p[L] for p in new])
assert np.all(non_gamma>0)

body=f"""# PxD-EPC Stage 2 Beta on the fixed Alexandria 240

## Main result

All 240 materials produced a prediction, with 160 bulk structures and 80 monolayers. The main comparison uses the full Allen–Dynes temperature at μ* = 0.10. The fast and expanded protocols share a pretrained model. The expansion, internal relaxation, electronic quadrature and spectral moments changed together.

| Measure | Fast → expanded | Paired change and 95% interval |
| --- | --- | --- |
| Median absolute Tc error (K) | {pair(s,T,'medae_K',2)} | {interval(s,'Tc_MedAE_K',2)} |
| Mean absolute Tc error (K) | {pair(s,T,'mae_K',2)} | {interval(s,'Tc_MAE_K',2)} |
| Tc rank correlation | {pair(s,T,'spearman_r')} | {interval(s,'Tc_rho')} |
| λ rank correlation | {pair(s,L,'spearman_r')} | {interval(s,'lambda_rho')} |
| ROC AUC for Tc ≥10 K | {auc(s)} | {interval(s,'AUC_10K')} |

The expanded calculation reduced absolute Tc error for **161 of 240** materials. Error increased for 72 and stayed unchanged for seven. The paired intervals support lower mean and median errors and improved λ ranking. The intervals for Tc ranking and 10 K screening include zero. The model still overpredicts Tc by 9.67 K on average.

For the requested 104 cases identified by replaying the fast rule, the median absolute error fell from 18.78 to 12.26 K. The saved archive has 103 actual Γ-only runs. Their corresponding change was 18.87 to 12.32 K. Both comparisons appear below.

**Numerical scope.** All 240 calculations included nonzero q contributions. Only 137 achieved 7.5 Å on every periodic vector. A total of 208 structures met the primitive force target, 208 had no sampled imaginary modes and 182 passed both checks. “Converged” in the filenames denotes this expanded protocol. The data do not establish convergence for every material.

**Blindness and training overlap.** Prediction used only geometry, dimension, species and identifiers, with a frozen checkpoint. No label entered any prediction, queue decision, correction, retry or parameter choice. The fixed set has 240 unseen training IDs. Exact reduced compositions derived from the training atom lists are unseen for **228/240** entries (95.0%). The original file flags all 240. This distinction matters when interpreting out-of-distribution accuracy.

![Uncapped parity, screening and paired uncertainty]({FIG}.png)

[Vector figure]({FIG}.pdf) · [Caption and plotting conventions](source_data/{FIG}/caption.md) · [Full numerical results]({OUT})

## Paired validation

Each arrow goes from the saved fast prediction to the expanded calculation on the same IDs. No Tc, λ, or ωlog value was clipped or dropped. The legacy scorer capped Tc at 150 K and λ at 10 for some statistics. Recomputing both protocols from raw predictions keeps extreme errors visible. Bias is prediction minus DFPT. MedAE is the median of absolute differences. The ranking metrics are Spearman correlations and tie-aware ROC areas, using predicted Tc as a continuous score. The 10 K class has {s['fast']['discovery_screening']['Tc_ge_10K']['positives']} positives out of 240.

{result}

{part}

The largest gains were in the absolute scale of Tc. For 3D materials, the AUC rose slightly, from 0.790 to 0.807. For the smaller 2D cohort it fell from 0.725 to 0.698, and λ MAE increased from 0.817 to 0.962 even as λ ranking improved. Within the 228 composition-unseen materials the median Tc error fell by 3.09 K. The main error improvement therefore persists when measured on compositions absent from both training stages.

### What changed, with uncertainty

Differences are expanded minus fast. Smaller errors and larger correlations or areas favor the expanded protocol. Brackets give paired 95% percentile intervals from 5,000 reduced-composition cluster bootstrap draws within each cohort, seed 20261214. All repeats of a sampled composition travel together. These are descriptive, overlapping cohorts with no multiplicity adjustment. Intervals quantify material sampling variability, conditional on this benchmark and model. They exclude model retraining, systematic DFPT error and numerical discretization uncertainty.

{ci}

### Why two Γ-only rows appear

Replaying the supplied <code>choose_fast_commensurate_sc</code> gives 104 Γ-only and 136 expanded structures. The archived results contain 103 and 137. For <code>agm005480008</code> the three 4.82045 Å vectors exceed the 4.8 Å rule, but the archive stores 2×1×1. The stored Γ-only row uses the actual archived predictions. The replayed row uses the requested 104 IDs, retaining that one stored expanded prediction because an archived Γ-only value is unavailable. The 7–10 atom cohort contains {g['nsites_ge_7']['n']} structures. The remaining Γ-only entries are smaller cells. No archived result was overwritten.

### Stability and residual forces

Stable means zero strictly negative signed frequencies after the three translations are removed. Nonzero q acoustic modes count even though the historical output key is <code>n_imag_optical</code>. Stability is limited to sampled q. The comparison on the intersection is paired, and the two protocol-defined cohorts are also evaluated as matched pairs. Changing the q grid can reveal previously unobserved instabilities.

{transition()}

All structures, including {sum(p['n_imag_optical']>0 for p in new)} with imaginary modes and {sum(p['n_soft_excluded']>0 for p in new)} with soft nonnegative modes excluded, contribute to the headline metrics. The resulting Tc for an unstable configuration is a positive-mode diagnostic. It does not establish superconductivity of a stable phase. Across the expanded calculation, {sum(p['n_imag_optical'] for p in new)} imaginary modes and {sum(p['n_soft_excluded'] for p in new)} modes in [0, 3.5) meV were omitted from the spectrum. The original 3.5 meV lower limit was kept, including the possibility of missing real soft-mode coupling.

The median primitive-cell maximum force changed from {np.median(before):.5f} to {np.median(after):.5f} eV/Å. {sum(before<=.01)} already passed and {sum(after<=.01)} passed after relaxation. The 95th percentile after relaxation was {np.percentile(after,95):.4f} eV/Å and the largest was {after.max():.4f} eV/Å. Of the repeated equilibrium cells, {sum(p['sc_fmax']<=.01 for p in new)} also passed 0.01 eV/Å. The largest accepted atomic shift was {force('max_shift_A').max():.4f} Å.

{tab(['Stop condition','Count'],[[k,v] for k,v in sorted(status.items())])}

The residual-force criterion was applied to the raw force, with symmetry projected for the step direction. When the allowed subspace had negligible force, the shift guard fired or the step budget was reached, the evaluated geometry with the lowest maximum force was retained. None of these outcomes triggered material exclusion. Cell vectors were fixed, so residual stress could remain. The paired protocol comparison cannot isolate a causal effect of pre-relaxation on stability or accuracy.

## Physics and numerical audit

### Sampling and finite differences

The fast script used a 12-atom cap, a short-vector threshold of 4.8 Å, an automatic primitive mesh scaled down and capped at 14 per supercell direction, a filling width of 0.20 eV and a single 0.22 eV Gaussian double delta. The standalone calculation uses these steps.

1. Identify the padded axis of a monolayer by its largest circular fractional gap times the corresponding perpendicular height. Require a gap over 7.5 Å and keep both k and q counts equal to one on that axis. Use three periodic axes for bulk.
2. Choose diagonal repeats with at most 48 atoms. First maximize the number of expanded periodic axes. Then minimize the sum of squared positive log shortfalls from 8 Å, breaking ties by smaller volume then lexicographic order. Every material expands at least two periodic directions. For {sum(r['dim']=='3D' and min(r[C]['supercell'])==1 for r in rows)} bulk cells one direction remains undoubled. {sum(shortest<7.5)} entries fall short of 7.5 Å on at least one periodic axis. There are {sum(any(d%2==0 for d in p['supercell']) for p in new)} grids with at least one exact half-grid point. The other {orig_counts[(3,3,1)]} are 3×3×1 monolayer grids, which include nonzero q but omit the half-grid point. Vector lengths alone do not measure convergence in skew cells.
3. Run fixed-cell ASE BFGS on the PxD-EPC force field in the primitive cell. Remove translation, average forces and displacements over the input space group at 10⁻⁴ Å tolerance, allow 30 steps up to 0.045 Å each and reject excursions above 0.25 Å. Use the 0.010 eV/Å raw maximum force target. This tests a fixed structural basin and can preserve a saddle point.
4. Evaluate central differences of forces and H at ±0.015 Å on a common set of Wannier lattice translations. Displace every Cartesian degree of freedom in one primitive repeat. Equivalent displacements in other repeats follow by exact lattice translations. Average the equilibrium Hamiltonian over repeats. The maximum deviation from this average was {max(p['h_translation_max_eV'] for p in new):.3g} eV. Force differentiation is enabled only inside each model frame, the Wannier head receives detached tensors, and CUDA caches are released between materials. Maximum reported peak allocated memory for a production response was {max(r['fd_peak_GB'] for r in rows):.2f} GB.

Counts in the next table show minimum / median / maximum where applicable. The mesh is expressed in primitive coordinates.

{qs()}

The commensurate Fourier transform uses Φ(q) = Σₜ exp(+2πi q·t) Φ(0,t). In the vertex from k to k+q, a hopping from repeat t to t+L carries exp(−2πi q·t) exp(+2πi k·L). The derivative is summed over repeats, and the q weights sum to one. This preserves the nonzero-q information of the folded supercell while reducing both the number of frames and the matrix dimension. No additional q interpolation was assumed. Summing the mode-resolved contributions verifies strictly positive nonzero-q λ for {sum(non_gamma>0)} structures. The median fraction of total λ from nonzero q was {np.median(non_gamma):.1%}, with an interquartile range of {np.percentile(non_gamma,25):.1%} to {np.percentile(non_gamma,75):.1%}. These weights combine optical and acoustic modes away from Γ.

### Acoustic translations and electronic integration

The read-only implementation in <code>repo_04c7ecc/src/pxd_epc/wannier_epw.py</code> already applied both acoustic sum rules. The standalone calculation Hermitian-symmetrizes the force matrix at each q. At Γ it projects the Cartesian translation subspace out of both sides of Φ and subtracts each rigid-translation derivative from the Wannier perturbation in the moving basis. The dynamical matrix is solved on the complement of mass-weighted translations. Nonzero q acoustic branches are retained. Maximal absolute translation residuals across all 240 follow.

{tab(['Matrix','Before','After','Unit'],[[name,f"{max(p['asr']['before_'+key] for p in new):.4g}",f"{max(p['asr']['after_'+key] for p in new):.4g}",unit] for name,key,unit in [('Φ','phi','eV/Å²'),('∂H/∂u','dh','eV/Å')]])}

Primitive k grids are Γ centered. Reciprocal-vector spacing is at most 0.065 Å⁻¹ in bulk and 0.040 Å⁻¹ in plane, with at least 16 or 32 samples per periodic direction, rounded up to multiples of the corresponding q counts. The spin-degenerate electron count comes from the model's active Wannier basis. For each Gaussian σ = 0.15, 0.20, 0.25 eV, the filling equation is solved independently in double precision. The maximum count discrepancy was {max(abs(z['filling']-p['nelect']) for p in new for z in p['smearings']):.3g} electrons. The Gaussian is exp[−(Δε/σ)²]/(√π σ). The middle filling defines the displayed Fermi level. Bands needed within six widths are retained, with a 10⁻⁷ eV numerical degeneracy tolerance and negligible pair tails skipped. Hamiltonian diagonalizations are complex128, projected matrix-element contractions complex64 and sums float64.

For each width, the primary quadrature uses the normalized Fermi-surface average of [Koretsune and Arita, Eqs. 5–8](https://arxiv.org/pdf/1610.09441#page=3). Define N = ⟨Σₙδₙₖ⟩ₖ per spin and J = ⟨Σₙₘδₙₖδₘ,ₖ₊q⟩ₖq. The mode contribution including its q weight is

$$
\\lambda_{{q\\nu}} = \\frac{{2 N}}{{N_q J E_{{q\\nu}}}}
\\left\\langle\\sum_{{nm}} |g_{{mn\\nu}}(k,q)|^2 \\delta_{{nk}}\\delta_{{m,k+q}}\\right\\rangle_k .
$$

Here E is the phonon energy in eV, and g includes the mass-weighted zero-point displacement. The ordinary double delta uses 1/N in place of N/J. The expressions coincide at J = N² for fully sampled independent k and k+q. The published normalization corrects the integration measure using only the computed spectrum. We use the same dense Gaussian mesh for N instead of a separate tetrahedron DOS. The normalization cannot remove all errors in a sharply varying vertex or flat band. No velocity floor, transport blend, reference-derived factor or fitted scale is used. The production result averages the three sets of mode weights before taking spectral moments. {smear()}

### Allen–Dynes definition and transport

The [Alexandria datasets](https://alexandria.icams.rub.de/datasets.html), [3D workflow](https://doi.org/10.1002/adma.202307085) and [2D Methods, Eqs. 1–3](https://pubs.rsc.org/en/content/articlepdf/2025/mh/d4mh01753f#page=7) support the full strong-coupling expression at μ* = 0.10. The repository already included f₁ and f₂. The change here is direct evaluation of moments from the discrete mode weights, which avoids the small change in moments caused by broadening a plotted spectrum. These electronic and phonon meshes differ from the original DFPT workflow, which used a fine double grid and Methfessel–Paxton integration. This benchmark evaluates a learned surrogate against existing DFPT data.

With λ = Σᵢλᵢ, ωlog = exp(Σᵢ λᵢ ln ωᵢ / λ), ω₂ = √(Σᵢ λᵢ ωᵢ² / λ), and r = ω₂/ωlog, the formula is

$$
T_c = f_1 f_2 \\frac{{\\omega_{{\\log}}[\\mathrm{{K}}]}}{{1.20}}
\\exp\\!\\left[\\frac{{-1.04(1+\\lambda)}}{{\\lambda-\\mu^*(1+0.62\\lambda)}}\\right],
$$

$$
f_1=\\left[1+\\left(\\frac{{\\lambda}}{{2.46(1+3.8\\mu^*)}}\\right)^{{3/2}}\\right]^{{1/3}},
\\qquad f_2=1+\\frac{{(r-1)\\lambda^2}}{{\\lambda^2+[1.82(1+6.3\\mu^*)r]^2}} .
$$

ωlog in meV is converted to kelvin with kB. If the pairing denominator is nonpositive or λ vanishes, the implementation returns zero. The JSON also records the simplified value with f₁f₂ omitted and the full value at μ* = 0.13. {ad_reference()}

The transport diagnostic replaces the squared vertex with its velocity-weighted counterpart. In the nondegenerate case the weight is |v′−v|²/(2⟨v²⟩FS). Within numerical multiplets the matrix difference V′g − gV preserves the trace under rotations. Its own spectral moments produce the counterfactual transport Tc. The comparison to pairing labels is a diagnostic of scattering geometry. It is not a measured transport transition or a replacement for pairing Tc.

{diagnosis}

The ordinary double delta yielded better ranking on this particular set, while the normalized quadrature reduced the absolute errors. The transport calculation had a lower median error and substantially weaker ranking. These secondary scores did not change the prespecified primary prediction.

At the prespecified flag λ > 1.5 and λtr ≤ 0.05, the count changed from {flags[0]} to {flags[1]}. Low transport coupling can also reflect forward scattering. The flag is insufficient to identify a flat band or classify a pairing result as spurious.

{flagged_table()}

The two Pt hydrides in this table show substantial reductions in Tc error, but they do not establish a general correction for hydrides. The largest remaining errors below include two Pd hydrides.

## Non-blind checks

Route B supplied the structural definitions of MgB₂ and H₃S at the 2.98 Å conventional lattice constant for H₃S. The ideal primitive cells already had maximum forces below 3 × 10⁻⁷ eV/Å, so relaxation left both unchanged. Displacing the first atom by 0.035 Å along x tested actual recovery. MgB₂ went from 0.23762 to 0.00706 eV/Å in six steps, and H₃S went from 0.55111 to 0.00593 eV/Å in two. A supplementary primitive Γ-only Hessian check on these controls compared the initial, displaced and recovered structures. {relax_check()} The controls test force reduction and curvature recovery. Neither displaced control had an imaginary Γ optical mode to remove.

The following checks used the same force and vertex data at q grids 2×3×2 (MgB₂) and 2×2×3 (H₃S). Each row averages three equally spaced Gaussian widths in the specified range. The initial narrow-width sequence showed substantial mesh sensitivity in H₃S. With 0.15, 0.20 and 0.25 eV the 0.065 to 0.055 Å⁻¹ refinement changed Tc by about 0.09 K in MgB₂ and 3.42 K in H₃S. The 2D spacing is a denser in-plane quadrature choice. Neither control establishes convergence for monolayers.

{controls()}

An independent check assembled the full translated supercell force matrix, Hamiltonian and derivatives from the saved Route B tensors on a small 3×1×1 folded electronic grid. It compared the ordinary and normalized λ, Fermi energy, signed modes and ωlog to the primitive representation. Both linear algebra paths passed. Maximum absolute discrepancies were below 2.5 × 10⁻¹³ meV for phonon frequencies, 1.5 × 10⁻¹² eV for the Fermi level and 1.6 × 10⁻⁸ for λ. This checks phase conventions, mode normalization and summation, conditional on the same finite differences. [Direct folding](controls/folding.json) · [LAPACK check](controls/folding_lapack.json) · [Relaxation check](controls/relax_gamma.json).

## Training data and leakage audit

The input flags were retained verbatim. The independent audit examined 17,934 Stage 1 train records and 4,011 Stage 2 train records (860 Wannier Hamiltonian, 3,106 band, 45 hydride). It extracted species from the actual structures and divided each element count by the common greatest divisor. Across all 236 unique benchmark compositions, 225 were absent and 11 were present in training. The 12 affected benchmark records are listed below. A separate identifier check found no matching training IDs. The validation partition contained {a['partitions']['val']['benchmark_id_hits']} matching benchmark ID and the test partition contained {a['partitions']['test']['benchmark_id_hits']}. These partitions are reported separately. This check covers the identified Stage 1 and 2 manifests. It does not establish exclusion from any backbone pretraining corpus.

{contacts()}

For the single Stage 2 near match, the band manifest for mp-1207032 has a reduced-formula field of PPdY, while its stored structure has P₂Pd₂Y. The benchmark entry agm002178002 and the training example pass a geometry comparison with pymatgen StructureMatcher, no volume rescaling, primitive reduction, length tolerance 0.10, site tolerance 0.20 and angle tolerance 3°. Similarity does not prove identical inputs. The full [audit](training_split_audit.json) records all pairs, paths, partition counts and input hashes. The composition-unseen cohort is a sensitivity analysis. Every affected entry remains in the principal comparison.

The original fast worker copied references into records and printed them after prediction. The new local export projects the fixed input onto exactly mat_id, dim, symbols, cell and positions. Both production worker implementations consume only that hash-checked export and frozen model inputs. They do not open the full dataset or the fast archive. No label-dependent filtering, parameter selection, regression, transport mixing, empirical scaling or post-calibration was performed. The split audit and the scorer have no path back to the workers. The scorer checks the ID set, reference consistency with the archive, finite outputs and successful statuses, and joins targets only after the 240 prediction files are complete.

## Largest absolute Tc errors

These examples were selected by error after scoring, solely for interpretation. Final fmax is in eV/Å. The JSON retains every mode and all three widths for follow-up.

{tc_detail()}

The two largest overpredictions, NaPdCs₂H₆ and LiPdRb₂H₆, both passed the force criterion, had no sampled imaginary modes and used 1×2×2 cells. Their predicted λ values were 4.58 and 3.16, compared with 0.45 and 0.66 in DFPT. For NaPdCs₂H₆ the three widths produced 197.5–293.3 K, indicating strong integration sensitivity. For LiPdRb₂H₆ they produced 165.6–175.0 K, all far above 12.86 K. Both also have substantial transport coupling. The residual error therefore extends beyond a Γ-only artifact or the low-transport flag. A future independent study could check the active orbital occupations, near-Fermi dispersion, q sampling and displacement derivatives against held-out DFPT controls. No such comparisons were fed back into this run.

## Reproducibility

The benchmark directory on <HPC_HOST> is <code>/path/to/hpc_home/running/PxD_EPC/bench_public_epw/</code>. The Stage 2 Beta checkpoint is <code>/path/to/hpc_home/running/PxD_EPC/runs/multisc_04c7ecc_beta/wannier_epw/PxD-ERC-Wannier-MultiDomain-beta.pt</code>. All scientific changes reside outside the repository. The original <code>results_beta/</code> remains separate from <code>results_beta_converged/</code>. Jobs used the GPU queue, four cores and one GPU with gmem=20000. No walltime or external execution limit was set. After verification, three remaining pending benchmark requests (327814, 327815, 327818) were canceled. No other jobs were modified.

1. Run <code>prepare_geometries.py</code> locally for the whitelisted structure projection. The independent <code>audit_training_split.py</code> uses that projection on the cluster.
2. Use <code>submit_controls.sh</code> and, once the controls are ready, its <code>supplement</code> option. The scripts <code>control_mesh.py cpu</code> and <code>verify_folding.py</code> reproduce the mesh and folding checks from the control tensors.
3. The workers claim an ID using atomic directory creation. They commit complete tensors and per-ID JSON via same-directory rename. The two-stage launchers are <code>submit_fd.sh</code>, <code>submit_fd_extra.sh</code> and <code>submit_integration.sh</code>. The last integration pass used <code>submit_sweep.sh</code> to pick up responses committed after earlier workers passed those IDs. For a fresh run, <code>submit_both.sh</code> alone also dispatches both stages. Use a fresh output location for a new protocol. The <code>run_converged.sh</code> environment prevents repository bytecode writes.
4. Of 240 predictions, {solver_counts()[0]} used the GPU eigensolver and {solver_counts()[1]} used the four-core LAPACK eigensolver for the electronic bands. <code>build_lapack_worker.py</code> derives the latter from the same pinned source. Both use the same double-precision Hermitian eigenproblem and GPU vertex contractions. Per-material files identify both job IDs and code hashes. The exact [prediction manifest](blind240_prediction_manifest.json) binds the label-free files to this comparison.
5. Verify the completed predictions with <code>python verify_converged.py</code>, then run <code>python score_converged.py --pred-dir results_beta_converged/predictions</code> and <code>python report_converged.py</code>. The full JSON preserves original metadata and references, fast predictions, relaxation traces, mesh and mode data, paired intervals and hashes. The <code>source_data</code> directory contains the figure inputs.

| File | SHA-256 |
| --- | --- |
| Fixed local dataset | {x['provenance']['input_sha256']['alexandria_blind240_dataset.json']} |
| Fast archive | {x['provenance']['input_sha256']['alexandria_blind240_epw_results.json']} |
| Geometry-only export | {x['provenance']['structure_only_sha256']} |
| Beta checkpoint | {x['provenance']['checkpoint_sha256']} |
| EqV3 backbone | 1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b |
| EDEN readout | f125b1452e740f4556c62f7d7af8a4e7afeb10d25e88c51b6a7ffcd4298d80ab |
| Audited wannier_epw.py | 753e660df193cc38b9f87836145580fac0a3fc51b1c2539c2c479d22d48fa876 |
"""
Path('codex_converged_blind240_report.md').write_bytes(body.encode())

