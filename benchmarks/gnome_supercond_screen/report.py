"""Generate the reader-facing report from the validated summary."""
import json
from pathlib import Path

D=json.loads(Path("summary.json").read_text())
C,A=D["counts"],D["audit"]
G,Q,E=D["gpu"],D["qe"],D["dense"]
R={r["id"]:r for r in D["ranked"]}
hits=sorted(E,key=lambda i:-E[i]["results"][1]["tc_allen_dynes_K"])
def fmt(i):
    return R[i]["formula"]
def values(i,k):
    return [r[k] for r in E[i]["results"]]
def triple(i,k,digits=3):
    return " / ".join(f"{v:.{digits}f}" for v in values(i,k))
def line(x=""):
    lines.append(x)
lines=[]
winner=hits[0]
w=E[winner]["results"][1]
best=max(hits,key=lambda i:min(values(i,"tc_allen_dynes_K")))
W=D["timings"]["material_spans"]
line(f"""# GNoME superconductivity screen at 0 GPa

**{fmt(winner)}** ({winner}) leads at 20 mRy. The model gives λ = {w['lambda_epc']:.4f}, ωlog = {w['omega_log_K']:.2f} K and Allen–Dynes Tc = **{w['tc_allen_dynes_K']:.2f} K** for μ* = 0.10. Its 15 / 20 / 25 mRy predictions are {triple(winner,'tc_allen_dynes_K',2)} K. The highest minimum across the three widths is {min(values(best,'tc_allen_dynes_K')):.2f} K for {fmt(best)}.

Of {len(hits)} metals, **{C['tc_gt_10K_20mRy']} exceed 10 K** and **{C['tc_gt_30K_20mRy']} exceed 30 K** at 20 mRy. The corresponding counts across **all three widths** are {C['tc_gt_10K_all_widths']} and {C['tc_gt_30K_all_widths']}. These are finite-mesh predictions for OMat24 geometries. Experimental superconductivity, synthesizability and novelty remain unverified.

**New DFT budget** — {C['equilibrium_scf']} converged equilibrium QE calculations, one per shortlisted structure. This run used zero DFT calls for relaxation, force constants or fast scoring, zero displaced DFT probes, zero NSCF calculations, zero DFPT and zero Wannier90 runs. The starting catalog contains published DFT data.

![Funnel, fast score comparison, spectra and predicted Tc](gnome_screening_summary.png)

**Figure.** (a) Candidate counts after each selection, with bar lengths proportional to log₁₀(1 + count). Blue shows catalog cuts and green the final selection and calculations. (b) Optical score times both-spin DOS versus λ at 20 mRy. (c) Eliashberg spectra of the three highest Tc predictions at 20 mRy. Curves use 0.1 meV bins and Gaussian smoothing with 2 meV standard deviation for display only. (d) Bars and table show 20 mRy predictions, with whiskers spanning 15, 20 and 25 mRy. Green, orange and purple identify the first three materials in (b)–(d). Blue identifies the rest. Whiskers show numerical sensitivity.

## Dense-q results

Rows are sorted by 20 mRy Tc. Within each cell values follow **15 / 20 / 25 mRy**. All integrations use μ* = 0.10 and the Allen–Dynes shape and strong-coupling factors.

| Material | GNoME ID | λ | ωlog (K) | Tc (K) |
|---|---|---|---|---|""")
for i in hits:
    line(f"| {fmt(i)} | {i} | {triple(i,'lambda_epc',4)} | {triple(i,'omega_log_K',2)} | **{triple(i,'tc_allen_dynes_K',3)}** |")
line("""
### Sensitivity to low modes and q sampling

Each entry below uses 20 mRy. The three λ estimates restrict the same vertex and phonons to nested q grids. They share the same electronic mesh. The last columns show the fraction of λ from energies below 5 meV and the largest single q contribution divided by λ.

| Material | Min nontranslation (meV) | λ on 2³ / 3³ / 6³ | Below 5 meV | Largest q |
|---|---:|---|---:|---:|""")
for i in hits:
    r=E[i]["results"][1]
    nested=" / ".join(f"{r['nested_lambda'][k]:.3f}" for k in ("2x2x2","3x3x3","6x6x6"))
    line(f"| {fmt(i)} | {G[i]['min_nontranslation_meV']:.3f} | {nested} | {r['lambda_below_5meV']/r['lambda_epc']:.2%} | {r['max_single_q_contribution']/r['lambda_epc']:.2%} |")
line(f"""
The count of omitted nontranslational modes in the dense sums is {A['omitted_nontranslations']}. The last computed electronic band entered the five-width window for {len(A['upper_band_window'])} materials. The largest absolute QE pressure on a metallic OMat24 geometry is {A['max_abs_metal_QE_pressure_GPa']:.4f} GPa and the largest QE force is {A['max_metal_QE_force_eV_A']:.5f} eV/Å. The target of zero pressure applies to the model relaxation. Residual DFT stresses and forces can change soft branches and rankings.

## Where the candidates came from

Google DeepMind expanded the [GNoME release](https://github.com/google-deepmind/materials_discovery) to include near-hull entries. Its [field definitions and version history](https://github.com/google-deepmind/materials_discovery/blob/main/DATASET.md) distinguish the reference-hull energy from the combined-hull distance.

| Cumulative selection | Count |
|---|---:|""")
for label,k in [
    ("Official CSV rows","catalog"),("Decomposition Energy Per Atom ≤ 0.025 eV/atom","decomp_le_25_meV"),
    ("Only the requested element list","whitelist"),("B + C + N + H fraction ≥ 0.45","light_fraction_ge_045"),
    ("At most 10 sites","sites_le_10"),("Space group number ≥ 75","sg_ge_75"),
    ("Cubic, tetragonal or hexagonal","target_systems"),("All elements covered by verified UPFs","upfs"),
    ("Distinct reduced formula and space-group number","formula_sg_unique"),
    ("Official CIF verified and submitted","verified_cifs"),("Converged OMat24 cell and positions","relaxed"),
    ("Stable at eight commensurate q points","commensurate_stable"),("Stable also on 6³ and scored","fast_ranked"),
    ("Top-ranked equilibrium SCFs","equilibrium_scf"),("Metallic on sampled mesh","metallic"),("Dense EPC","dense_evaluated")]:
    line(f"| {label} | {C[k]:,} |")
line(f"""
The ≤25 meV cut retains {A['decomp_positive_selected']} selected entries with a positive reference-hull energy. The largest selected combined-hull distance is {1000*A['max_all_hull_eV_atom']:.3f} meV/atom. The element list is a chemical proxy for low magnetic risk. No spin-state search was performed. The prototype key uses the space group within each reduced formula. Catalog symmetry is an input criterion. Relaxation allowed symmetry lowering.

The [summary CSV]({D['source']['stable_materials_summary.csv']['url']}) and [CIF ZIP]({D['source']['by_id.zip']['url']}) are stored under `raw/`. Local Windows TLS validation failed, so the public downloads used a certificate override. Both byte counts and MD5 values matched a second HTTPS metadata check from the cluster with normal certificate verification. Extracted CIFs preserve original bytes. Site counts, composition and volume were checked against metadata. The cluster verified SHA-256 for all inputs. The {A['species_files']} scalar-relativistic [PseudoDojo PBE NC standard files](https://github.com/PseudoDojo/ONCVPSP-PBE-SR/tree/823b18f7701b6303e0e69114eaa645173f706600) were staged in `pseudo/` after Git blob and UPF header checks.

## How the fast screen works

1. Frozen EquiformerV3 OMat24 forces and stresses drive unconstrained variable-cell BFGS at 0 GPa with a 0.008 eV/Å target. The largest final atomic force was {A['max_relaxed_force_eV_A']:.7f} eV/Å. The largest absolute residual pressure was {A['max_abs_relaxed_pressure_GPa']:.4f} GPa.
2. Phonopy central differences of ±0.01 Å on 2×2×2 supercells used {C['model_force_displacements']:,} force evaluations over the unique structures. Force drift removal, symmetrization and translation projection precede Wigner–Seitz Fourier interpolation. Only the three rigid Γ translations are excluded. A minimum below −0.5 meV rejects the candidate. The direct grid rejected {C['commensurate_unstable']} and interpolation rejected {C['additional_interpolation_rejections']} more. The smallest retained frequency was {A['min_accepted_nontranslation_meV']:.4f} meV.
3. The paired v2.2 checkpoint with zero trainable decoder parameters evaluates the model's electronic relaxation form at Γ. Each mass-weighted polarization gives a dimensionless ratio e†M⁻¹ᐟ²CᵀH⁻¹CM⁻¹ᐟ²e / ω² in consistent units. The fast raw score multiplies the arithmetic mean over positive optical modes by their geometric mean energy in meV. This Γ descriptor is a heuristic. It has no direct calibration to λ.
4. The prespecified composite multiplies the raw score by (0.2 eV / gap)² only for catalog gaps above 0.2 eV. Smaller and missing gaps retain weight one. The catalog had {A['catalog_gaps_missing']} missing gaps in the selected set. The score uses no new electronic calculation. The table preserves the raw score, gap weight and final score. All {C['equilibrium_scf']} shortlisted structures contain H, which limits extrapolation to other material classes.

## Single-SCF metallicity audit

Quantum ESPRESSO {next(iter(Q.values()))['qe_version']} used 96/384 Ry, Gaussian 20 mRy occupations, a 10⁻¹⁰ Ry electronic threshold and an unshifted full 6³ k mesh with symmetry reduction disabled. A pass requires zero sampled gap, a band straddling the QE Fermi level and positive DOS. Even fillings use the indirect gap between the last filled and first empty bands, clipped at zero. Odd electron counts imply partial filling under spin degeneracy. Positive sampled gaps reject materials regardless of DOS tails. DOS here is a finite-mesh estimate in **states/eV per simulated cell, both spins**, at the charge-neutral Gaussian chemical potential. Values below are rounded. Full floating-point results at all widths are in `summary.json`.

| Fast rank | Material | GNoME ID | Gap (eV) | N(EF), 20 mRy | QE P (GPa) | Decision |
|---:|---|---|---:|---:|---:|---|""")
for i in list(R)[:len(Q)]:
    q=Q[i]
    line(f"| {R[i]['rank']} | {fmt(i)} | {i} | {q['band_gap_eV']:.6f} | {q['N_EF_states_eV_cell']:.9g} | {q['pressure_GPa']:.4f} | {'Metal' if q['metallic'] else 'Gapped'} |")
line("""
## Cross-material comparison

Each smearing uses the corresponding both-spin N(EF) and one observation per evaluated metal. The primary predictor is the composite fast score × N(EF). The last two columns drop the frequency prefactor and use the optical mean ratio × N(EF).

| mRy | n | ρ with λ | ρ with Tc | Ratio ρ with λ | Ratio ρ with Tc |
|---:|---:|---:|---:|---:|---:|""")
for s,r in D["correlations_by_mRy"].items():
    p=r["spearman"]
    line(f"| {s} | {r['n']} | {p['fast_x_DOS']['lambda_epc']:.5f} | {p['fast_x_DOS']['tc_K']:.5f} | {p['ratio_x_DOS']['lambda_epc']:.5f} | {p['ratio_x_DOS']['tc_K']:.5f} |")
loo=D["correlations_by_mRy"]["20"]["leave_one_out_range"]
line(f"""
At 20 mRy, leaving one material out gives ρ ranges of {loo['lambda_epc'][0]:.3f} to {loo['lambda_epc'][1]:.3f} for λ and {loo['tc_K'][0]:.3f} to {loo['tc_K'][1]:.3f} for Tc. With only {len(hits)} metals selected by fast rank, these are descriptive associations. There is no independent validation set. The product with DOS is a retrospective test because N(EF) first becomes available at the SCF stage.

## Zero-probe calculation and limitations

The saved equilibrium wavefunctions and density feed `src/pxd_epc/realspace_epc.py`. Only v2.2 is evaluated on ±0.01 Å atomic displacements of the 2³ response cell ({C['dense_model_evaluations']} model evaluations). The neutral deformation response is combined with the analytic NC atomic, ionic and core derivatives, the PBE potential response and the analytical two-sided Kleinman–Bylander projector derivatives. The PAW-trained bonding response is transferred approximately to the NC representation. Atom-centered Wigner–Seitz folding gives 216 q points matched to the 216 equilibrium k points. No new bands are generated. Each Gaussian width uses charge neutrality and per-spin DOS in the EPC normalization. Frequencies ≤0.1 meV and Γ translations are omitted from the sums.

The calculation assumes a nonmagnetic harmonic crystal, scalar relativity without explicit spin–orbit coupling and isotropic pairing. The 2³ response range, finite k and q grids, smearing, model force errors, heavy-element relativistic effects and hydrogen anharmonicity can all change Tc. A sampled zero gap cannot establish exact bulk metallicity. A finite mesh cannot exclude all instabilities. The nested-grid check does not establish k-point or supercell convergence. Further evidence would require independent structural, electronic and vibrational validation.

## Audit trail and timings

| Stage | Elapsed span (s) | Sum over retained materials (s) |
|---|---:|---:|
| Relaxation through fast score | {W['gpu']['span_s']:.3f} | {W['gpu']['summed_material_s']:.3f} |
| Equilibrium MPI runs | {W['qe']['span_s']:.3f} | {W['qe']['summed_material_s']:.3f} |
| Dense EPC | {W['dense']['span_s']:.3f} | {W['dense']['summed_material_s']:.3f} |

The span from the first material start through the last numerical export was {W['pipeline_span_s']:.3f} s. Stage spans use first start to last finish, excluding initial queueing and process startup. Individual timings, scheduler timestamps and transfer records are saved separately. Jobs used `jsub` without an added walltime. Two redundant workers stopped during startup before processing a structure. Five overlapping GPU evaluations were kept separate from canonical counts. Their stability decisions agreed and the maximum relative score difference was {max(abs(r['score_relative_change']) for r in D['extra_gpu_evaluations']):.4%}.

The offline checks rebuild IFC spectra, scores, band classifications, DOS, Gram projections and spectral moments. The maximum commensurate frequency discrepancy is {A['commensurate_max_defect_meV']:.3g} meV, the maximum projected linear residual is {A['max_pcg_relative_residual']:.3g}, the maximum folding error is {A['max_fold_error_eV_A']:.3g} eV/Å and the maximum vertex reciprocity error is {A['max_reciprocity_error_A_minus2']:.3g} Å⁻².

- [Summary](summary.json) and [stable ranking](candidates_ranked.csv) join on GNoME MaterialId. Blank QE or EPC fields mean unevaluated. [Top CIFs](top_cifs/) are relaxed OMat24 geometries for the eight metallic candidates.
- `gpu/<id>/` stores the relaxation log, geometry, IFCs, mode data and result. `qe/<id>/` stores SCF input, log, bands, XML and full local equilibrium save files. `qe_save.sha256` covers saved HDF5 files and UPFs. Large local caches are excluded from Git.
- `dense/<id>/spectra.json` holds frequencies, q points, λ per mode and q-weighted α²F stick areas in meV at every width. Summing twice each area divided by energy yields λ. The companion `cartesian.npz` allows reprojection. `result.json` includes timings, checksums and numerical diagnostics.
- The v2.2 checkpoint SHA-256 is `{G[winner]['checkpoint_sha256']}`. The frozen OMat24 backbone SHA-256 is `{G[winner]['backbone_sha256']}`. Both were loaded read-only.

### Reproduce or verify

Run in this benchmark directory. With the repository's `src` and `scripts` on PYTHONPATH, run `python verify_gpu.py`, `python verify_qe.py`, then `python dense_epc.py --verify {' '.join(hits)}`. Rebuild the deliverables with `python summarize.py`, `python plot.py` and `python report.py`. The run used the project environment on hpclogin and the sibling `../v22/epc` code. Remote run directory is `/public/home/xin.chen/running/PxD_EPC/gnome_supercond_screen/`.

For a fresh calculation in a separate run directory, `fetch_dojo.py` and `prepare.py` stage inputs. After checking both input hash lists, submit `bash submit_gpu.sh`. After all shards finish, `python3 rank.py` writes the ranking and prints the QE shortlist. Pass these IDs to `bash qe_run.sh submit` exactly once. After the SCF audits finish, `bash submit_dense.sh` submits the first eight metals in rank order. The supplied collection and archive scripts preserve this run's output layout. The summary also checks the specific archived balancing and transfer logs.

GNoME data © Google LLC, 2023, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original catalog and input CIFs are unchanged. Relaxed geometries and predictions are derived here. See [Merchant et al., Nature 624 (2023)](https://doi.org/10.1038/s41586-023-06735-9).
""")
Path("README.md").write_text("\n".join(lines),encoding="utf-8")
