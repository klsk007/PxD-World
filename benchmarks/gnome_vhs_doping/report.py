"""Render the scientific report from the verified JSON. All figure values live alongside it."""
import csv
from pathlib import Path
from summarize import get,TC,WIDTHS,digest

def triplet(rows,key,nd=3):
    return " / ".join(f"{r[key]:.{nd}f}" for r in rows)

def write(data):
    refs=data["parents"]
    cases=data["ordered"]
    hits=sorted((k for k,r in cases.items() if r["dense_epc"]),key=lambda k:-cases[k]["dense_epc"]["results"][1][TC])
    primary=data["leaders"][1]
    top=primary["ordered"]
    assert top==hits[0]
    rec=cases[top]
    counts=data["counts"]
    li,na=[v["parent"]["results"][1] for v in refs.values()]
    best=rec["dense_epc"]["results"][1]
    lines=[]
    def add(*paragraphs):
        lines.extend([*paragraphs,""])
    def table(headers,rows):
        def pipe(row):
            return "| "+" | ".join(map(str,row))+" |"
        add(pipe(headers),pipe(["---"]*len(headers)),*(pipe(row) for row in rows))
    add("# Electron doping of LiZrH₆Ru and NaZrH₆Ru at 0 GPa")
    add(f"**{top} leads the ordered screen at {best[TC]:.2f} K.** At the parent benchmark width of 20 mRy and μ* = 0.10, this is {best[TC]-li[TC]:+.2f} K relative to LiZrH₆Ru ({li[TC]:.2f} K) and {best[TC]-na[TC]:+.2f} K relative to NaZrH₆Ru ({na[TC]:.2f} K). The ordered winner gives λ = {best['lambda_epc']:.4f} and ωlog = {best['omega_log_K']:.2f} K. Its 15 / 20 / 25 mRy results are **{triplet(rec['dense_epc']['results'],TC,2)} K**.")
    add(f"Of eight ordered structures, **{counts['stable']}** pass the final phonon test. Of these, **{counts['stable_magnetic']}** have sizable spin polarization and **{counts['epc']}** qualify for the nonmagnetic EPC calculation. A missing Tc means the candidate failed a physics check. The nominal pressure is the target of the frozen OMat24 relaxation. The QE residual pressure of {top} is {rec['qe']['pressure_GPa']:+.3f} GPa at that geometry.")
    add("The ranking depends on smearing. " + " ".join(f"At {entry['sigma_mRy']} mRy, {entry['ordered']} leads at {entry['ordered_Tc_K']:.2f} K." for entry in data["leaders"]) + " Only the 15 mRy maximum exceeds 50 K on the finest q meshes.")
    add("**The proposed +0.48 eV target is outside the rigid-band sweep.** Both curves attain their maximum at +1.0 e/f.u. in the specified interval. The calculations establish an endpoint maximum only. Chemical substitution changes the bands, bonding, force constants and electron–phonon vertices, so nominal charge alone does not predict the outcome.")
    add("[Machine-readable results](summary.json) · [All 66 rigid-band samples](rigid_band.csv) · [Relaxed CIFs](doped_cifs/) · [Checksums](SHA256SUMS)")
    add("![Rigid-band Tc, Fermi shifts, spectra and ordered-material audit](vhs_doping_summary.png)")
    add("**Figure 1. Electron addition and ordered substitution.** (a) Lines give Allen–Dynes Tc at 20 mRy for the Li (blue) and Na (green) parents. Small dots show the prescribed samples and shaded bands span all three widths. Larger symbols identify eligible ordered crystals in (c,d), with vertical bars for the width range. (b) Both-spin charge count versus chemical-potential shift from each neutral 20 mRy level. The shaded region spans the EPC sweep. The dashed line and labels locate the proposed +0.48 eV target. Only the charge count extends past +1. (c) The dashed blue line shows undoped LiZrH₆Ru. Solid lines show the ordered metals. A 0.1 meV histogram and Gaussian with 2 meV standard deviation smooth the spectra for display. All moments use the original sticks. (d) Minimum signed non-translational phonon energy on 12³, total and H-projected DOS at the neutral NM Fermi level, absolute magnetization and spin-polarized minus NM energy. Extensive quantities are per parent formula unit. Soft indicates a phonon failure, FM a lower-energy polarized solution. Dashes mean no equilibrium DFT. A joint label marks failure of both checks.")
    add("## Rigid-band charge and coupling")
    add("For each Gaussian width, the root of the integrated occupation sum gives the chemical potential at N₀ + Δnₑ. Both Fermi-surface factors and the single-spin DOS denominator are recomputed at that level. All reported N(EF) values below include both spins. The two band sums in the original complex Cartesian Gram matrices had already been performed at neutral filling. We rebuilt the state-resolved vertices once per parent with the original QE saves, modes and v2.2 decoder. This required no new parent DFT. The [rigid-band method and archive](rigid/README.md) describe the reconstruction and optimizer.")
    peakrows=[]
    samples=[]
    for name,entry in refs.items():
        r=entry["rigid"]
        for peak in r["optimum_continuous"]:
            peakrows.append([name,peak["sigma_mRy"],f"{peak['delta_ne']:.3f}",f"{peak['shift_eV']:.6f}",f"{peak['dos_total_eV']:.4f}",f"{peak['lambda_epc']:.5f}",f"{peak['omega_log_K']:.3f}",f"{peak[TC]:.5f}"])
        for item in r["rows"]:
            samples.append([name,*[item[k] for k in ("sigma_mRy","delta_ne","gaussian_fermi_eV","shift_eV","dos_total_eV","lambda_epc","omega_log_K",TC,"charge_residual_e")]])
    with open("rigid_band.csv","w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["parent","sigma_mRy","delta_ne_per_fu","mu_eV","mu_minus_neutral_eV","DOS_both_spins_per_eV_fu","lambda","omega_log_K","Tc_K","charge_residual_e"])
        w.writerows(samples)
    table(["Parent","mRy","Best Δnₑ","Δμ (eV)","N(EF)","λ","ωlog (K)","Tc (K)"],peakrows)
    add("The optimizer checked both boundaries and bracketed stationary points of Tc versus chemical potential. A separate bounded maximization on every adjacent pair of samples reproduced the six maxima. The maximum neutral Tc difference from the parent archive was {:.2e} K. The largest charge residual was {:.2e} e/f.u.".format(max(v["rigid"]["validation"]["parent_tc_abs_max_K"] for v in refs.values()),max(v["rigid"]["validation"]["charge_residual_abs_max_e"] for v in refs.values())))
    add("The [transition audit](rigid/transition_audit.json) checks momentum conservation and complete coverage of every retained ordered state pair. Reprojection of all archived vertices reproduces the three pair kernels. The compact archive suffices for the sweep. To recheck the raw data locally, run `python -B vertices.py`, `python -B check_vertices.py` and `python -B raw_archive.py`.")
    sampled=[]
    for i in range(11):
        row=[f"{i/10:.1f}"]
        for v in refs.values():
            z=next(r for r in v["rigid"]["rows"] if r["sigma_mRy"]==20 and abs(r["delta_ne"]-i/10)<1e-8)
            row+=[f"{z['shift_eV']:.4f}",f"{z['dos_total_eV']:.3f}",f"{z[TC]:.3f}"]
        sampled.append(row)
    add("### The 20 mRy sweep")
    table(["Δnₑ","Li Δμ (eV)","Li DOS","Li Tc (K)","Na Δμ (eV)","Na DOS","Na Tc (K)"],sampled)
    add("### Where is the proposed feature?")
    diagnostics=[]
    for name,v in refs.items():
        ref=v["reference_DOS"]
        mx=ref["max_0p35_to_0p65"]
        nr=ref["nearest_to_0p48"]
        diagnostics.append([name,f"{nr['energy_eV']:+.4f}",f"{nr['dos']:.2f}",f"{mx['energy_eV']:+.4f}",f"{mx['dos']:.2f}",f"{v['rigid']['target_0p48'][1]['delta_ne']:.5f}",f"{ref['delta_ne_to_0p48_trapezoid']:.5f}"])
    table(["Parent","Nearest E (eV)","DOS","Local max E (eV)","DOS","Δn to +0.48, SCF","Δn to +0.48, DOS curve"],diagnostics)
    add("The original 15 mRy DOS traces use 16³ for Li and 12³ for Na. Energies refer to the parent QE Fermi levels. We searched +0.35 to +0.65 eV and integrated the piecewise-linear DOS up to exactly +0.48 eV. The independent SCF column uses 6³ bands at 20 mRy. The feature is predominantly Zr d, with Ru d and H s weight. A DOS peak alone does not establish a band saddle point. We did not extrapolate EPC to the much larger required charge.")
    add("## Ordered substitutions")
    add("Each full substitution replaces the single alkali site or Zr site. Each half substitution replaces the corresponding site in the first copy of a 2×1×1 primitive repeat. Mg and Ca derive from the Li and Na parents respectively. No background charge was added. One f.u. always denotes nine sites. All 18-atom totals are divided by two for per-f.u. reporting.")
    add("### Relaxation and harmonic stability")
    arows=[]
    for name,r in cases.items():
        a=r["relaxation_and_phonons"]
        q=r["larger_ifc_check"] or r["sampling_check"]
        coarse=(r["larger_ifc"] or a)["commensurate_min_meV"]
        arows.append([name,r["nominal_e_per_fu"],a["relaxed_spacegroup_0p01A"],f"{a['fmax_eV_A']:.6f}",f"{a['pressure_GPa']:+.4f}",
                      f"{coarse:+.3f}",f"{q['meshes']['6x6x6']['min_nontranslation_meV']:+.3f}",
                      f"{r['limiting_mesh']['min_nontranslation_meV']:+.3f}","Pass" if r["dynamically_stable"] else "Soft"])
    table(["Crystal","e/f.u.","Symmetry","Fmax (eV/Å)","ML P (GPa)","Direct (meV)","6³ (meV)","12³ (meV)","Final"],arows)
    add("Frozen EquiformerV3 OMat24 gradients and stress drive unconstrained BFGS with a variable cell at 0 GPa. The optimizer targets 0.006 eV/Å and both the atomic and cell-filter maxima must be below 0.008 eV/Å. Reported space groups use a 0.01 Å tolerance. Harmonic force constants use paired ±0.01 Å model displacements. The direct column covers commensurate q points of the 2×2×2 cell. The finer grids use shortest-image Fourier interpolation with the three rigid translations projected out at Γ. The final criterion is a signed minimum ≥ −0.5 meV on the 12³ mesh, which contains all points of the smaller tests.")
    add("For 18-atom structures the first pass used 1×2×2 cells spanning at least 9 Å along each lattice vector. We repeated the force calculations with 2×2×2 cells to check the interaction range along the ordering direction. We use the larger force constants consistently for the final decision and EPC. The comparison below holds the 12³ sampling fixed.")
    table(["Ordered crystal","1×2×2 minimum (meV)","2×2×2 minimum (meV)"],
          [[n,f"{r['sampling_check']['meshes']['12x12x12']['min_nontranslation_meV']:+.4f}",f"{r['limiting_mesh']['min_nontranslation_meV']:+.4f}"] for n,r in cases.items() if r["larger_ifc"]])
    add("**NaCaZr₂H₁₂Ru₂ is sensitive to supercell length.** The longer cell explicitly samples the zone boundary along the ordering direction and removes the shorter cell’s instability. We flag this prediction as provisional. LiNbH₆Ru passed the initial 6³ screen but failed at 12³ after its equilibrium calculations had started. A soft harmonic branch warrants investigation of structural distortion. It cannot by itself establish a charge-density wave.")
    add("### Electronic and magnetic checks")
    rows=[]
    for name,r in cases.items():
        b=r["qe"]
        if not b:
            continue
        s=b["spin"]
        rows.append([name,f"{b['N_EF_states_eV_fu']:.4f}",f"{b['H_PDOS_EF_states_eV_fu']:.4f}",f"{b['pressure_GPa']:+.4f}",f"{b['fmax_eV_A']:.4f}",
                     f"{s['total_magnetization_muB_fu']:+.6f}",f"{s['absolute_magnetization_muB_fu']:.6f}",
                     f"{s['delta_E_meV_fu']:+.5f}",s["classification"]])
    table(["Crystal","N(EF)","H 1s","QE P (GPa)","QE Fmax (eV/Å)","Mtot","Mabs","ΔE (meV/f.u.)","Spin"],rows)
    add("Every audited crystal is metallic on the sampled k grid. The DOS columns are states/eV/f.u. for both spins at 20 mRy, including Löwdin H 1s projections from projwfc.x on the same wavefunctions. Magnetizations are μB/f.u. The energy difference is the converged spin-polarized minus nonmagnetic QE total energy including the smearing contribution. The FM-seeded runs use nspin = 2 and initial polarization 0.10 on every Zr, Nb and Ru species. The input files, SCF outputs, XML records and projected band arrays are in [qe/](qe/).")
    add("For screening we call an absolute moment below 0.01 μB/f.u. nonmagnetic and 0.01 to below 0.10 weak. Larger values exclude the candidate. All sizable moments here lower the energy, consistent with an itinerant magnetic instability. The tiny residual moments with sub-meV positive energy differences give no evidence for energy-lowering FM. The test is limited to one collinear seed at 20 mRy. It does not exclude other magnetic orders or establish a Stoner parameter, and the undoped parents were not spin-tested in this study.")
    add("### Did chemical substitution put the Fermi level on a peak?")
    feats=data["dos_features"]["materials"]
    feature_rows=[]
    for n,item in feats.items():
        m=item["maxima_by_distance"][0]
        d=m["projected_eV_fu"]
        feature_rows.append([n,f"{item['at_ef']['total_eV_fu']:.3f}",f"{m['offset_eV']:+.4f}",f"{m['total_eV_fu']:.3f}",
            f"{d.get('Zr_d',0)+d.get('Nb_d',0):.3f}" if d else "—",f"{d['Ru_d']:.3f}" if d else "—",f"{d['H_s']:.3f}" if d else "—"])
    table(["NM crystal","N(EF)","Nearest peak ΔE (eV)","Peak DOS","Zr/Nb d","Ru d","H s"],feature_rows)
    add("**Every audited equilibrium DOS is rising at EF.** The maxima remain above it. We located positive-to-negative crossings of the analytic DOS derivative from −0.5 to +1.0 eV relative to each crystal’s own neutral NM level, with 20 mRy broadening and matched mesh density. The final three columns are per-f.u. orbital projections at the peak. The parent projections on this precise mesh were unavailable. The denser parent traces above use a different width. These are local DOS features without a claim of identical band character or topology across compounds.")
    add("![Bands near EF with orbital weights and total and projected DOS](equilibrium_bands.png)")
    panel_names=", ".join(f"({chr(97+i)}) {r[0]}" for i,r in enumerate(rows))
    add(f"**Figure 2. Electronic states near the nonmagnetic Fermi energy.** {panel_names}. Points show actual eigenvalues sampled on the SCF mesh. H 1s weight increases the marker area. Thin lines connect energies of the same sorted index for readability. In reciprocal cell coordinates, Γ = (0,0,0), A = (0,½,½), B = (0,½,0), and D = (½,½,½) or (1,½,½) for the doubled cell. The dashed horizontal line marks EF. Blue, orange and green curves are total, H 1s and summed Zr/Nb d DOS in states/eV/f.u. This sparse path uses no extra band or NSCF calculation. Full near-EF ranges and spin-resolved crossings are in the JSON.")
    add("## Zero-probe EPC")
    add("Values in triples follow **15 / 20 / 25 mRy**. The first two rows are the archived undoped references. We use the full Allen–Dynes expression including f₁ and f₂ throughout.")
    combined={k:v["parent"] for k,v in refs.items()}
    combined.update({n:cases[n]["dense_epc"] for n in hits})
    table(["Material","λ","ωlog (K)","Tc (K)"],[[n,triplet(v["results"],"lambda_epc",4),triplet(v["results"],"omega_log_K",2),triplet(v["results"],TC,3)] for n,v in combined.items()])
    table(["Ordered crystal","ΔTc vs Li (K)","ΔTc vs Na (K)","ΔTc vs rigid band (K)"],
          [[n,*[f"{v[1]:+.3f}" for v in cases[n]["delta_Tc_K"].values()]] for n in hits])
    add("Differences use the 20 mRy predictions. The rigid reference uses the corresponding parent and nominal added charge. Chemistry can change both λ and ωlog. A higher DOS alone does not guarantee a higher transition temperature.")
    add("NaCaZr₂H₁₂Ru₂ illustrates this distinction. At 20 mRy its λ increases relative to the Na parent, but the decrease in ωlog more than offsets the gain. Its ordered prediction falls below both the Na parent and the rigid +0.5 estimate.")
    add("### Sensitivity to q sampling and soft modes")
    qrows=[]
    for n,rec2 in combined.items():
        audit=data["spectral_checks"][n]["moments"][1]
        assert rec2["spectra_sha256"]==data["spectral_checks"][n]["spectra_sha256"]
        meshes=["2x2x2","3x3x3","6x6x6"] if rec2["nk"]==216 else ["1x2x2","3x3x3","3x6x6"]
        sub=[audit["subsets"][label] for label in meshes]
        bands=audit["lambda_by_energy"]
        qrows.append([n,triplet(sub,"lambda_epc"),triplet(sub,TC,2),f"{100*bands[0]['fraction']:.2f}%",f"{100*sum(v['fraction'] for v in bands[:2]):.2f}%",f"{audit['exclude_below_5meV'][TC]:.2f}"])
    table(["Material","Nested λ","Nested Tc (K)","λ below 5 meV","λ below 10 meV","Tc if ≥5 meV (K)"],qrows)
    add("At 20 mRy the q subsets are 2³ / 3³ / 6³ for nine sites and 1×2×2 / 3³ / 3×6×6 for eighteen sites. All subsets use the same full electronic mesh for each material and renormalized q weights. Only the last grid gives the main prediction. The ≥5 meV column is a diagnostic that removes low-energy sticks and recomputes all moments. [spectral_checks.json](spectral_checks.json) also contains the 10 meV test, frequency bins and every nested moment at every width. Neither the smearings nor the subsets are statistical error bars or a full k-mesh convergence study.")
    mg=cases["MgZrH6Ru"]["dense_epc"]["results"][1]
    bin5=lambda n:data["spectral_checks"][n]["moments"][1]["lambda_by_energy"][1]["lambda_epc"]
    add(f"For MgZrH₆Ru, λ rises from {li['lambda_epc']:.4f} in LiZrH₆Ru to {mg['lambda_epc']:.4f} while ωlog falls from {li['omega_log_K']:.2f} to {mg['omega_log_K']:.2f} K. The 5–10 meV interval contributes {bin5('MgZrH6Ru'):.4f} to λ versus {bin5('LiZrH6Ru'):.4f} in the Li parent. At this coupling the Allen–Dynes factors matter. They are {mg['f1']:.4f} and {mg['f2']:.4f}, compared with a base McMillan-type estimate of {mg['tc_mcmillan_K']:.2f} K before multiplying by both factors. The mesh sensitivity warrants caution around a 50 K threshold.")
    sens=data["ifc_sensitivity"]
    add(f"**Ordered Li/Mg.** Holding the electronic Gram matrices fixed and using the shorter 1×2×2 phonon cell instead gives {sens['short_IFC'][1][TC]:.2f} K at 20 mRy, a change of {sens['delta_Tc_short_minus_main_K'][1]:+.2f} K. This separates a force-constant test from the electronic integration. The Na/Ca short-cell phonons fail the stability threshold and are excluded from this test.")
    add("## Computation and reproducibility")
    add(f"**Budget.** The new QE work comprises {counts['audited']} equilibrium NM SCFs, {counts['audited']} separate spin checks and {counts['audited']} NM projections. There were zero DFT relaxations or phonon force calls, displaced DFT probes, NSCF runs, DFPT runs and Wannier90 runs. All GPU and MPI calculations ran under jsub on hpclogin compute nodes. No job walltime or wrapper timeout was set.")
    add("**Electronic structure.** Scalar-relativistic PseudoDojo PBE norm-conserving pseudopotentials, 96 / 384 Ry wavefunction and density cutoffs, Gaussian smearing of 20 mRy, SCF convergence threshold 10⁻¹⁰ Ry and 200 electronic iterations maximum. The full unshifted meshes are 6×6×6 for one formula unit and 3×6×6 for two. The QE residual forces and pressures quantify the mismatch at the ML geometries. The force threshold applies only to the ML relaxations.")
    add("**EPC.** PxD-World v2.2 uses the converged variational density arm and the analytical decoder. Only the NM equilibrium wavefunctions enter the vertices. Paired ±0.01 Å model perturbations use 72-site response cells, 2×2×2 or 1×2×2 respectively. The independent harmonic calculation uses the larger range described above. Real-space folding and the nonlocal projector correction follow the parent engine. We retain modes above 0.1 meV and remove rigid translations at Γ. The electronic state window spans five Gaussian widths. Weighted sticks satisfy λ = 2 Σ wᵢ/ωᵢ. The logarithmic and RMS moments use the same normalized 2wᵢ/ωᵢ weights. The calculation is a model-based harmonic estimate without a self-consistent treatment of pairing, anharmonicity or competing phases.")
    times=[]
    for n,v in refs.items():
        r=v["rigid"]
        times.append([n,"—","—","—","—","—",f"{r['timings_s']['total_this_invocation']:.1f}"])
    for name,r in cases.items():
        a=r["relaxation_and_phonons"]
        b=r["qe"]
        t=b["mpi_timings_s"] if b else {}
        c=r["dense_epc"]
        times.append([name,f"{a['elapsed_s']:.1f}",f"{r['larger_ifc']['timings_s']['total']:.1f}" if r["larger_ifc"] else "—",
                      *(f"{t[k]:.1f}" if t else "—" for k in ["nm","spin","proj"]),f"{c['timings_s']['total']:.1f}" if c else "—"])
    table(["Case","Initial A","Long IFC","NM","Spin","PDOS","EPC or rigid"],times)
    add("Times are seconds per job or component, excluding queue waits. Initial A excludes model initialization. Long IFC includes initialization for the separate 144-site calculation. Spin and NM times are measured around MPI launches. Individual logs in [summary.json](summary.json) carry job IDs, timings, source paths, input hashes and spectral checks. The checkpoint SHA-256 is `"+data["method"]["checkpoint_sha256"]+"`.")
    add("**Scope.** These results support further investigation of the ordered phases. Neither thermodynamic stability, synthetic accessibility, ambient-pressure superconductivity in experiment nor a global optimum over composition was established. This survey samples one ordering per half substitution, one ferromagnetic starting configuration and finite electronic and phonon grids. The residual stresses, finite real-space range, magnetic order and quantum nuclear effects are important uncertainties for validation.")
    add("### Saved evidence and replay")
    add("- [Original charge diagnostics](parents/reference.json), [rigid kernels and methods](rigid/README.md), [ordered input provenance](manifest.json), [UPF sources](pseudo.json).",
        "- [Initial GPU outputs](gpu/), [larger harmonic cells](ifc_222/), [6³ and 12³ checks](q_check.json), [longer IFC checks](q_check_222.json) and [ordered modes for EPC](selected/).",
        "- [QE logs and bands](qe/), [spin-resolved analysis](spin_analysis.json), [EPC spectra and tensors](dense/) and [plotted data](source_data/vhs_doping_summary/). The source arrays for Figure 2 are the individual qe/*/bands.npz files.",
        "- Raw k-resolved matrix elements are in `rigid/<id>/vertices/`. All new equilibrium QE saves and the two parent perturbation potentials are mirrored in `raw_cache/`. These large files are excluded from Git. The remote originals are under `"+data["remote_root"]+"/` on hpclogin. [Remote save checksums](qe_save.sha256) cover all 972 NM wavefunction files and supporting data. The pre-existing parent QE saves remain in the sibling gnome_supercond_screen directory on the cluster. [Raw archive inventory](raw_archive.json) and [vertex hashes](rigid/vertices.json) record the local copies.")
    add("From this benchmark directory the audit can be repeated in PowerShell with the project dependencies. The checks below use existing results and launch no formal calculations. The parent inputs and repository source must be available at their original relative paths.")
    add("```powershell",
        "$env:PYTHONPATH='../../src;../../scripts'",
        "$env:OPENBLAS_NUM_THREADS='1'",
        "python -B validate.py",
        "python -B summarize.py",
        "python -B bands.py",
        "python -B plot.py",
        "python -B report.py",
        "```")
    add("The command `python -B validate.py --check` checks the original SHA256SUMS. Reproducing the analysis can change timestamps and floating-point rounding. Verify the downloaded files before regenerating anything.")
    add("For a fresh HPC calculation, use a separate output tree and the same sibling v22 and parent directories. Start the eight relaxations with `bash submit_A.sh`. Submit `longer_ifc.py FORMULA` through gpu.sh on the four doubled geometries, then check 12³ using `check_q.py` and `check_q.py --longer`. The parallel variant starts from the same converged trajectory while short-range phonons run. The initial QE jobs used qe_scf_initial.py, preserved with its original hash. The later driver also accepts the larger IFC gate. Invoke `bash qe_run.sh submit FORMULA` only after the stability decision. Use `select_modes.py FORMULA` on each eligible doubled cell and transfer its selected directory before `bash submit_C.sh FORMULA INDEX`. The actual submission records, collection scripts and raw output checksums are included.")
    Path("README.md").write_bytes(("\n".join(lines)+"\n").encode("utf8"))

if __name__=="__main__":
    write(get("summary.json"))
