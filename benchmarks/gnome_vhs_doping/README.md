# Electron doping of LiZrH₆Ru and NaZrH₆Ru at 0 GPa

**MgZrH6Ru leads the ordered screen at 49.04 K.** At the parent benchmark width of 20 mRy and μ* = 0.10, this is +17.34 K relative to LiZrH₆Ru (31.70 K) and +23.84 K relative to NaZrH₆Ru (25.20 K). The ordered winner gives λ = 2.2649 and ωlog = 241.31 K. Its 15 / 20 / 25 mRy results are **47.98 / 49.04 / 49.13 K**.

Of eight ordered structures, **5** pass the final phonon test. Of these, **2** have sizable spin polarization and **3** qualify for the nonmagnetic EPC calculation. A missing Tc means the candidate failed a physics check. The nominal pressure is the target of the frozen OMat24 relaxation. The QE residual pressure of MgZrH6Ru is +0.325 GPa at that geometry.

The ranking depends on smearing. At 15 mRy, LiMgZr2H12Ru2 leads at 51.44 K. At 20 mRy, MgZrH6Ru leads at 49.04 K. At 25 mRy, MgZrH6Ru leads at 49.13 K. Only the 15 mRy maximum exceeds 50 K on the finest q meshes.

**The proposed +0.48 eV target is outside the rigid-band sweep.** Both curves attain their maximum at +1.0 e/f.u. in the specified interval. The calculations establish an endpoint maximum only. Chemical substitution changes the bands, bonding, force constants and electron–phonon vertices, so nominal charge alone does not predict the outcome.

[Machine-readable results](summary.json) · [All 66 rigid-band samples](rigid_band.csv) · [Relaxed CIFs](doped_cifs/) · [Checksums](SHA256SUMS)

![Rigid-band Tc, Fermi shifts, spectra and ordered-material audit](vhs_doping_summary.png)

**Figure 1. Electron addition and ordered substitution.** (a) Lines give Allen–Dynes Tc at 20 mRy for the Li (blue) and Na (green) parents. Small dots show the prescribed samples and shaded bands span all three widths. Larger symbols identify eligible ordered crystals in (c,d), with vertical bars for the width range. (b) Both-spin charge count versus chemical-potential shift from each neutral 20 mRy level. The shaded region spans the EPC sweep. The dashed line and labels locate the proposed +0.48 eV target. Only the charge count extends past +1. (c) The dashed blue line shows undoped LiZrH₆Ru. Solid lines show the ordered metals. A 0.1 meV histogram and Gaussian with 2 meV standard deviation smooth the spectra for display. All moments use the original sticks. (d) Minimum signed non-translational phonon energy on 12³, total and H-projected DOS at the neutral NM Fermi level, absolute magnetization and spin-polarized minus NM energy. Extensive quantities are per parent formula unit. Soft indicates a phonon failure, FM a lower-energy polarized solution. Dashes mean no equilibrium DFT. A joint label marks failure of both checks.

## Rigid-band charge and coupling

For each Gaussian width, the root of the integrated occupation sum gives the chemical potential at N₀ + Δnₑ. Both Fermi-surface factors and the single-spin DOS denominator are recomputed at that level. All reported N(EF) values below include both spins. The two band sums in the original complex Cartesian Gram matrices had already been performed at neutral filling. We rebuilt the state-resolved vertices once per parent with the original QE saves, modes and v2.2 decoder. This required no new parent DFT. The [rigid-band method and archive](rigid/README.md) describe the reconstruction and optimizer.

| Parent | mRy | Best Δnₑ | Δμ (eV) | N(EF) | λ | ωlog (K) | Tc (K) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LiZrH6Ru | 15 | 1.000 | 0.221340 | 5.0200 | 1.50296 | 360.367 | 47.56715 |
| LiZrH6Ru | 20 | 1.000 | 0.233420 | 5.0206 | 1.50392 | 356.360 | 47.07398 |
| LiZrH6Ru | 25 | 1.000 | 0.244994 | 4.8751 | 1.46058 | 352.830 | 45.02986 |
| NaZrH6Ru | 15 | 1.000 | 0.201787 | 5.9050 | 1.59591 | 286.727 | 40.53834 |
| NaZrH6Ru | 20 | 1.000 | 0.209187 | 5.7233 | 1.55234 | 281.386 | 38.55240 |
| NaZrH6Ru | 25 | 1.000 | 0.219466 | 5.4563 | 1.48349 | 277.998 | 36.13294 |

The optimizer checked both boundaries and bracketed stationary points of Tc versus chemical potential. A separate bounded maximization on every adjacent pair of samples reproduced the six maxima. The maximum neutral Tc difference from the parent archive was 9.84e-05 K. The largest charge residual was 2.42e-12 e/f.u.

The [transition audit](rigid/transition_audit.json) checks momentum conservation and complete coverage of every retained ordered state pair. Reprojection of all archived vertices reproduces the three pair kernels. The compact archive suffices for the sweep. To recheck the raw data locally, run `python -B vertices.py`, `python -B check_vertices.py` and `python -B raw_archive.py`.

### The 20 mRy sweep

| Δnₑ | Li Δμ (eV) | Li DOS | Li Tc (K) | Na Δμ (eV) | Na DOS | Na Tc (K) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 0.0000 | 3.438 | 31.702 | 0.0000 | 3.810 | 25.203 |
| 0.1 | 0.0282 | 3.665 | 34.485 | 0.0255 | 4.048 | 27.190 |
| 0.2 | 0.0547 | 3.871 | 36.870 | 0.0495 | 4.273 | 28.988 |
| 0.3 | 0.0799 | 4.058 | 38.908 | 0.0723 | 4.487 | 30.619 |
| 0.4 | 0.1040 | 4.228 | 40.647 | 0.0941 | 4.690 | 32.100 |
| 0.5 | 0.1273 | 4.383 | 42.131 | 0.1150 | 4.883 | 33.445 |
| 0.6 | 0.1497 | 4.527 | 43.404 | 0.1351 | 5.067 | 34.669 |
| 0.7 | 0.1715 | 4.661 | 44.503 | 0.1545 | 5.243 | 35.781 |
| 0.8 | 0.1926 | 4.786 | 45.462 | 0.1733 | 5.411 | 36.794 |
| 0.9 | 0.2133 | 4.906 | 46.310 | 0.1915 | 5.571 | 37.715 |
| 1.0 | 0.2334 | 5.021 | 47.074 | 0.2092 | 5.723 | 38.552 |

### Where is the proposed feature?

| Parent | Nearest E (eV) | DOS | Local max E (eV) | DOS | Δn to +0.48, SCF | Δn to +0.48, DOS curve |
| --- | --- | --- | --- | --- | --- | --- |
| LiZrH6Ru | +0.4847 | 6.29 | +0.5447 | 6.38 | 2.40208 | 2.46595 |
| NaZrH6Ru | +0.4793 | 7.28 | +0.4793 | 7.28 | 2.78653 | 2.86564 |

The original 15 mRy DOS traces use 16³ for Li and 12³ for Na. Energies refer to the parent QE Fermi levels. We searched +0.35 to +0.65 eV and integrated the piecewise-linear DOS up to exactly +0.48 eV. The independent SCF column uses 6³ bands at 20 mRy. The feature is predominantly Zr d, with Ru d and H s weight. A DOS peak alone does not establish a band saddle point. We did not extrapolate EPC to the much larger required charge.

## Ordered substitutions

Each full substitution replaces the single alkali site or Zr site. Each half substitution replaces the corresponding site in the first copy of a 2×1×1 primitive repeat. Mg and Ca derive from the Li and Na parents respectively. No background charge was added. One f.u. always denotes nine sites. All 18-atom totals are divided by two for per-f.u. reporting.

### Relaxation and harmonic stability

| Crystal | e/f.u. | Symmetry | Fmax (eV/Å) | ML P (GPa) | Direct (meV) | 6³ (meV) | 12³ (meV) | Final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MgZrH6Ru | 1.0 | F-43m (216) | 0.003622 | +0.0053 | +7.312 | +3.156 | +1.468 | Pass |
| CaZrH6Ru | 1.0 | F-43m (216) | 0.000520 | -0.0872 | +9.297 | +4.247 | +2.100 | Pass |
| LiNbH6Ru | 1.0 | F-43m (216) | 0.005681 | -0.0069 | +9.440 | +1.110 | -1.459 | Soft |
| NaNbH6Ru | 1.0 | F-43m (216) | 0.001337 | +0.0258 | -26.213 | -26.264 | -26.349 | Soft |
| LiMgZr2H12Ru2 | 0.5 | R3m (160) | 0.005577 | +0.0113 | +6.509 | +2.403 | +1.183 | Pass |
| Li2ZrNbH12Ru2 | 0.5 | R3 (146) | 0.005755 | +0.0423 | +5.656 | +2.398 | +1.202 | Pass |
| NaCaZr2H12Ru2 | 0.5 | R3 (146) | 0.004409 | -0.0190 | +2.272 | +1.560 | +0.868 | Pass |
| Na2ZrNbH12Ru2 | 0.5 | R3 (146) | 0.005703 | +0.0007 | -4.474 | -4.474 | -4.474 | Soft |

Frozen EquiformerV3 OMat24 gradients and stress drive unconstrained BFGS with a variable cell at 0 GPa. The optimizer targets 0.006 eV/Å and both the atomic and cell-filter maxima must be below 0.008 eV/Å. Reported space groups use a 0.01 Å tolerance. Harmonic force constants use paired ±0.01 Å model displacements. The direct column covers commensurate q points of the 2×2×2 cell. The finer grids use shortest-image Fourier interpolation with the three rigid translations projected out at Γ. The final criterion is a signed minimum ≥ −0.5 meV on the 12³ mesh, which contains all points of the smaller tests.

For 18-atom structures the first pass used 1×2×2 cells spanning at least 9 Å along each lattice vector. We repeated the force calculations with 2×2×2 cells to check the interaction range along the ordering direction. We use the larger force constants consistently for the final decision and EPC. The comparison below holds the 12³ sampling fixed.

| Ordered crystal | 1×2×2 minimum (meV) | 2×2×2 minimum (meV) |
| --- | --- | --- |
| LiMgZr2H12Ru2 | -0.4317 | +1.1829 |
| Li2ZrNbH12Ru2 | +0.9214 | +1.2021 |
| NaCaZr2H12Ru2 | -3.5407 | +0.8685 |
| Na2ZrNbH12Ru2 | -5.5478 | -4.4738 |

**NaCaZr₂H₁₂Ru₂ is sensitive to supercell length.** The longer cell explicitly samples the zone boundary along the ordering direction and removes the shorter cell’s instability. We flag this prediction as provisional. LiNbH₆Ru passed the initial 6³ screen but failed at 12³ after its equilibrium calculations had started. A soft harmonic branch warrants investigation of structural distortion. It cannot by itself establish a charge-density wave.

### Electronic and magnetic checks

| Crystal | N(EF) | H 1s | QE P (GPa) | QE Fmax (eV/Å) | Mtot | Mabs | ΔE (meV/f.u.) | Spin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MgZrH6Ru | 4.1068 | 0.3503 | +0.3250 | 0.0408 | +0.000501 | 0.000524 | +0.05743 | nonmagnetic |
| CaZrH6Ru | 4.9460 | 0.2850 | -0.4562 | 0.0310 | +0.984565 | 1.039770 | -7.34353 | magnetic |
| LiNbH6Ru | 5.1046 | 0.3572 | -0.8173 | 0.0506 | +1.599160 | 1.667643 | -27.96402 | magnetic |
| LiMgZr2H12Ru2 | 4.0332 | 0.3482 | +0.4763 | 0.0212 | +0.002930 | 0.003098 | +0.05278 | nonmagnetic |
| Li2ZrNbH12Ru2 | 3.9871 | 0.2909 | -0.3800 | 0.1251 | +1.099198 | 1.151004 | -40.02482 | magnetic |
| NaCaZr2H12Ru2 | 3.8483 | 0.2592 | -0.0929 | 0.0888 | -0.000675 | 0.000738 | +0.05785 | nonmagnetic |

Every audited crystal is metallic on the sampled k grid. The DOS columns are states/eV/f.u. for both spins at 20 mRy, including Löwdin H 1s projections from projwfc.x on the same wavefunctions. Magnetizations are μB/f.u. The energy difference is the converged spin-polarized minus nonmagnetic QE total energy including the smearing contribution. The FM-seeded runs use nspin = 2 and initial polarization 0.10 on every Zr, Nb and Ru species. The input files, SCF outputs, XML records and projected band arrays are in [qe/](qe/).

For screening we call an absolute moment below 0.01 μB/f.u. nonmagnetic and 0.01 to below 0.10 weak. Larger values exclude the candidate. All sizable moments here lower the energy, consistent with an itinerant magnetic instability. The tiny residual moments with sub-meV positive energy differences give no evidence for energy-lowering FM. The test is limited to one collinear seed at 20 mRy. It does not exclude other magnetic orders or establish a Stoner parameter, and the undoped parents were not spin-tested in this study.

### Did chemical substitution put the Fermi level on a peak?

| NM crystal | N(EF) | Nearest peak ΔE (eV) | Peak DOS | Zr/Nb d | Ru d | H s |
| --- | --- | --- | --- | --- | --- | --- |
| LiZrH6Ru | 3.438 | +0.5368 | 6.331 | — | — | — |
| NaZrH6Ru | 3.810 | +0.4569 | 7.043 | — | — | — |
| CaZrH6Ru | 4.946 | +0.3687 | 6.099 | 4.073 | 1.087 | 0.320 |
| Li2ZrNbH12Ru2 | 3.987 | +0.3548 | 4.857 | 3.192 | 1.024 | 0.362 |
| LiMgZr2H12Ru2 | 4.033 | +0.4485 | 6.193 | 4.271 | 1.154 | 0.409 |
| LiNbH6Ru | 5.105 | +0.2814 | 6.027 | 3.918 | 1.443 | 0.377 |
| MgZrH6Ru | 4.107 | +0.3743 | 6.208 | 4.250 | 1.150 | 0.412 |
| NaCaZr2H12Ru2 | 3.848 | +0.4864 | 6.353 | 4.422 | 1.130 | 0.360 |

**Every audited equilibrium DOS is rising at EF.** The maxima remain above it. We located positive-to-negative crossings of the analytic DOS derivative from −0.5 to +1.0 eV relative to each crystal’s own neutral NM level, with 20 mRy broadening and matched mesh density. The final three columns are per-f.u. orbital projections at the peak. The parent projections on this precise mesh were unavailable. The denser parent traces above use a different width. These are local DOS features without a claim of identical band character or topology across compounds.

![Bands near EF with orbital weights and total and projected DOS](equilibrium_bands.png)

**Figure 2. Electronic states near the nonmagnetic Fermi energy.** (a) MgZrH6Ru, (b) CaZrH6Ru, (c) LiNbH6Ru, (d) LiMgZr2H12Ru2, (e) Li2ZrNbH12Ru2, (f) NaCaZr2H12Ru2. Points show actual eigenvalues sampled on the SCF mesh. H 1s weight increases the marker area. Thin lines connect energies of the same sorted index for readability. In reciprocal cell coordinates, Γ = (0,0,0), A = (0,½,½), B = (0,½,0), and D = (½,½,½) or (1,½,½) for the doubled cell. The dashed horizontal line marks EF. Blue, orange and green curves are total, H 1s and summed Zr/Nb d DOS in states/eV/f.u. This sparse path uses no extra band or NSCF calculation. Full near-EF ranges and spin-resolved crossings are in the JSON.

## Zero-probe EPC

Values in triples follow **15 / 20 / 25 mRy**. The first two rows are the archived undoped references. We use the full Allen–Dynes expression including f₁ and f₂ throughout.

| Material | λ | ωlog (K) | Tc (K) |
| --- | --- | --- | --- |
| LiZrH6Ru | 1.2678 / 1.1416 / 1.0608 | 345.83 / 343.28 / 340.94 | 36.947 / 31.702 / 28.189 |
| NaZrH6Ru | 1.2518 / 1.1687 / 1.0916 | 263.17 / 263.99 / 264.28 | 27.628 / 25.203 / 22.822 |
| MgZrH6Ru | 2.1941 / 2.2649 / 2.2936 | 243.58 / 241.31 / 238.80 | 47.982 / 49.040 / 49.126 |
| LiMgZr2H12Ru2 | 1.8908 / 1.7742 / 1.6807 | 303.18 / 300.12 / 297.45 | 51.436 / 47.634 / 44.535 |
| NaCaZr2H12Ru2 | 1.2902 / 1.2761 / 1.2547 | 191.11 / 192.15 / 192.37 | 20.861 / 20.674 / 20.238 |

| Ordered crystal | ΔTc vs Li (K) | ΔTc vs Na (K) | ΔTc vs rigid band (K) |
| --- | --- | --- | --- |
| MgZrH6Ru | +17.338 | +23.836 | +1.966 |
| LiMgZr2H12Ru2 | +15.933 | +22.431 | +5.503 |
| NaCaZr2H12Ru2 | -11.028 | -4.529 | -12.771 |

Differences use the 20 mRy predictions. The rigid reference uses the corresponding parent and nominal added charge. Chemistry can change both λ and ωlog. A higher DOS alone does not guarantee a higher transition temperature.

NaCaZr₂H₁₂Ru₂ illustrates this distinction. At 20 mRy its λ increases relative to the Na parent, but the decrease in ωlog more than offsets the gain. Its ordered prediction falls below both the Na parent and the rigid +0.5 estimate.

### Sensitivity to q sampling and soft modes

| Material | Nested λ | Nested Tc (K) | λ below 5 meV | λ below 10 meV | Tc if ≥5 meV (K) |
| --- | --- | --- | --- | --- | --- |
| LiZrH6Ru | 1.136 / 1.135 / 1.142 | 35.60 / 33.07 / 31.70 | 0.61% | 6.78% | 31.78 |
| NaZrH6Ru | 1.142 / 1.165 / 1.169 | 27.42 / 26.05 / 25.20 | 1.02% | 11.64% | 25.24 |
| MgZrH6Ru | 2.242 / 2.295 / 2.265 | 52.85 / 50.95 / 49.04 | 2.75% | 29.24% | 50.04 |
| LiMgZr2H12Ru2 | 1.710 / 1.762 / 1.774 | 50.84 / 48.26 / 47.63 | 1.33% | 11.88% | 48.11 |
| NaCaZr2H12Ru2 | 1.454 / 1.405 / 1.276 | 23.14 / 19.25 / 20.67 | 5.96% | 25.88% | 21.28 |

At 20 mRy the q subsets are 2³ / 3³ / 6³ for nine sites and 1×2×2 / 3³ / 3×6×6 for eighteen sites. All subsets use the same full electronic mesh for each material and renormalized q weights. Only the last grid gives the main prediction. The ≥5 meV column is a diagnostic that removes low-energy sticks and recomputes all moments. [spectral_checks.json](spectral_checks.json) also contains the 10 meV test, frequency bins and every nested moment at every width. Neither the smearings nor the subsets are statistical error bars or a full k-mesh convergence study.

For MgZrH₆Ru, λ rises from 1.1416 in LiZrH₆Ru to 2.2649 while ωlog falls from 343.28 to 241.31 K. The 5–10 meV interval contributes 0.6000 to λ versus 0.0704 in the Li parent. At this coupling the Allen–Dynes factors matter. They are 1.1560 and 1.1287, compared with a base McMillan-type estimate of 37.58 K before multiplying by both factors. The mesh sensitivity warrants caution around a 50 K threshold.

**Ordered Li/Mg.** Holding the electronic Gram matrices fixed and using the shorter 1×2×2 phonon cell instead gives 46.48 K at 20 mRy, a change of -1.15 K. This separates a force-constant test from the electronic integration. The Na/Ca short-cell phonons fail the stability threshold and are excluded from this test.

## Computation and reproducibility

**Budget.** The new QE work comprises 6 equilibrium NM SCFs, 6 separate spin checks and 6 NM projections. There were zero DFT relaxations or phonon force calls, displaced DFT probes, NSCF runs, DFPT runs and Wannier90 runs. All GPU and MPI calculations ran under jsub on hpclogin compute nodes. No job walltime or wrapper timeout was set.

**Electronic structure.** Scalar-relativistic PseudoDojo PBE norm-conserving pseudopotentials, 96 / 384 Ry wavefunction and density cutoffs, Gaussian smearing of 20 mRy, SCF convergence threshold 10⁻¹⁰ Ry and 200 electronic iterations maximum. The full unshifted meshes are 6×6×6 for one formula unit and 3×6×6 for two. The QE residual forces and pressures quantify the mismatch at the ML geometries. The force threshold applies only to the ML relaxations.

**EPC.** PxD-World v2.2 uses the converged variational density arm and the analytical decoder. Only the NM equilibrium wavefunctions enter the vertices. Paired ±0.01 Å model perturbations use 72-site response cells, 2×2×2 or 1×2×2 respectively. The independent harmonic calculation uses the larger range described above. Real-space folding and the nonlocal projector correction follow the parent engine. We retain modes above 0.1 meV and remove rigid translations at Γ. The electronic state window spans five Gaussian widths. Weighted sticks satisfy λ = 2 Σ wᵢ/ωᵢ. The logarithmic and RMS moments use the same normalized 2wᵢ/ωᵢ weights. The calculation is a model-based harmonic estimate without a self-consistent treatment of pairing, anharmonicity or competing phases.

| Case | Initial A | Long IFC | NM | Spin | PDOS | EPC or rigid |
| --- | --- | --- | --- | --- | --- | --- |
| LiZrH6Ru | — | — | — | — | — | 624.1 |
| NaZrH6Ru | — | — | — | — | — | 647.0 |
| MgZrH6Ru | 264.9 | — | 32.8 | 93.2 | 3.9 | 336.9 |
| CaZrH6Ru | 16.4 | — | 58.6 | 119.6 | 9.7 | — |
| LiNbH6Ru | 31.1 | — | 36.9 | 65.5 | 4.6 | — |
| NaNbH6Ru | 38.3 | — | — | — | — | — |
| LiMgZr2H12Ru2 | 45.3 | 118.8 | 69.6 | 247.7 | 4.0 | 748.1 |
| Li2ZrNbH12Ru2 | 118.8 | 197.2 | 92.8 | 253.0 | 6.9 | — |
| NaCaZr2H12Ru2 | 49.3 | 101.2 | 53.8 | 241.5 | 4.0 | 1260.9 |
| Na2ZrNbH12Ru2 | 968.1 | 103.6 | — | — | — | — |

Times are seconds per job or component, excluding queue waits. Initial A excludes model initialization. Long IFC includes initialization for the separate 144-site calculation. Spin and NM times are measured around MPI launches. Individual logs in [summary.json](summary.json) carry job IDs, timings, source paths, input hashes and spectral checks. The checkpoint SHA-256 is `14ba582eaf353ecaf6d6fa83b95f42bbf0eb193d4502da21a8f2e552218e839b`.

**Scope.** These results support further investigation of the ordered phases. Neither thermodynamic stability, synthetic accessibility, ambient-pressure superconductivity in experiment nor a global optimum over composition was established. This survey samples one ordering per half substitution, one ferromagnetic starting configuration and finite electronic and phonon grids. The residual stresses, finite real-space range, magnetic order and quantum nuclear effects are important uncertainties for validation.

### Saved evidence and replay

- [Original charge diagnostics](parents/reference.json), [rigid kernels and methods](rigid/README.md), [ordered input provenance](manifest.json), [UPF sources](pseudo.json).
- [Initial GPU outputs](gpu/), [larger harmonic cells](ifc_222/), [6³ and 12³ checks](q_check.json), [longer IFC checks](q_check_222.json) and [ordered modes for EPC](selected/).
- [QE logs and bands](qe/), [spin-resolved analysis](spin_analysis.json), [EPC spectra and tensors](dense/) and [plotted data](source_data/vhs_doping_summary/). The source arrays for Figure 2 are the individual qe/*/bands.npz files.
- Raw k-resolved matrix elements are in `rigid/<id>/vertices/`. All new equilibrium QE saves and the two parent perturbation potentials are mirrored in `raw_cache/`. These large files are excluded from Git. The remote originals are under `/public/home/xin.chen/running/PxD_EPC/gnome_vhs_doping/` on hpclogin. [Remote save checksums](qe_save.sha256) cover all 972 NM wavefunction files and supporting data. The pre-existing parent QE saves remain in the sibling gnome_supercond_screen directory on the cluster. [Raw archive inventory](raw_archive.json) and [vertex hashes](rigid/vertices.json) record the local copies.

From this benchmark directory the audit can be repeated in PowerShell with the project dependencies. The checks below use existing results and launch no formal calculations. The parent inputs and repository source must be available at their original relative paths.

```powershell
$env:PYTHONPATH='../../src;../../scripts'
$env:OPENBLAS_NUM_THREADS='1'
python -B validate.py
python -B summarize.py
python -B bands.py
python -B plot.py
python -B report.py
```

The command `python -B validate.py --check` checks the original SHA256SUMS. Reproducing the analysis can change timestamps and floating-point rounding. Verify the downloaded files before regenerating anything.

For a fresh HPC calculation, use a separate output tree and the same sibling v22 and parent directories. Start the eight relaxations with `bash submit_A.sh`. Submit `longer_ifc.py FORMULA` through gpu.sh on the four doubled geometries, then check 12³ using `check_q.py` and `check_q.py --longer`. The parallel variant starts from the same converged trajectory while short-range phonons run. The initial QE jobs used qe_scf_initial.py, preserved with its original hash. The later driver also accepts the larger IFC gate. Invoke `bash qe_run.sh submit FORMULA` only after the stability decision. Use `select_modes.py FORMULA` on each eligible doubled cell and transfer its selected directory before `bash submit_C.sh FORMULA INDEX`. The actual submission records, collection scripts and raw output checksums are included.

