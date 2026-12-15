# PxD-EPC Stage 2 Beta on the fixed Alexandria 240

## Main result

All 240 materials produced a prediction, with 160 bulk structures and 80 monolayers. The main comparison uses the full Allen–Dynes temperature at μ* = 0.10. The fast and expanded protocols share a pretrained model. The expansion, internal relaxation, electronic quadrature and spectral moments changed together.

| Measure | Fast → expanded | Paired change and 95% interval |
| --- | --- | --- |
| Median absolute Tc error (K) | 8.92 → 5.55 | -3.37 [-6.58, -0.92] |
| Mean absolute Tc error (K) | 25.28 → 15.10 | -10.17 [-14.21, -6.71] |
| Tc rank correlation | 0.526 → 0.564 | +0.038 [-0.042, +0.117] |
| λ rank correlation | 0.405 → 0.526 | +0.121 [+0.035, +0.206] |
| ROC AUC for Tc ≥10 K | 0.769 → 0.763 | -0.006 [-0.054, +0.038] |

The expanded calculation reduced absolute Tc error for **161 of 240** materials. Error increased for 72 and stayed unchanged for seven. The paired intervals support lower mean and median errors and improved λ ranking. The intervals for Tc ranking and 10 K screening include zero. The model still overpredicts Tc by 9.67 K on average.

For the requested 104 cases identified by replaying the fast rule, the median absolute error fell from 18.78 to 12.26 K. The saved archive has 103 actual Γ-only runs. Their corresponding change was 18.87 to 12.32 K. Both comparisons appear below.

**Numerical scope.** All 240 calculations included nonzero q contributions. Only 137 achieved 7.5 Å on every periodic vector. A total of 208 structures met the primitive force target, 208 had no sampled imaginary modes and 182 passed both checks. “Converged” in the filenames denotes this expanded protocol. The data do not establish convergence for every material.

**Blindness and training overlap.** Prediction used only geometry, dimension, species and identifiers, with a frozen checkpoint. No label entered any prediction, queue decision, correction, retry or parameter choice. The fixed set has 240 unseen training IDs. Exact reduced compositions derived from the training atom lists are unseen for **228/240** entries (95.0%). The original file flags all 240. This distinction matters when interpreting out-of-distribution accuracy.

![Uncapped parity, screening and paired uncertainty](alexandria_blind240_converged_validation.png)

[Vector figure](alexandria_blind240_converged_validation.pdf) · [Caption and plotting conventions](source_data/alexandria_blind240_converged_validation/caption.md) · [Full numerical results](alexandria_blind240_epw_converged_results.json)

## Paired validation

Each arrow goes from the saved fast prediction to the expanded calculation on the same IDs. No Tc, λ, or ωlog value was clipped or dropped. The legacy scorer capped Tc at 150 K and λ at 10 for some statistics. Recomputing both protocols from raw predictions keeps extreme errors visible. Bias is prediction minus DFPT. MedAE is the median of absolute differences. The ranking metrics are Spearman correlations and tie-aware ROC areas, using predicted Tc as a continuous score. The 10 K class has 89 positives out of 240.

| Cohort | n | MedAE (K) | MAE (K) | RMSE (K) | Bias (K) | ρ(Tc) | AUC ≥10 K |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All | 240 | 8.92 → 5.55 | 25.28 → 15.10 | 47.81 → 30.09 | 21.41 → 9.67 | 0.526 → 0.564 | 0.769 → 0.763 |
| 3D | 160 | 7.09 → 4.85 | 24.19 → 14.16 | 45.75 → 31.10 | 20.32 → 8.29 | 0.582 → 0.646 | 0.790 → 0.807 |
| 2D | 80 | 11.92 → 8.05 | 27.45 → 16.99 | 51.69 → 27.97 | 23.60 → 12.44 | 0.396 → 0.432 | 0.725 → 0.698 |
| Stable in both | 203 | 7.01 → 4.89 | 24.10 → 13.44 | 47.50 → 29.06 | 20.75 → 8.44 | 0.539 → 0.596 | 0.777 → 0.779 |
| Fast stable | 228 | 8.47 → 5.26 | 25.12 → 14.78 | 48.25 → 30.05 | 21.24 → 9.42 | 0.525 → 0.575 | 0.771 → 0.774 |
| Expanded stable | 208 | 7.09 → 4.94 | 23.80 → 13.51 | 46.97 → 28.96 | 20.36 → 8.46 | 0.531 → 0.584 | 0.772 → 0.772 |
| Stored Γ only | 103 | 18.87 → 12.32 | 39.15 → 23.42 | 65.08 → 41.50 | 34.50 → 15.82 | 0.350 → 0.366 | 0.700 → 0.691 |
| Replayed Γ rule | 104 | 18.78 → 12.26 | 38.80 → 23.20 | 64.76 → 41.30 | 34.14 → 15.66 | 0.344 → 0.363 | 0.696 → 0.690 |
| Stored expanded | 137 | 4.81 → 3.70 | 14.84 → 8.85 | 28.64 → 17.06 | 11.57 → 5.05 | 0.611 → 0.635 | 0.814 → 0.792 |
| Replayed expanded | 136 | 4.99 → 3.76 | 14.93 → 8.91 | 28.74 → 17.12 | 11.68 → 5.09 | 0.610 → 0.631 | 0.814 → 0.789 |
| 7–10 atoms | 82 | 24.54 → 14.96 | 44.78 → 27.02 | 71.41 → 45.89 | 39.57 → 18.11 | 0.230 → 0.217 | 0.623 → 0.621 |
| Composition unseen | 228 | 8.65 → 5.55 | 24.82 → 14.77 | 47.67 → 29.80 | 20.77 → 9.18 | 0.523 → 0.568 | 0.767 → 0.766 |

| Cohort | λ MAE | ρ(λ) | ωlog MAE (meV) | ρ(ωlog) |
| --- | --- | --- | --- | --- |
| All | 0.701 → 0.668 | 0.405 → 0.526 | 15.09 → 8.30 | 0.641 → 0.697 |
| 3D | 0.644 → 0.521 | 0.483 → 0.609 | 14.33 → 7.68 | 0.629 → 0.707 |
| 2D | 0.817 → 0.962 | 0.208 → 0.363 | 16.60 → 9.53 | 0.703 → 0.703 |
| Stable in both | 0.600 → 0.526 | 0.408 → 0.545 | 14.84 → 8.17 | 0.644 → 0.718 |
| Fast stable | 0.622 → 0.581 | 0.405 → 0.548 | 15.41 → 8.38 | 0.639 → 0.701 |
| Expanded stable | 0.613 → 0.563 | 0.397 → 0.533 | 14.63 → 8.19 | 0.656 → 0.712 |
| Stored Γ only | 0.783 → 0.750 | 0.153 → 0.317 | 23.63 → 11.87 | 0.527 → 0.632 |
| Replayed Γ rule | 0.787 → 0.748 | 0.151 → 0.325 | 23.49 → 11.79 | 0.537 → 0.640 |
| Stored expanded | 0.640 → 0.606 | 0.563 → 0.636 | 8.66 → 5.61 | 0.698 → 0.743 |
| Replayed expanded | 0.636 → 0.606 | 0.561 → 0.631 | 8.66 → 5.63 | 0.698 → 0.740 |
| 7–10 atoms | 0.826 → 0.835 | 0.074 → 0.238 | 26.05 → 13.02 | 0.485 → 0.612 |
| Composition unseen | 0.665 → 0.612 | 0.393 → 0.522 | 14.90 → 8.30 | 0.641 → 0.702 |

The largest gains were in the absolute scale of Tc. For 3D materials, the AUC rose slightly, from 0.790 to 0.807. For the smaller 2D cohort it fell from 0.725 to 0.698, and λ MAE increased from 0.817 to 0.962 even as λ ranking improved. Within the 228 composition-unseen materials the median Tc error fell by 3.09 K. The main error improvement therefore persists when measured on compositions absent from both training stages.

### What changed, with uncertainty

Differences are expanded minus fast. Smaller errors and larger correlations or areas favor the expanded protocol. Brackets give paired 95% percentile intervals from 5,000 reduced-composition cluster bootstrap draws within each cohort, seed 20261214. All repeats of a sampled composition travel together. These are descriptive, overlapping cohorts with no multiplicity adjustment. Intervals quantify material sampling variability, conditional on this benchmark and model. They exclude model retraining, systematic DFPT error and numerical discretization uncertainty.

| Cohort | ΔMedAE (K) | ΔMAE (K) | Δρ(Tc) | Δρ(λ) | ΔAUC ≥10 K |
| --- | --- | --- | --- | --- | --- |
| All | -3.37 [-6.58, -0.92] | -10.17 [-14.21, -6.71] | +0.038 [-0.042, +0.117] | +0.121 [+0.035, +0.206] | -0.006 [-0.054, +0.038] |
| 3D | -2.24 [-6.59, +0.30] | -10.03 [-13.96, -6.61] | +0.064 [-0.020, +0.155] | +0.126 [+0.034, +0.222] | +0.016 [-0.031, +0.066] |
| 2D | -3.86 [-9.25, +0.43] | -10.45 [-20.58, -2.43] | +0.036 [-0.118, +0.192] | +0.155 [-0.023, +0.332] | -0.027 [-0.121, +0.064] |
| Stable in both | -2.12 [-6.03, -0.37] | -10.67 [-14.96, -6.89] | +0.056 [-0.031, +0.146] | +0.137 [+0.042, +0.232] | +0.002 [-0.050, +0.055] |
| Stored Γ only | -6.55 [-15.96, -2.68] | -15.73 [-24.41, -8.62] | +0.015 [-0.131, +0.173] | +0.163 [-0.009, +0.338] | -0.009 [-0.082, +0.065] |
| Replayed Γ rule | -6.52 [-15.98, -2.38] | -15.61 [-23.90, -8.36] | +0.019 [-0.128, +0.181] | +0.175 [+0.010, +0.341] | -0.006 [-0.078, +0.069] |
| Composition unseen | -3.09 [-6.11, -0.56] | -10.05 [-14.30, -6.47] | +0.044 [-0.038, +0.128] | +0.129 [+0.038, +0.220] | -0.001 [-0.050, +0.047] |

### Why two Γ-only rows appear

Replaying the supplied <code>choose_fast_commensurate_sc</code> gives 104 Γ-only and 136 expanded structures. The archived results contain 103 and 137. For <code>agm005480008</code> the three 4.82045 Å vectors exceed the 4.8 Å rule, but the archive stores 2×1×1. The stored Γ-only row uses the actual archived predictions. The replayed row uses the requested 104 IDs, retaining that one stored expanded prediction because an archived Γ-only value is unavailable. The 7–10 atom cohort contains 82 structures. The remaining Γ-only entries are smaller cells. No archived result was overwritten.

### Stability and residual forces

Stable means zero strictly negative signed frequencies after the three translations are removed. Nonzero q acoustic modes count even though the historical output key is <code>n_imag_optical</code>. Stability is limited to sampled q. The comparison on the intersection is paired, and the two protocol-defined cohorts are also evaluated as matched pairs. Changing the q grid can reveal previously unobserved instabilities.

| Fast stability | Expanded stable | Expanded imaginary |
| --- | --- | --- |
| Stable | 203 | 25 |
| Imaginary | 5 | 7 |

All structures, including 32 with imaginary modes and 40 with soft nonnegative modes excluded, contribute to the headline metrics. The resulting Tc for an unstable configuration is a positive-mode diagnostic. It does not establish superconductivity of a stable phase. Across the expanded calculation, 126 imaginary modes and 183 modes in [0, 3.5) meV were omitted from the spectrum. The original 3.5 meV lower limit was kept, including the possibility of missing real soft-mode coupling.

The median primitive-cell maximum force changed from 0.14132 to 0.00397 eV/Å. 49 already passed and 208 passed after relaxation. The 95th percentile after relaxation was 0.0322 eV/Å and the largest was 0.1090 eV/Å. Of the repeated equilibrium cells, 208 also passed 0.01 eV/Å. The largest accepted atomic shift was 0.2301 Å.

| Stop condition | Count |
| --- | --- |
| converged | 208 |
| displacement_guard | 2 |
| steps | 22 |
| symmetry_limit | 8 |

The residual-force criterion was applied to the raw force, with symmetry projected for the step direction. When the allowed subspace had negligible force, the shift guard fired or the step budget was reached, the evaluated geometry with the lowest maximum force was retained. None of these outcomes triggered material exclusion. Cell vectors were fixed, so residual stress could remain. The paired protocol comparison cannot isolate a causal effect of pre-relaxation on stability or accuracy.

## Physics and numerical audit

### Sampling and finite differences

The fast script used a 12-atom cap, a short-vector threshold of 4.8 Å, an automatic primitive mesh scaled down and capped at 14 per supercell direction, a filling width of 0.20 eV and a single 0.22 eV Gaussian double delta. The standalone calculation uses these steps.

1. Identify the padded axis of a monolayer by its largest circular fractional gap times the corresponding perpendicular height. Require a gap over 7.5 Å and keep both k and q counts equal to one on that axis. Use three periodic axes for bulk.
2. Choose diagonal repeats with at most 48 atoms. First maximize the number of expanded periodic axes. Then minimize the sum of squared positive log shortfalls from 8 Å, breaking ties by smaller volume then lexicographic order. Every material expands at least two periodic directions. For 55 bulk cells one direction remains undoubled. 103 entries fall short of 7.5 Å on at least one periodic axis. There are 211 grids with at least one exact half-grid point. The other 29 are 3×3×1 monolayer grids, which include nonzero q but omit the half-grid point. Vector lengths alone do not measure convergence in skew cells.
3. Run fixed-cell ASE BFGS on the PxD-EPC force field in the primitive cell. Remove translation, average forces and displacements over the input space group at 10⁻⁴ Å tolerance, allow 30 steps up to 0.045 Å each and reject excursions above 0.25 Å. Use the 0.010 eV/Å raw maximum force target. This tests a fixed structural basin and can preserve a saddle point.
4. Evaluate central differences of forces and H at ±0.015 Å on a common set of Wannier lattice translations. Displace every Cartesian degree of freedom in one primitive repeat. Equivalent displacements in other repeats follow by exact lattice translations. Average the equilibrium Hamiltonian over repeats. The maximum deviation from this average was 0.000237 eV. Force differentiation is enabled only inside each model frame, the Wannier head receives detached tensors, and CUDA caches are released between materials. Maximum reported peak allocated memory for a production response was 18.69 GB.

Counts in the next table show minimum / median / maximum where applicable. The mesh is expressed in primitive coordinates.

| Dimension | n | Supercell atoms | q points | Primitive k points | All periodic lengths ≥7.5 Å | All periodic lengths ≥8 Å |
| --- | --- | --- | --- | --- | --- | --- |
| 3D | 160 | 24 / 40 / 48 | 4 / 8 / 18 | 5832 / 18752 / 85184 | 74 | 66 |
| 2D | 80 | 12 / 36 / 48 | 4 / 6 / 16 | 1024 / 2304 / 5184 | 63 | 57 |
| All | 240 | 12 / 40 / 48 | 4 / 8 / 18 | 1024 / 13824 / 85184 | 137 | 123 |

The commensurate Fourier transform uses Φ(q) = Σₜ exp(+2πi q·t) Φ(0,t). In the vertex from k to k+q, a hopping from repeat t to t+L carries exp(−2πi q·t) exp(+2πi k·L). The derivative is summed over repeats, and the q weights sum to one. This preserves the nonzero-q information of the folded supercell while reducing both the number of frames and the matrix dimension. No additional q interpolation was assumed. Summing the mode-resolved contributions verifies strictly positive nonzero-q λ for 240 structures. The median fraction of total λ from nonzero q was 87.0%, with an interquartile range of 73.3% to 93.0%. These weights combine optical and acoustic modes away from Γ.

### Acoustic translations and electronic integration

The read-only implementation in <code>repo_04c7ecc/src/pxd_epc/wannier_epw.py</code> already applied both acoustic sum rules. The standalone calculation Hermitian-symmetrizes the force matrix at each q. At Γ it projects the Cartesian translation subspace out of both sides of Φ and subtracts each rigid-translation derivative from the Wannier perturbation in the moving basis. The dynamical matrix is solved on the complement of mass-weighted translations. Nonzero q acoustic branches are retained. Maximal absolute translation residuals across all 240 follow.

| Matrix | Before | After | Unit |
| --- | --- | --- | --- |
| Φ | 0.7104 | 1.543e-14 | eV/Å² |
| ∂H/∂u | 0.0769 | 4.33e-15 | eV/Å |

Primitive k grids are Γ centered. Reciprocal-vector spacing is at most 0.065 Å⁻¹ in bulk and 0.040 Å⁻¹ in plane, with at least 16 or 32 samples per periodic direction, rounded up to multiples of the corresponding q counts. The spin-degenerate electron count comes from the model's active Wannier basis. For each Gaussian σ = 0.15, 0.20, 0.25 eV, the filling equation is solved independently in double precision. The maximum count discrepancy was 9.95e-13 electrons. The Gaussian is exp[−(Δε/σ)²]/(√π σ). The middle filling defines the displayed Fermi level. Bands needed within six widths are retained, with a 10⁻⁷ eV numerical degeneracy tolerance and negligible pair tails skipped. Hamiltonian diagonalizations are complex128, projected matrix-element contractions complex64 and sums float64.

For each width, the primary quadrature uses the normalized Fermi-surface average of [Koretsune and Arita, Eqs. 5–8](https://arxiv.org/pdf/1610.09441#page=3). Define N = ⟨Σₙδₙₖ⟩ₖ per spin and J = ⟨Σₙₘδₙₖδₘ,ₖ₊q⟩ₖq. The mode contribution including its q weight is

$$
\lambda_{q\nu} = \frac{2 N}{N_q J E_{q\nu}}
\left\langle\sum_{nm} |g_{mn\nu}(k,q)|^2 \delta_{nk}\delta_{m,k+q}\right\rangle_k .
$$

Here E is the phonon energy in eV, and g includes the mass-weighted zero-point displacement. The ordinary double delta uses 1/N in place of N/J. The expressions coincide at J = N² for fully sampled independent k and k+q. The published normalization corrects the integration measure using only the computed spectrum. We use the same dense Gaussian mesh for N instead of a separate tetrahedron DOS. The normalization cannot remove all errors in a sharply varying vertex or flat band. No velocity floor, transport blend, reference-derived factor or fitted scale is used. The production result averages the three sets of mode weights before taking spectral moments. The per-material range across the three widths has a median of 0.84 K and a 90th percentile of 7.77 K. 17 entries span more than 10 K.

### Allen–Dynes definition and transport

The [Alexandria datasets](https://alexandria.icams.rub.de/datasets.html), [3D workflow](https://doi.org/10.1002/adma.202307085) and [2D Methods, Eqs. 1–3](https://pubs.rsc.org/en/content/articlepdf/2025/mh/d4mh01753f#page=7) support the full strong-coupling expression at μ* = 0.10. The repository already included f₁ and f₂. The change here is direct evaluation of moments from the discrete mode weights, which avoids the small change in moments caused by broadening a plotted spectrum. These electronic and phonon meshes differ from the original DFPT workflow, which used a fine double grid and Methfessel–Paxton integration. This benchmark evaluates a learned surrogate against existing DFPT data.

With λ = Σᵢλᵢ, ωlog = exp(Σᵢ λᵢ ln ωᵢ / λ), ω₂ = √(Σᵢ λᵢ ωᵢ² / λ), and r = ω₂/ωlog, the formula is

$$
T_c = f_1 f_2 \frac{\omega_{\log}[\mathrm{K}]}{1.20}
\exp\!\left[\frac{-1.04(1+\lambda)}{\lambda-\mu^*(1+0.62\lambda)}\right],
$$

$$
f_1=\left[1+\left(\frac{\lambda}{2.46(1+3.8\mu^*)}\right)^{3/2}\right]^{1/3},
\qquad f_2=1+\frac{(r-1)\lambda^2}{\lambda^2+[1.82(1+6.3\mu^*)r]^2} .
$$

ωlog in meV is converted to kelvin with kB. If the pairing denominator is nonpositive or λ vanishes, the implementation returns zero. The JSON also records the simplified value with f₁f₂ omitted and the full value at μ* = 0.13. For the 180 supplied references above 1 K the median absolute difference from the simplified expression evaluated at the reference λ and ωlog is 0.507 K. The source JSON does not contain ω₂ or the full DFPT spectrum, so an exact per-row reconstruction of f₂ from the release fields alone is unavailable.

The transport diagnostic replaces the squared vertex with its velocity-weighted counterpart. In the nondegenerate case the weight is |v′−v|²/(2⟨v²⟩FS). Within numerical multiplets the matrix difference V′g − gV preserves the trace under rotations. Its own spectral moments produce the counterfactual transport Tc. The comparison to pairing labels is a diagnostic of scattering geometry. It is not a measured transport transition or a replacement for pairing Tc.

| Calculation | MedAE (K) | MAE (K) | ρ(Tc) | ρ(λ) | AUC ≥10 K |
| --- | --- | --- | --- | --- | --- |
| Fast | 8.92 | 25.28 | 0.526 | 0.405 | 0.769 |
| Expanded, primary | 5.55 | 15.10 | 0.564 | 0.526 | 0.763 |
| Expanded, ordinary double delta | 6.83 | 17.94 | 0.593 | 0.533 | 0.786 |
| Transport spectrum only | 5.28 | 14.01 | 0.442 | 0.456 | 0.692 |

The ordinary double delta yielded better ranking on this particular set, while the normalized quadrature reduced the absolute errors. The transport calculation had a lower median error and substantially weaker ranking. These secondary scores did not change the prespecified primary prediction.

At the prespecified flag λ > 1.5 and λtr ≤ 0.05, the count changed from 6 to 0. Low transport coupling can also reflect forward scattering. The flag is insufficient to identify a flat band or classify a pairing result as spurious.

| Material | Formula | Fast λ / λtr | Expanded λ / λtr | DFPT Tc (K) | Fast Tc (K) | Expanded Tc (K) |
| --- | --- | --- | --- | --- | --- | --- |
| agm005096259 | BePtRbH6 | 1.508 / 0.024 | 0.827 / 0.638 | 30.97 | 83.60 | 24.83 |
| agm006147040 | B3C7 | 2.595 / 0.002 | 1.210 / 0.839 | 63.48 | 132.03 | 39.85 |
| agm005096309 | BeCsPtH6 | 2.851 / 0.000 | 0.943 / 0.322 | 25.61 | 191.17 | 45.47 |
| agm006146857 | B3C5 | 1.599 / 0.034 | 0.935 / 0.589 | 59.60 | 102.98 | 36.29 |
| agm2028011484 | MoLi2H6 | 4.585 / 0.028 | 0.711 / 0.145 | 22.65 | 297.35 | 28.16 |
| agm073027352 | ZnH2Li3 | 1.747 / 0.017 | 1.493 / 0.957 | 11.42 | 112.85 | 35.31 |

The two Pt hydrides in this table show substantial reductions in Tc error, but they do not establish a general correction for hydrides. The largest remaining errors below include two Pd hydrides.

## Non-blind checks

Route B supplied the structural definitions of MgB₂ and H₃S at the 2.98 Å conventional lattice constant for H₃S. The ideal primitive cells already had maximum forces below 3 × 10⁻⁷ eV/Å, so relaxation left both unchanged. Displacing the first atom by 0.035 Å along x tested actual recovery. MgB₂ went from 0.23762 to 0.00706 eV/Å in six steps, and H₃S went from 0.55111 to 0.00593 eV/Å in two. A supplementary primitive Γ-only Hessian check on these controls compared the initial, displaced and recovered structures. MgB2 changed from 5.345 to 0.168 meV RMS deviation from the sorted ideal Γ optical frequencies. The imaginary-mode counts were 0 and 0. H3S changed from 2.349 to 0.731 meV RMS deviation from the sorted ideal Γ optical frequencies. The imaginary-mode counts were 0 and 0. The controls test force reduction and curvature recovery. Neither displaced control had an imaginary Γ optical mode to remove.

The following checks used the same force and vertex data at q grids 2×3×2 (MgB₂) and 2×2×3 (H₃S). Each row averages three equally spaced Gaussian widths in the specified range. The initial narrow-width sequence showed substantial mesh sensitivity in H₃S. With 0.15, 0.20 and 0.25 eV the 0.065 to 0.055 Å⁻¹ refinement changed Tc by about 0.09 K in MgB₂ and 3.42 K in H₃S. The 2D spacing is a denser in-plane quadrature choice. Neither control establishes convergence for monolayers.

| Route B | σ range (eV) | Spacing (Å⁻¹) | k mesh | λ | Tc (K) | Ordinary λ | Imag. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MgB2 | 0.10–0.20 | 0.14 | 18×18×16 | 0.3435 | 1.05 | 0.6075 | 0 |
| MgB2 | 0.10–0.20 | 0.1 | 24×24×18 | 0.3527 | 1.23 | 0.6128 | 0 |
| MgB2 | 0.10–0.20 | 0.08 | 30×30×24 | 0.3381 | 0.91 | 0.6084 | 0 |
| MgB2 | 0.15–0.25 | 0.08 | 30×30×24 | 0.3414 | 0.96 | 0.5431 | 0 |
| MgB2 | 0.15–0.25 | 0.065 | 38×39×28 | 0.3389 | 0.91 | 0.5368 | 0 |
| MgB2 | 0.15–0.25 | 0.055 | 44×45×34 | 0.3346 | 0.82 | 0.5346 | 0 |
| H3S | 0.10–0.20 | 0.14 | 22×22×24 | 0.5988 | 37.09 | 1.2662 | 0 |
| H3S | 0.10–0.20 | 0.1 | 30×30×30 | 0.5258 | 22.56 | 1.0821 | 0 |
| H3S | 0.10–0.20 | 0.08 | 38×38×39 | 0.6933 | 51.70 | 1.3695 | 0 |
| H3S | 0.15–0.25 | 0.08 | 38×38×39 | 0.7922 | 70.32 | 1.3481 | 0 |
| H3S | 0.15–0.25 | 0.065 | 46×46×48 | 0.7750 | 68.02 | 1.3208 | 0 |
| H3S | 0.15–0.25 | 0.055 | 56×56×57 | 0.7929 | 71.44 | 1.3540 | 0 |

An independent check assembled the full translated supercell force matrix, Hamiltonian and derivatives from the saved Route B tensors on a small 3×1×1 folded electronic grid. It compared the ordinary and normalized λ, Fermi energy, signed modes and ωlog to the primitive representation. Both linear algebra paths passed. Maximum absolute discrepancies were below 2.5 × 10⁻¹³ meV for phonon frequencies, 1.5 × 10⁻¹² eV for the Fermi level and 1.6 × 10⁻⁸ for λ. This checks phase conventions, mode normalization and summation, conditional on the same finite differences. [Direct folding](controls/folding.json) · [LAPACK check](controls/folding_lapack.json) · [Relaxation check](controls/relax_gamma.json).

## Training data and leakage audit

The input flags were retained verbatim. The independent audit examined 17,934 Stage 1 train records and 4,011 Stage 2 train records (860 Wannier Hamiltonian, 3,106 band, 45 hydride). It extracted species from the actual structures and divided each element count by the common greatest divisor. Across all 236 unique benchmark compositions, 225 were absent and 11 were present in training. The 12 affected benchmark records are listed below. A separate identifier check found no matching training IDs. The validation partition contained 1 matching benchmark ID and the test partition contained 4. These partitions are reported separately. This check covers the identified Stage 1 and 2 manifests. It does not establish exclusion from any backbone pretraining corpus.

| Benchmark ID | Dimension | Reduced species counts | Training source | Near match |
| --- | --- | --- | --- | --- |
| agm002078382 | 3D | HIn | stage1 | no |
| agm002178002 | 3D | P2Pd2Y | stage2 bands | yes |
| agm005217984 | 3D | N3Ta2 | stage1 | no |
| agm073031009 | 3D | H4N | stage1 | no |
| agm2000013648 | 2D | InTe | stage1 | no |
| agm2000110670 | 2D | BrPdS | stage1 | no |
| agm2000110765 | 2D | STeTi | stage1 | no |
| agm2000110829 | 2D | SeTeTi | stage1 | no |
| agm2002955250 | 2D | H2Pd | stage1 | no |
| agm2010865628 | 2D | H4Ta | stage1 | no |
| agm2010964479 | 2D | H2Pt | stage1 | no |
| agm2012952897 | 2D | HIn | stage1 | no |

For the single Stage 2 near match, the band manifest for mp-1207032 has a reduced-formula field of PPdY, while its stored structure has P₂Pd₂Y. The benchmark entry agm002178002 and the training example pass a geometry comparison with pymatgen StructureMatcher, no volume rescaling, primitive reduction, length tolerance 0.10, site tolerance 0.20 and angle tolerance 3°. Similarity does not prove identical inputs. The full [audit](training_split_audit.json) records all pairs, paths, partition counts and input hashes. The composition-unseen cohort is a sensitivity analysis. Every affected entry remains in the principal comparison.

The original fast worker copied references into records and printed them after prediction. The new local export projects the fixed input onto exactly mat_id, dim, symbols, cell and positions. Both production worker implementations consume only that hash-checked export and frozen model inputs. They do not open the full dataset or the fast archive. No label-dependent filtering, parameter selection, regression, transport mixing, empirical scaling or post-calibration was performed. The split audit and the scorer have no path back to the workers. The scorer checks the ID set, reference consistency with the archive, finite outputs and successful statuses, and joins targets only after the 240 prediction files are complete.

## Largest absolute Tc errors

These examples were selected by error after scoring, solely for interpretation. Final fmax is in eV/Å. The JSON retains every mode and all three widths for follow-up.

| ID | Formula | Dim | DFPT K | Fast K | Expanded K | λ | λtr | Imag. | Final fmax |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agm004965204 | NaPdCs2H6 | 3D | 2.14 | 255.87 | 242.74 | 4.583 | 5.251 | 0 | 0.0040 |
| agm004965024 | LiPdRb2H6 | 3D | 12.86 | 180.94 | 170.92 | 3.164 | 4.096 | 0 | 0.0089 |
| agm006147420 | C3B7 | 3D | 10.93 | 122.04 | 102.87 | 2.401 | 2.753 | 0 | 0.0212 |
| agm004984650 | AuZnSr2H6 | 3D | 15.62 | 95.93 | 102.59 | 3.174 | 2.877 | 1 | 0.0089 |
| agm2012952897 | HIn | 2D | 6.46 | 28.81 | 89.00 | 9.994 | 3.736 | 0 | 0.0457 |
| agm002683415 | HOsO2 | 3D | 38.12 | 123.12 | 117.28 | 13.580 | 9.277 | 21 | 0.0000 |
| agm006188406 | AgNa2H6 | 3D | 48.39 | 188.14 | 127.46 | 1.944 | 1.902 | 0 | 0.0033 |
| agm2010380854 | NbH4 | 2D | 18.95 | 189.19 | 96.44 | 1.988 | 1.388 | 2 | 0.1090 |

The two largest overpredictions, NaPdCs₂H₆ and LiPdRb₂H₆, both passed the force criterion, had no sampled imaginary modes and used 1×2×2 cells. Their predicted λ values were 4.58 and 3.16, compared with 0.45 and 0.66 in DFPT. For NaPdCs₂H₆ the three widths produced 197.5–293.3 K, indicating strong integration sensitivity. For LiPdRb₂H₆ they produced 165.6–175.0 K, all far above 12.86 K. Both also have substantial transport coupling. The residual error therefore extends beyond a Γ-only artifact or the low-transport flag. A future independent study could check the active orbital occupations, near-Fermi dispersion, q sampling and displacement derivatives against held-out DFPT controls. No such comparisons were fed back into this run.

## Reproducibility

The benchmark directory on <HPC_HOST> is <code>/path/to/hpc_home/running/PxD_EPC/bench_public_epw/</code>. The Stage 2 Beta checkpoint is <code>/path/to/hpc_home/running/PxD_EPC/runs/multisc_04c7ecc_beta/wannier_epw/PxD-ERC-Wannier-MultiDomain-beta.pt</code>. All scientific changes reside outside the repository. The original <code>results_beta/</code> remains separate from <code>results_beta_converged/</code>. Jobs used the GPU queue, four cores and one GPU with gmem=20000. No walltime or external execution limit was set. After verification, three remaining pending benchmark requests (327814, 327815, 327818) were canceled. No other jobs were modified.

1. Run <code>prepare_geometries.py</code> locally for the whitelisted structure projection. The independent <code>audit_training_split.py</code> uses that projection on the cluster.
2. Use <code>submit_controls.sh</code> and, once the controls are ready, its <code>supplement</code> option. The scripts <code>control_mesh.py cpu</code> and <code>verify_folding.py</code> reproduce the mesh and folding checks from the control tensors.
3. The workers claim an ID using atomic directory creation. They commit complete tensors and per-ID JSON via same-directory rename. The two-stage launchers are <code>submit_fd.sh</code>, <code>submit_fd_extra.sh</code> and <code>submit_integration.sh</code>. The last integration pass used <code>submit_sweep.sh</code> to pick up responses committed after earlier workers passed those IDs. For a fresh run, <code>submit_both.sh</code> alone also dispatches both stages. Use a fresh output location for a new protocol. The <code>run_converged.sh</code> environment prevents repository bytecode writes.
4. Of 240 predictions, 17 used the GPU eigensolver and 223 used the four-core LAPACK eigensolver for the electronic bands. <code>build_lapack_worker.py</code> derives the latter from the same pinned source. Both use the same double-precision Hermitian eigenproblem and GPU vertex contractions. Per-material files identify both job IDs and code hashes. The exact [prediction manifest](blind240_prediction_manifest.json) binds the label-free files to this comparison.
5. Verify the completed predictions with <code>python verify_converged.py</code>, then run <code>python score_converged.py --pred-dir results_beta_converged/predictions</code> and <code>python report_converged.py</code>. The full JSON preserves original metadata and references, fast predictions, relaxation traces, mesh and mode data, paired intervals and hashes. The <code>source_data</code> directory contains the figure inputs.

| File | SHA-256 |
| --- | --- |
| Fixed local dataset | fda742fc82926d82bfc729d7cc4d43e981bc9e729b6a64f8abe6e69666891952 |
| Fast archive | be8df06905b8e576f0bda9d7dc1781d724efbc040fb3bc14d01863ff4f0d8c68 |
| Geometry-only export | 603e125dd8900f4460c6a5989a0870c9d533d3f6936cd021af7b33cffa2a9dec |
| Beta checkpoint | f346f61b246215407fb273a6a0302aa9115bbe693e40d37c40b3dc4774a8069c |
| EqV3 backbone | 1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b |
| EDEN readout | f125b1452e740f4556c62f7d7af8a4e7afeb10d25e88c51b6a7ffcd4298d80ab |
| Audited wannier_epw.py | 753e660df193cc38b9f87836145580fac0a3fc51b1c2539c2c479d22d48fa876 |
