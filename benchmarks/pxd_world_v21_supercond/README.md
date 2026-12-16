# Real-space superconducting EPC with PxD-World v2.1

The benchmark evaluates a harmonic, finite-displacement method using one equilibrium VASP electronic structure per electronic mesh and density choice. Frozen OMat24 supplies the forces. PxD-World v2.1 predicts the perturbed valence density. Python evaluates the smooth potential, and auxiliary VASP calculations supply the information needed to recover the one-center PAW response. Neither prediction step invokes DFPT or Wannier interpolation. The archived QE DFPT data enter only the comparisons.

**Scope.** A 2 × 2 × 2 supercell gives eight q points. The results test the matrix elements and integration at those points. The sampling errors are large enough that these temperatures should not be used as converged predictions.

## Main comparison

The main run uses the same 24³ electronic grid dimensions as the dense QE input and the converged PxD one-shot states. The electronic Gaussian width is 0.020 Ry (0.272114 eV). Tc includes both Allen–Dynes correction factors with μ* = 0.10. The two reference sums use QE’s printed mode couplings and the same formula.

| Material | Method | q mesh | λ | ωlog (K) | Tc (K) |
|---|---|---|---:|---:|---:|
| MgB₂ | PxD with PAW | 2³ | 1.738798 | 689.617 | 99.751 |
| MgB₂ | QE DFPT | 2³ | 1.409325 | 770.840 | 89.869 |
| MgB₂ | QE DFPT | 6 × 6 × 4 | 0.647318 | 706.758 | 20.698 |
| H₃S | PxD with PAW | 2³ | 0.900557 | 1597.887 | 98.931 |
| H₃S | QE DFPT | 2³ | 1.260000 | 1417.547 | 146.600 |
| H₃S | QE DFPT | 6³ | 6.278727 | 473.890 | 243.378 |

**What the comparison establishes.** On the matched q mesh, MgB₂ has a λ error of +0.32947 and a Tc error of +9.88 K. H₃S has a λ error of −0.35944 and a Tc error of −47.67 K. MgB₂ gets 0.79274 of its λ from Γ alone, which carries one eighth of the weight here. The 99.75 K estimate substantially exceeds the experimental value near 39 K. The current method reproduces the one-shot optical splitting controls much more closely than it reproduces the full reference spectra.

The H₃S cell matches the input in `bench_routeA/H3S_175GPa_dfpt`. Its cubic lattice parameter is 2.98 Å. The dense QE calculation reports **204.656 GPa** and the new 8³ VASP SCF calculation gives **201.23 GPa**. The folder name is a nominal label. MgB₂ pressures are −0.724 and +0.012 GPa, respectively. No geometry was relaxed to force agreement.

![Spectra, optical deformation errors and sensitivity to electronic smearing](supercond_epc_comparison.png)

**Figure.** Panels (a) and (b) compare α²F for MgB₂ and H₃S on the same eight q points. Solid blue is the PxD prediction including the PAW correction, dotted green uses only its smooth local term, and dashed orange is the direct QE mode sum. Both electronic meshes are 24³ with width 20 mRy. Unit-area plotting Gaussians have standard deviations 2 and 5 meV respectively. All reported moments use the unbroadened sticks. Panels (c) and (d) show the signed optical derivative error against VASP SCF at 4,096 uniformly sampled fine-grid points per cell, with a horizontal zero line. The relative L² numbers use every grid point. Panels (e) and (f) show the dependence of total λ on electronic smearing for PxD at 8³ (gray crosses) and 24³ (blue circles) and the QE 24³ calculation (orange squares). Each column uses the indicated material throughout.

## Sampling and controls

| Electronic width (mRy) | MgB₂ λ | ωlog (K) | Tc (K) | H₃S λ | ωlog (K) | Tc (K) |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 3.0176 | 715.99 | 159.78 | 1.7432 | 1583.07 | 238.56 |
| 10 | 2.2056 | 701.72 | 124.61 | 0.9675 | 1589.93 | 111.83 |
| 15 | 1.9048 | 694.43 | 109.12 | 0.8890 | 1602.12 | 96.88 |
| 20 | 1.7388 | 689.62 | 99.75 | 0.9006 | 1597.89 | 98.93 |
| 25 | 1.6012 | 686.91 | 91.70 | 0.9074 | 1585.44 | 99.53 |

Only k sampling changes in the first four rows below. The last three rows isolate the role of the variational update and the electronic basis at 8³. The SCF-basis runs use the same model derivative and substitute the equilibrium self-consistent electronic states. They are hybrid controls.

| Density / electronic basis | k mesh | MgB₂ λ | Tc (K) | H₃S λ | Tc (K) |
|---|---|---:|---:|---:|---:|
| Converged / one-shot | 8³ | 1.7688 | 100.07 | 1.1499 | 152.61 |
| Converged / one-shot | 12³ | 1.7682 | 101.52 | 1.5582 | 225.19 |
| Converged / one-shot | 16³ | 1.6910 | 97.08 | 0.9195 | 92.12 |
| Converged / one-shot | 24³ | 1.7388 | 99.75 | 0.9006 | 98.93 |
| Trial / trial one-shot | 8³ | 1.7598 | 99.74 | 1.1565 | 153.20 |
| Converged / VASP SCF | 8³ | 1.7836 | 101.08 | 1.1538 | 152.96 |
| Trial / VASP SCF | 8³ | 1.7796 | 100.99 | 1.1622 | 153.85 |

The QE `lambda` files use real-space interpolation and give another pair of estimates. For MgB₂, λ = 0.6594 and ωlog = 690.9878 K. For H₃S, λ = 3.5233 and ωlog = 799.6271 K. Their simplified McMillan estimates are 20.65 and 153.54 K. The separate `a2F.dos4` footers give λ = 0.658409 and 3.863900. The direct mode sums in the table above have an explicit second moment, allowing the same Allen–Dynes factors as the predictions.

The H₃S interpolated spectrum contains 19 negative frequency entries across 413 irreducible q points, reaching −593.70 cm⁻¹. All nontranslational modes on the original direct grid are positive. One low-frequency star absent from 2³, at 18.922 meV, contributes 2.3951 to the 6³ value of λ all by itself. The direct and interpolated references therefore measure different sampling and interpolation effects. No fitted scale factor, clipping of the reference spectrum or adjustment toward experimental Tc was used.

## Deformation potential and charge

Each optical displacement moves two atoms in opposite directions by 0.010 Å each. The table uses the derivative with respect to that per-atom amplitude. Each endpoint has its scalar cell average removed. RMSE and maximum errors are in eV/Å. Relative L² uses the norm of the stated VASP reference.

| Material and density | Python vs same-density LOCPOT | Python vs SCF LOCPOT | RMSE vs SCF | Maximum vs SCF |
|---|---:|---:|---:|---:|
| MgB₂ PxD SCF | 0.005335% | 1.62643% | 0.399848 | 2.024086 |
| MgB₂ PxD trial | 0.005334% | 1.67687% | 0.412248 | 2.060044 |
| H₃S PxD SCF | 0.005060% | 3.51350% | 0.539060 | 3.250110 |
| H₃S PxD trial | 0.005060% | 3.08151% | 0.472782 | 3.412131 |

For the SCF density itself, Python vs SCF LOCPOT gives RMSE 0.001321 and 0.000760 eV/Å for MgB₂ and H₃S. The converged-model derivatives have cosines 0.999897 and 0.999519 with SCF. This checks the sign and units through the same-density comparison. The full-grid SCF comparison includes density prediction error. The largest relative L² discrepancy versus a fixed-density VASP LOCPOT across all supercell derivatives and both branches was 0.01946% for MgB₂ and 0.00697% for H₃S.

The converged model's equilibrium L¹ density errors against these VASP cells are **0.4641% and 3.4727%**, respectively. The earlier 0.387665% figure is the mean for a different 578-crystal test. The two optical density-derivative relative L² errors are 6.6964% and 13.3847%. The frozen errors are 6.7327% and 11.8365%.

The same checkpoint, trial state and frozen OMat24 features feed both modes. The analytical decoder has zero parameters. The converged solves took at most 6 and 7 iterations respectively. The ablation performs zero iterations. The supercell grid contains the atomic POTCAR superposition and the neutral analytical deformation. The atomic and deformation grid means are corrected separately. Maximum absolute analytical charge after projection was 6.11 × 10⁻¹⁶ e across both branches. Finite precision matters for the integrated derivative. The raw FP64 residual reached 1.81 × 10⁻¹³ e/Å. Removing G = 0 reduced it to 3.16 × 10⁻¹⁵ e/Å or less in the production grids. A separate extended-precision calculation gave at most 3.05 × 10⁻¹⁸ e/Å. The code does not assume automatic 10⁻¹⁵ neutrality after division by the displacement.

## Optical band splittings and PAW

The two matrix columns use the supercell vertex projected onto equilibrium states from the corresponding 8³ one-shot run. The two energy columns use the mean of the positive and negative finite-displacement gaps from VASP EIGENVAL. All entries below are meV. Signed error refers to the PAW matrix estimate minus SCF.

| Distortion and density | Smooth matrix | With PAW | VASP ICHARG 11 | VASP SCF | Signed error |
|---|---:|---:|---:|---:|---:|
| MgB₂ PxD SCF | 187.7107 | 253.3964 | 253.4235 | 248.5200 | +4.8764 |
| MgB₂ PxD trial | 187.7422 | 253.3808 | 253.4025 | 248.5200 | +4.8608 |
| H₃S PxD SCF | 48.5884 | 57.8618 | 58.4080 | 66.3710 | -8.5092 |
| H₃S PxD trial | 55.8376 | 64.4949 | 65.0875 | 66.3710 | -1.8761 |

* For MgB₂ the displacement is B₁ along +y, B₂ along −y. The Γ σ doublet comprises bands 6–7, counting from one. PROCAR confirms B pₓ and pᵧ character. Degenerate perturbation theory uses the range of eigenvalues of the 2 × 2 derivative block. The SCF smooth LOCPOT alone gives 182.939 meV against the 248.520 meV SCF gap. For 327 isolated model states within 1 eV of the Fermi level with neighboring bands more than 0.5 eV away, the MAE against central EIGENVAL slopes falls from 0.6965 eV/Å with the smooth one-shot LOCPOT to 0.04265 eV/Å with the supercell PAW vertex.
* In H₃S the Γ transverse displacement H₂ along +x, H₃ along −x is odd under inversion. First-order splittings within a same-parity multiplet vanish. The finite SCF gaps at 0.010 Å are 0.630 and 4.387 meV for bands 2–4 and 5–6. The corresponding converged one-shot values are 0.5925 and 4.435 meV. Small residual linear predictions up to 0.0146 meV are numerical symmetry breaking. Dividing the finite Γ gaps by the displacement would conflate linear and higher-order effects.
* The independent linear H₃S check uses the 221.888 meV optical mode at q = (½,0,0). The fifth band at k = (¼,0,0) and its time reverse fold into an isolated degenerate pair in the doubled cell. A unit Cartesian pattern proportional to e/√M alternates along the first lattice vector. The linear gap is twice the amplitude times the coupling magnitude. Halving the distortion to 0.005 Å changes the SCF slope by 0.00085 eV/Å. Its smooth SCF slope is 3.04037 eV/Å versus 3.31855 eV/Å from the full gap. The explicit pattern, bands and all four signed gaps are in the H₃S JSON.

The net change in the splitting is one check of the PAW terms. λ also contains interference between the complex smooth and nonlocal matrix elements. At 24³ and 20 mRy the decomposition is

| Material | Smooth squared | PAW correction squared | Cross term | Total λ |
|---|---:|---:|---:|---:|
| MgB₂ | 1.718324 | 0.463331 | -0.442857 | 1.738798 |
| H₃S | 3.689367 | 3.511616 | -6.300425 | 0.900557 |

## Phonons and analytical softening

Symmetry reduction leaves four signed displacements per material for the OMat24 force constants. These are frozen backbone energy gradients. A separate ±0.020 Å check changes the mode energies by at most 0.0582 meV for MgB₂ and 0.0906 meV for H₃S. We subtract net force drift, average equivalent origins, symmetrize the Hessian and project out rigid translations at Γ. Both model meshes have positive nontranslational frequencies. The comparison sorts energies within each q and omits only the three Γ translations.

| Material | Mean absolute error (meV) | Selected Γ mode | OMat24 (meV) | DFPT (meV) |
|---|---:|---|---:|---:|
| MgB₂ | 1.173 | E₂g | 60.780 | 73.213 |
| H₃S | 11.484 | Upper optical triplet | 211.051 | 205.230 |

The diagnostic projects CᵀH⁻¹C onto mass-normalized displacement directions and divides by the squared OMat24 mode frequency in consistent units. H is the constrained variational Hessian. C differentiates the variational gradient at fixed shift relative to the geometry-dependent trial. The analytical mixed derivative includes the frozen backbone feature response. A ratio exceeding one compares curvatures of two different energy models. It does not by itself imply instability of the OMat24 phonon.

At 24³ and 20 mRy the following correlations compare the diagnostic to λ by averaging each degenerate multiplet before computing the correlation.

| Material | Γ groups | Γ Pearson r | Γ Spearman ρ | All q groups | All q Pearson r | All q Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|
| MgB₂ | 4 | 0.383 | -0.200 | 44 | 0.577 | 0.734 |
| H₃S | 3 | 0.659 | 0.500 | 60 | 0.313 | 0.507 |

At Γ, the MgB₂ E₂g ratio is 0.1105. The three H₃S triplet means in ascending frequency order are 1.991, 0.385 and 0.571. Γ has too few distinct multiplets for a predictive correlation claim. Across q, optical ranks start at four and can change character at crossings. A multiplet straddling that cutoff is excluded. Symmetry-related points are not independent.

## Implementation and interpretation

1. The fixed input is `PxD-World-v21-PAWBasis-DFT1616.pt`, SHA-256 `fdd20fa67183ee2a3ca4049de168ec237d79227e82446ddf680ce3ddbbce7b7a`. Geometry and masses match the two Route A inputs. VASP 6.3.2 uses the same PAW_PBE datasets as the v2.1 density protocol, Mg_pv/B and S/H, at 520 eV. The H potential is the standard training variant. Hard-PAW convergence under pressure remains untested. The QE reference uses its own pseudopotentials. ISYM = −1, ISPIN = 1, no SOC, LREAL false, LASPH true, LMAXMIX = 6, ISMEAR = 0, SIGMA = 0.15 eV, EDIFF = 10⁻⁸ eV and 16 bands define the primitive runs. Electronic smearing in the EPC sum is varied independently at each run's fixed VASP Fermi level.
2. Each home-cell Cartesian derivative uses both displaced 96³ densities from the GPU, 18 frames in MgB₂ and 24 in H₃S. The periodic Hartree kernel is 4πe²/G² with a positive electron-number density. PBE uses the discrete variational derivative of the spin-unpolarized energy, including the displaced partial core and the gradient-divergence term. The translated POTCAR local table restores the attractive ionic Coulomb pole. Only the Hartree term is linear in the density. The control uses [VASP LVTOT](https://vasp.at/wiki/LVTOT) with LVHAR false.
3. All Fermi-surface orbitals come from one equilibrium WAVECAR per run. The smooth-only sum needs no displaced electronic solves. For the corrected vertex, 84 auxiliary fixed-charge, single-twist supercell calculations probe the PAW operator for both signs and both branches. Their orbitals do not enter the Fermi sums. Atomic on-site occupancies come from ICHARG = 12. They are held fixed in the ICHARG = 11 probes, so self-consistent on-site occupation response remains missing.
4. In the pseudo basis H = T + V + PDP† and S = I + PQP†. The POTCAR supplies the reciprocal projectors P and overlaps Q. We recover each real symmetric D from the overdetermined equations P(D − εQ)P†c = (ε − T − V)c, using the absolute VASP potential. We reject inaccurate high empty states by their residual outside the projector span, check rank, and compare with the printed first-ion OUTCAR block. The largest retained-state residual norm is 0.704 meV or less. The largest first-ion discrepancy is 0.517 meV or less at 1 meV print precision. This numerical inversion needs no fit to EPC or splitting data. Projector translations are analytical. Central strength differences and the potential use the same gauge. The correction uses dH − (εₘ + εₙ)dS/2, a Hermitian on-shell convention. Off shell this pseudo-Hamiltonian vertex may differ from the all-electron transformation. See [Engel et al., Phys. Rev. B 101, 184302](https://doi.org/10.1103/PhysRevB.101.184302).
5. With displacement phase exp(+2πiq·R), translated grid blocks are summed with exp(−2πiq·R). Bloch phases retain reciprocal wraps. The zero-point amplitude is ℏ/√(2Mℏω) in Å, with mass-weighted unit eigenvectors. Both electronic legs use |ε − EF| ≤ 5σmax. The per-spin DOS uses all bands and the same Gaussian exp[−(E/σ)²]/(√πσ). For mode energy Ω = ℏω, the stored stick area A is Σ|g|²δδ/(Nk Nq N(EF)). The mode λ is 2Nq A/Ω and the total λ is its q average summed over branches. The logarithmic mean and RMS energy use λ weights. The full Allen–Dynes expression includes f₁ and f₂ at μ* = 0.10. Its reduced counterpart is stored separately. Isotropic harmonic estimates omit anharmonicity and multiband gap anisotropy.

## Files and reproduction

[Summary](summary.json) · [MgB₂ results](mgb2_epc.json) · [H₃S results](h3s_epc.json) · [Reciprocity and integration audit](transition_audit.json) · [PAW metric check](projector_audit.json) · [CUDA parity](gpu_parity.json)

The per-system JSON includes each branch, mode-resolved λ, discrete α²F areas, dimensions, EF, density checks, optical controls and input digests. The [transition archives](g/) contain the complex full and local matrix elements in eV, zero-based (iq, ik, jk, n, m), electronic energies, broadening weights and mode masks. Omitted Γ translations are stored as zero with an explicit mask. [Phonon files](phonons/) retain the eigenvectors, force constants and direct DFPT mode tables. [Figure data](source_data/) contain the sampled potential grids. Raw VASP files and licensed potentials stay on the cluster.

Across 2,756,607 active complex matrix elements the maximum reciprocity error was 1.33e-15 eV. The maximum independently recomputed λ error was 6.04e-14. The 8³ CUDA vs NumPy comparison agreed within 3.27 × 10⁻¹⁵ eV. [Test log](pytest_final.log) and [focused tests](pytest_realspace.log) record the local runs.

From the repository root, run the offline checks and redraw the comparison with

```powershell
python scripts/verify_supercond_epc.py
python scripts/plot_supercond_epc.py
python -c "import torch,pytest; torch.serialization.add_safe_globals([slice]); raise SystemExit(pytest.main(['-q','tests','--disable-warnings']))"
```

The remote experiment is `/path/to/hpc_home/running/PxD_EPC/pxd_world_v21_supercond`. Its original v2.1 sources were copied from the sibling training run before adding the new modules. Keep the checkpoint and Route A siblings in place. A fresh run uses those sources and the same cluster environment, including the external frozen OMat24 checkpoint. The [scheduler instructions](RUN.md) document the order and job IDs.
