# PxD-World v2.2 superconducting benchmark

**The analytical NC vertex passed the MgB₂ splitting test with zero displaced DFT inputs. Dense sampling removed most of the Γ overweighting. Paired training did not give SCF a consistent advantage over the frozen trial on the two target materials.** The remaining errors matter for quantitative predictions, especially in H₃S.

[Checkpoint](PxD-World-v22-Paired-SADL.pt) · [Verified summary](summary.json) · [MgB₂ spectrum](mgb2_dense_epc.json) · [H₃S spectrum](h3s_dense_epc.json) · [Reproduction and equations](RUN.md)

## Dense electronic and phonon sums

Both model arms use the same v2.2 SCF deformation potential, the same analytical Kleinman–Bylander (KB) operator and the same NC electronic states. Only the frequencies and eigenvectors change. The ML arm uses frozen OMat24 forces. The DFPT arm uses the complex dynamical matrices from the archived PAW calculation. The QE rows use that calculation’s own electron–phonon couplings. All rows use a 20 mRy electronic Gaussian, μ* = 0.10, and the Allen–Dynes formula with both correction factors.

| Material | q grid | Vertex and phonons | λ | ωlog (K) | Tc (K) |
|---|---|---|---:|---:|---:|
| MgB₂ | 6×6×4 | PxD + ML | 0.676625 | 708.489 | 23.366 |
| MgB₂ | 6×6×4 | PxD + DFPT | 0.683051 | 706.630 | 23.879 |
| MgB₂ | 6×6×4 | QE DFPT direct | 0.647318 | 706.758 | 20.698 |
| H₃S | 6×6×6 | PxD + ML | 1.645424 | 1551.317 | 217.651 |
| H₃S | 6×6×6 | PxD + DFPT | 6.557099 | 465.772 | 248.981 |
| H₃S | 6×6×6 | QE DFPT direct | 6.278727 | 473.890 | 243.378 |

With DFPT phonons, MgB₂ is high by 5.52% in λ and 3.18 K in Tc. H₃S is high by 4.43% in λ and 5.60 K in Tc. The hybrid arm controls for phonons, but the comparison still includes NC versus PAW electronic structure, the transfer of the PAW-trained density response, and real-space interpolation. The agreement of a single integrated number does not establish mode-resolved accuracy.

![Cumulative coupling, smearing sensitivity and optical response errors](supercond_v22_dense_comparison.png)

**Figure.** The columns show MgB₂ and H₃S at a = 2.98 Å, respectively. (a) and (b) accumulate the dimensionless λ from the lowest phonon energies to the energy shown at 20 mRy. (c) and (d) vary the Gaussian width at fixed q and k grids. The dotted vertical line marks 20 mRy. Teal circles denote v2.2 with ML phonons, blue squares use DFPT phonons and dashed orange triangles use direct QE couplings. The upper panels use the same line colors without markers. (e) and (f) compare the relative L² error in the valence-density derivative and the absolute relative gap error against independent NC QE controls. Gray, slate and teal bars show the frozen trial, v2.1 SCF and v2.2 SCF. [Plot script](../../scripts/plot_v22_supercond.py) reads the archived spectra and [reference arrays](phonons/).

## What the zero-probe count covers

The predictor uses **one equilibrium `pw.x` SCF per material**. The same files are reused for all model versions, supercells and phonon arms. The two prediction paths use **zero displaced DFT probes**. There were also four independent QE validation SCFs, one positive and one negative optical displacement for each material. The original VASP optical labels enter a separate density audit. No displaced reference density, potential or eigenvalue enters the prediction. DFPT phonons are an explicitly hybrid diagnostic. Training used existing paired labels on other materials.

All four original Route A pseudopotentials were PAW. The NC calculations use QE 7.6 and scalar-relativistic PBE PseudoDojo UPF 2 files. The full 12³ wavefunction meshes contain 1,728 k points per crystal. The 24³ integration energies come from diagonalizing the fixed equilibrium Hamiltonian, with no additional SCF. At overlapping k points the largest differences from QE within 3 eV of the Fermi level are 0.298 meV in MgB₂ and 0.259 meV in H₃S. [Electronic checks](qe/README.md) document higher empty-band outliers and the original binaries, inputs, cutoff energies and pseudopotential digests.

The model supplies the **deformation** response without its PAW atomic superposition. We add the rigid NC atomic derivative, compute the Hartree response, take the PBE directional derivative around the equilibrium QE valence plus nonlinear core, and add the analytical ionic derivative. Wigner–Seitz folding uses the closest real-space image of each voxel relative to each displaced atom, splitting equal-distance weights. The nonlocal derivative is evaluated on both sides of each overlapping pair of projectors, directly at k+G and k′+G′. Scalar NC removes the PAW overlap and occupation-dependent one-center probes.

## Optical controls and transfer

Each displacement amplitude is 0.010 Å. MgB₂ uses opposite in-plane B motion and the Γ σ doublet, bands 7–8 in NC indexing. H₃S uses an alternating optical pattern at q = (½,0,0) and the folded pair from band 5 at k = (±¼,0,0). The first-order Γ splitting of the earlier H₃S odd transverse displacement vanishes by symmetry. The two percentage errors in the table use the corresponding **NC optical pattern**, with sign retained for the gap. All model columns use the 2³ response supercell.

| Material | Model | ∂ρ/∂u L² error | Local gap (meV) | Local + KB (meV) | QE SCF (meV) | Gap error |
|---|---|---:|---:|---:|---:|---:|
| MgB₂ | v2.1 SCF | 11.195% | 211.223 | 255.609 | 251.549 | +1.61% |
| MgB₂ | v2.2 frozen | 11.247% | 211.351 | 255.736 | 251.549 | +1.66% |
| MgB₂ | v2.2 SCF | 11.401% | 211.823 | 256.209 | 251.549 | +1.85% |
| H₃S | v2.1 SCF | 18.113% | 50.341 | 57.563 | 61.544 | −6.47% |
| H₃S | v2.2 frozen | 18.595% | 57.030 | 64.252 | 61.544 | +4.40% |
| H₃S | v2.2 SCF | 17.771% | 43.964 | 51.186 | 61.544 | −16.83% |

MgB₂ passes the 3% target. The new SCF response improves H₃S’s global NC density derivative but worsens its particular band-pair matrix element. The atomic response alone predicts 301.573 and 71.951 meV. Substituting the held-out QE density derivatives into the same operator gives 251.648 and 61.540 meV, within 0.04% of both SCF gaps. This last diagnostic uses displaced densities and is excluded from the zero-probe results. See [independent response checks](qe/response_v21_v22.json).

The original **VASP** diagnostic uses primitive Γ patterns for both systems, the original PAW atomic superposition and the full CHGCAR grid. The H₃S displacement differs from the NC folded test above.

| Material | v2.1 SCF ∂ρ/∂u | v2.2 SCF ∂ρ/∂u | Frozen ∂ρ/∂u | v2.2 SCF equilibrium L¹ | Frozen equilibrium L¹ |
|---|---:|---:|---:|---:|---:|
| MgB₂ | 6.696% | 6.983% | 6.733% | 0.483% | 0.507% |
| H₃S | 13.385% | 12.083% | 11.837% | 3.518% | 3.478% |

## Sampling and stability

For the same 2³ density response and DFPT phonons, reducing **only** the q quadrature to 2³ changes MgB₂ λ from 0.68305 to 1.48847. The Γ contribution on the full mesh is 0.03229. The 73.213 meV doublet contributes 0.03217 compared with QE’s 0.03070. The ML doublet remains too soft at 60.773 meV. The available hydride force checkpoint had seen the H₃S test structure, so both ML arms use frozen OMat24. The sorted full-grid phonon MAEs are 0.732 and 11.554 meV. [Phonon checks](phonons/README.md) include independent reconstruction of the force constants.

**H₃S is at 201–205 GPa** for the 2.98 Å cubic parameter. The VASP pressure is 201.230 GPa, NC QE gives 202.553 GPa, and the archived dense PAW QE calculation gives 204.656 GPa. The 175 GPa directory name is historical.

The 6³ direct H₃S grid has positive nontranslational frequencies. The star of 12 points at 18.922 meV alone contributes 2.59376 to the hybrid λ and 2.39509 to QE’s λ. Below 40 meV, the ML, hybrid and QE contributions are 0.05325, 3.95426 and 3.72735. The finer 24³ QE `matdyn.x` interpolation contains **19 imaginary modes at 19 of 413 irreducible q points**, reaching −593.7015 cm⁻¹. Three residual acoustic translations at Γ are excluded by rank. No other frequencies have been discarded or reflected. H₃S’s large direct-grid Tc is a harmonic mesh comparison. The instability and sampling sensitivity prevent a claim of physical convergence.

The largest commensurate-fold discrepancy for the primary cells is 2.60×10⁻¹³ eV/Å. The maximum q/−q conjugation error of the weighted Cartesian tensors is 8.27×10⁻¹⁴ Å⁻². The [local verifier](../../scripts/verify_v22_supercond.py) independently contracts the saved tensors with both phonon sets and checks every 20 mRy mode.

### Sensitivity of v2.2 λ

The first three columns below change q integration at fixed density response. The last two separately vary k sampling or the size of the response supercell. The electronic widths and force constants are held fixed. Changes in the last column are relative to the primary dense result.

| System and phonons | q = 2³ | q = 3×3×2 or 3³ | Dense q | Dense q, direct k = 12³ | Dense q, larger cell |
|---|---:|---:|---:|---:|---:|
| MgB₂ ML | 1.87892 | 0.99685 | 0.67662 | 0.68026 | 0.67600 (−0.09%) |
| MgB₂ DFPT | 1.48847 | 0.81411 | 0.68305 | 0.68947 | 0.68354 (+0.07%) |
| H₃S ML | 0.94504 | 1.49181 | 1.64542 | 2.12132 | 1.66643 (+1.28%) |
| H₃S DFPT | 1.26103 | 2.68021 | 6.55710 | 9.02044 | 6.67261 (+1.76%) |

The larger response cells are 3×3×2 for MgB₂ and 3³ for H₃S. Even with this check, increasing the density supercell and increasing the q grid are distinct tests. For H₃S with DFPT phonons, changing the broadening from 15 to 25 mRy lowers λ from 7.136 to 6.107. The corresponding QE values are 6.814 and 5.858. In MgB₂, the independent v2.1 NC control already gives λ = 0.68312 with DFPT phonons, close to v2.2. The main improvement over the earlier 2³ audit comes from sampling.

## Paired fine-tuning

The [training log](training.json) records 32 epochs, 2,048 optimizer steps and 2,419.69 s on one L40. Epoch 32 minimized the prespecified validation objective. The frozen backbone and trial, eight-shell QR basis, and zero-parameter decoder are unchanged. Of the 93,278 SCF parameters passed to AdamW, 93,144 values changed. The trial auxiliary loss weight is zero. The paired deformation-field loss uses identical voxel coordinates on each pair, with a 0.01-weight polar susceptibility SADL loss. [Training details](TRAINING.md) describe the exact objective and the training IDs.

Training used 24 CaH₆/LaH₁₀ periodic perturbations and 512 ambient DFT-1616 replay structures. The 12 validation perturbations use the same reference frames as training. Ambient strain pairs sharing blind material IDs were excluded. The sampled validation error in deformation-density differences fell from 0.60657% to 0.16431% of the electron count, compared with 0.61751% for the frozen trial. The table of target-material optical controls above shows why this improvement cannot be extrapolated to all density derivatives.

### Blind density accuracy

The canonical [bench500](bench500.json) manifest contains 578 material pairs. [Pert100](pert100.json) contains 100 of the perturbed structures with its own reference-header normalization. The entries are mean per-material full-grid L¹ errors, expressed as percentages. Redistribution measures the paired change in volume-weighted density on the common fractional grid, normalized by electron count.

| Model | Reference 578 | Perturbed 578 | Redistribution 578 | Pert100 |
|---|---:|---:|---:|---:|
| v2.1 SCF | 0.346204% | 0.387665% | 0.192840% | 0.371066% |
| v2.2 frozen | 0.354525% | 0.395319% | 0.194709% | 0.377354% |
| v2.2 SCF | 0.352411% | 0.393112% | 0.193128% | 0.377599% |

All 1,156 SCF solves converged. SCF reduced perturbed density error for 374 of 578 cases and redistribution error for 377 of 578. It reduced error on 59 of the 100 pert100 cases, although the mean slightly favored the trial. Both v2.2 blind means meet the 0.45% target. The parent v2.1 retains the lower mean density errors. The selected checkpoint and the frozen-trial comparison were kept unchanged after scoring.

The independent [full-grid hydride audit](hydride_validation.json) on the 12 validation perturbations gives a paired error of 0.166675% of electron count for v2.2 SCF, 0.630632% frozen and 0.620198% for v2.1 SCF. The polar features from the packed training code agree with the native implementation to 2.91×10⁻⁶ relative L² on the audited pair. The SADL gradient norm on SCF parameters was 1.415. This verifies that the regularizer reaches the SCF weights. The training run changes multiple loss terms together, so it does not isolate the effect of SADL alone.

## Verification files

[All 279 tests passed](pytest_final.log) with 23 warnings. The [benchmark verification log](verification.log) covers the primary and larger cells, both model versions and both electronic branches. [Training verification](training_validation.json) contains the checkpoint comparison and blind aggregates. [SHA256SUMS](SHA256SUMS) covers the retained files. See [RUN.md](RUN.md) for commands, job IDs, the raw-data location and numerical conventions.
