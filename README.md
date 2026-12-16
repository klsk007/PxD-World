# PxD-World · Variational Self-Consistent Multipole Potential & Demand–Supply Electro-Atomic World Model (`v0.3.0`)

[![arXiv](https://img.shields.io/badge/arXiv-2612.24987-b31b1b.svg)](https://arxiv.org/abs/2612.24987)

> **Paper**: Xin Chen, *Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models*, [arXiv:2612.24987](https://arxiv.org/abs/2612.24987) (2026).

**True test-time variational self-consistent field (`PxD-SCF-v1`, $\nabla_{\mathbf{c}}\mathcal{E}(\mathbf{R}, \mathbf{c}^*) = \mathbf{0}$) + $O(3)$-equivariant susceptibility supply–demand geometry (`PxD-SADL`).**

---

## What's New in `PxD-World` (`v0.3.0`)

1. **True Variational Self-Consistent Multipole Potential (`variational_scf.py`, `PxDSCFModel` / `PxDWorldModel`)**:
   - Breaks **inference-time static weights** by minimizing a strictly $\eta_{\min}$-strongly convex, $C^2$-cutoff-smooth, supercell-extensive $O(3)$-equivariant multipole energy functional $\mathcal{E}_{\mathrm{tot}}(\mathbf{R}, \mathbf{c}_0 + \boldsymbol{\delta})$ across all $147N$ natural-parity electronic degrees of freedom ($\ell = 0 \dots 6$, 3 radial shells) at every geometry $\mathbf{R}$:
     $$\mathbf{c}^*(\mathbf{R}) = \arg\min_{\mathbf{c}} \mathcal{E}_{\mathrm{tot}}(\mathbf{R}, \mathbf{c}), \qquad \mathbf{r}_{\mathrm{SCF}}(\mathbf{c}^*) \equiv \nabla_{\mathbf{c}} \mathcal{E}_{\mathrm{tot}}(\mathbf{R}, \mathbf{c}^*) = \mathbf{0}$$
   - Combines Schur-lemma $3\times 3$ SPD radial-shell chemical hardness, cancellation-free nonlinear anharmonic Pauli/XC saturation, symmetric & antisymmetric $C^2$ directional covalent bond-multipole couplings, and polarization-catastrophe-free positive-semidefinite reciprocal-space Yukawa/Thomas–Fermi Hartree electrostatics.
   - **Exact Hellmann–Feynman Theorem & Implicit Sternheimer Differentiation**: Preconditioned Polak–Ribière+ nonlinear CG converges 100% of megabar hydride validation structures in `3.0` iterations (`residual ~ 6.1e-7` in FP32 production; `< 1e-13` in standalone FP64 tests), using **zero** backward PCG solves during inference (standalone FP64 forces/virial stress match re-converged SCF finite differences to `< 2.3e-10 eV/Å` and `< 1.0e-11 eV/Å³`) and **one** first-order Sternheimer PCG solve during force training (`4.4e-10 eV/Å²` analytical DFPT phonon softening Hessian accuracy).
2. **$O(3)$-Equivariant Susceptibility Supply–Demand Geometry (`sadl.py`, `SusceptibilitySADLLoss`)**:
   - Breaks **training-time static regularization weights** via an $O(3)$-equivariant physical adaptation of Demand–Supply Geometry (*SADL*, arXiv:2611.21596): Cholesky/triangular-solve log-volume excitation $k_{\mathrm{exc}}$ and Landauer–CCA transmission $k_{\mathrm{tr}}$ ($C^\infty$-smooth across 3-fold cubic degeneracies), preserving space-group zero modes and $\Gamma$-point IR-active uniform dipolar polarization (`center=False` on reference-differenced `1o` susceptibilities).
   - Eliminates hidden polar susceptibility rank-1 collapse (`pol_erank: 1.45 → 4.04`, **`2.78×`**) under a one-sided adaptive gate $[\log((q+\epsilon)/(k+\epsilon))]_+^2$.

### Generation-by-Generation Megabar Hydride VASP DFT Benchmark (Within-Group Validation Used for Model Selection: 36 Val Crystals; 18 Full-Grid `CHGCAR`s)

| Held-Out Within-Group Validation Metric | `v0.1.0` (`PxD-ERC-Hyd81.pt`) | `PxD-EPC-Hyd81-SADL.pt` (Unrolled + SADL) | `PxD-SCF-Hyd81-SADL.pt` (`frozen_trial`, 0-iter) | **`PxD-SCF-Hyd81-SADL.pt` (`converged` True SCF)** | `PxD-SCF (no SADL)` (`converged` Ep 8) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Force MAE** (`meV/Å`) | `19.82` | `19.08` | `18.25` | `18.16` | **`18.13`** |
| — $\mathrm{CaH_6}$ / $\mathrm{H_3S}$ / $\mathrm{LaH_{10}}$ Force MAE | `20.55 / 19.65 / 19.26` | `15.91 / 18.40 / 22.95` | `15.59 / 18.11 / 21.05` | `15.44 / 17.72 / 21.32` | `15.39 / 17.66 / 21.33` |
| **Paired Force Difference $\Delta\mathbf{F}$ MAE** (`meV/Å`) | `19.59` | `19.03` | `18.21` | `18.10` | **`18.07`** |
| **Optical Phonon Secant Stiffness MAE** (`eV/Å²`) | — | `0.3324` | `0.2933` | `0.2999` | `0.3080` |
| **Full-Grid Valence Deformation Density $E_\rho$** (`%` of $N_e$) | `0.952%` | `0.6028%` | `2.1044%` | `0.5510%` (`-73.8%` vs frozen) | **`0.5494%`** |
| — $\mathrm{CaH_6}$ / $\mathrm{H_3S}$ / $\mathrm{LaH_{10}}$ $E_\rho$ | `0.700% / 1.285% / 0.869%` | `0.549% / 0.611% / 0.648%` | `1.65% / 2.35% / 2.31%` | `0.501% / 0.560% / 0.591%` | `0.495% / 0.556% / 0.598%` |
| **Paired Charge Redistribution $E_{\Delta, N_e}$** (`%`) | `0.416%` | `0.3062%` | `0.6093%` | **`0.2931%`** (`-51.9%` vs frozen) | `0.2939%` |
| **Paired Relative Redistribution $E_{\Delta, \mathrm{rel}}$** (`%`) | `22.17%` | `16.51%` | `32.65%` | `15.85%` | **`15.74%`** |
| **Energy MAE** (`meV/atom`) | **`2.22`** | `2.39` | `3.61` | `2.43` (`-32.7%` vs frozen) | `2.36` |
| **Virial Stress MAE** (`GPa`) | `0.408` | **`0.400`** | `0.593` | `0.413` (`-30.3%` vs frozen) | `0.409` |
| **Fermi-Level DOS $N(E_F)$ MAE** (`states/eV/atom`) | `0.0201` | `0.0225` | `0.0190` | **`0.0190`** | `0.0191` |
| **Polar Susceptibility Effective Rank `pol_erank`** | — | `3.360` *(no-SADL: `1.386`)* | — | **`4.038`** (`2.78×`) | `1.451` |

Archived checkpoints & verified SHA-256 digests:
- [`checkpoints/PxD-SCF-Hyd81-SADL.pt`](checkpoints/PxD-SCF-Hyd81-SADL.pt) — `a98074e952805be27508881b45f423751ecfef27e103699831dfddf9e0eb42f2`
- [`checkpoints/PxD-EPC-Hyd81-SADL.pt`](checkpoints/PxD-EPC-Hyd81-SADL.pt) — `1bdd07725c69ebf3f26a774fa75fb1814a70040c27a30da9965b6fa50fb696dd`
- Full JSON archives: [`benchmarks/hydride_117_plan_b_scf/`](benchmarks/hydride_117_plan_b_scf), [`benchmarks/hydride_117_sadl_ablation/`](benchmarks/hydride_117_sadl_ablation).

---

## Motivation: Why One-Way `Potential → Density` Is Not Enough for Hydride Superconductors

In high-pressure hydride superconductors ($\mathrm{LaH_{10}}$, $\mathrm{H_3S}$, $\mathrm{CaH_6}$, $\mathrm{YH_9}$ at $100\text{–}300\ \mathrm{GPa}$), strong electron–phonon coupling (EPC) is inherently **closed-loop**:

1. Displacing H cage atoms along an optical phonon mode $\Delta\mathbf{R}$ triggers pronounced non-local valence charge redistribution $\Delta\rho(\mathbf{r})$ (Fermi-surface nesting, $s\text{–}d$/$p\text{–}s$ covalent bond reorganization, and metallic Thomas–Fermi screening).
2. By the Hellmann–Feynman theorem and density functional perturbation theory (DFPT), this electronic rearrangement $\partial\rho(\mathbf{r}) / \partial\mathbf{R}$ **feeds back directly into the restoring forces**, softening optical phonon branches (Kohn anomalies), shaping anharmonic double-well potentials (SSCHA quantum nuclear motion), and driving structural phase transitions.

Standard universal potentials (`R → E, F`) lack explicit supervision on $\rho(\mathbf{r})$ and $\Delta\rho(\mathbf{r})$, while upstream `PxD-Bridge` (`R → EqV3 → Bridge → Decoder → ρ(r)`) is **one-way**—its predicted charge density has no causal pathway back to energy, forces, or stress.

---

## Closed-Loop `PxD-EPC` Architecture (`R ↔ ρ ↔ E, F, σ`)

`PxD-EPC` closes the physical loop while strictly preserving **exact energy conservation** ($\mathbf{F}_I = -\nabla_{\mathbf{R}_I} E_{\mathrm{tot}}$), **analytical virial stress** ($\boldsymbol{\sigma} = \frac{1}{\Omega}\frac{\partial E_{\mathrm{tot}}}{\partial \boldsymbol{\varepsilon}}$), **full $O(3)$ equivariance** ($SO(3)$ rotations + spatial inversion + permutation), and **exact step-0 warm-start identity** from pretrained `PxD-Bridge-Uni` (`DFT-1616`) / `FlowRefiner` + `EqV3 OMat-G` checkpoints:

$$E_{\mathrm{tot}}(\mathbf{R}) = E_{\mathrm{base}}(\mathbf{R}) + \Delta E_{\mathrm{epc}}\!\left(\mathbf{R},\, \mathbf{h}_1(\mathbf{R}),\, \mathbf{c}_\rho(\mathbf{R})\right) + E_{\mathrm{screen}}\!\left(\mathbf{R},\, q(\mathbf{R}),\, \mathbf{p}(\mathbf{R}),\, k_{\mathrm{TF}}(\mathbf{R})\right)$$

Differentiating $E_{\mathrm{tot}}(\mathbf{R})$ analytically with respect to atomic coordinates $\mathbf{R}_I$ yields the exact conservative force:

$$\mathbf{F}_I = -\frac{\partial E_{\mathrm{tot}}}{\partial \mathbf{R}_I} = \mathbf{F}_{\mathrm{base}, I} - \left.\frac{\partial (\Delta E_{\mathrm{epc}} + E_{\mathrm{screen}})}{\partial \mathbf{R}_I}\right|_{\mathbf{c}_\rho} - \sum_{J} \underbrace{\frac{\partial (\Delta E_{\mathrm{epc}} + E_{\mathrm{screen}})}{\partial \mathbf{c}_{\rho, J}}}_{\text{Effective local potential } V_{\mathrm{eff}, J}} \cdot \underbrace{\frac{\partial \mathbf{c}_{\rho, J}(\mathbf{R})}{\partial \mathbf{R}_I}}_{\text{Charge-density phonon response}}$$

### Key Modules (`src/pxd_epc/`, `v0.2.0`)

- **`graph.py` (`DifferentiableCrystalGraph`, `ProbeMesh` & `minimum_image_displacement`)**:
  Autograd-connected periodic neighbor graphs with deterministic edge ordering, exact wrapped-atom Euclidean `ProbeMesh` cutoff search in arbitrary triclinic lattices, and unimodular **LLL-reduced Voronoi minimum-image displacement** (`minimum_image_displacement`) avoiding skewed-cell fractional-rounding errors.
- **`backbone.py` (`EqV3DifferentiableBackbone` & `StandaloneDualParityBackbone`)**:
  Removes the `.detach()` / `@torch.no_grad()` bottleneck in dual-parity $(X^+, X^-)$ extraction so live first- and second-order gradients flow seamlessly from $E_{\mathrm{tot}}$ through $(X^+, X^-)$ back to atomic positions $\mathbf{R}$ and lattice strain $\boldsymbol{\varepsilon}$. Supports frozen, top-$k$ block unfreezing, or domain-finetuned EqV3 checkpoints, plus a self-contained pure-PyTorch/`e3nn` dual-parity backbone for standalone testing and lightweight distillation.
- **`screening.py` (`ScreenedHartreeLayer`)**:
  Differentiable reciprocal-space Yukawa / Thomas–Fermi metallic dielectric solver ($\varepsilon(\mathbf{G}) = 1 + k_{\mathrm{TF}}^2 / G^2$, where $k_{\mathrm{TF}}$ is dynamically predicted from electronic scalar states) with strict unit-cell charge neutrality ($\sum_I q_I = 0$), **supercell-extensive continuous isolated single-source self-energy subtraction**, and $C^1$-smooth raised-cosine $G$-taper for smooth virial stress derivatives.
- **`flow_epc.py` (`ScreenedFlowBridge` & `NativeMultipoleDecoder` / `EdenMultipoleDecoderWrapper`)**:
  Couples $(\Phi_I, \mathbf{E}_I)$ into every Heun/RK2 velocity evaluation of the deterministic SCF ODE (`h_0 → h_1`) with small non-zero field-injection receivers (`q_proj = 0, p_proj = 0` for exact step-0 identity while unlocking step-1 screening gradients), then projects onto atom-centered $\ell = 0 \dots 6$ spherical-harmonic deformation density multipoles $\mathbf{c}_\rho \in \mathbb{R}^{N \times 3 \times 49}$ and real-space grids $\Delta\rho(\mathbf{r})$.
- **`epc_functional.py` (`EPCFunctionalHead` & `FermiDOSHead`)**:
  Constructs strictly $O(3)$-invariant on-site multipole reorganization spectra and **directional bond-projected multipole couplings** $B_{IJ, c, \ell} = \sum_m c_{J, c, \ell m} Y_{\ell m}(\hat{\mathbf{r}}_{IJ})$ (with optional `epc_use_latent=False` pure density-multipole mode), alongside an optional Fermi-level DOS head $N(E_F)$.
- **`model.py` (`PxDEPCModel` & `PxDEPCCalculator`)**:
  Drop-in ASE `Calculator` compatible with **`phonopy`**, **`python-sscha`**, and high-pressure enthalpy relaxation, featuring full stale-property cache clearing across partial density/force queries (`get_deformation_density()`), counterfactual `disable_screening=True` evaluation, `PxDEPCModel.from_checkpoint(...)` with full 14-field forward-config (including legacy default expansion & frozen `eqv3_finetuned` preservation) and SHA-256 provenance verification, and **exact VJP force attribution** (`decompose_forces=True`, with exact second derivatives $\partial\mathbf{F}_{\mathrm{comp}}/\partial\theta$ and $\partial\mathbf{F}_{\mathrm{comp}}/\partial\mathbf{R}$) separating `forces_coeff_feedback` ($-\sum_J \frac{\partial E}{\partial \mathbf{c}_{\rho,J}}\frac{\mathrm{d}\mathbf{c}_{\rho,J}}{\mathrm{d}\mathbf{R}_I}$), `forces_screen_feedback`, `forces_latent_electronic`, and `forces_epc_direct`.
- **`vasp_io.py` & `trainer.py` (`AsymmetricEPCTrainer`)**:
  Native support for high-pressure hard-PAW `POTCAR`s (`H_h`, `La`, `Y_sv`, `Ca_sv`) SAD subtraction, force-consistent electronic free energy (`TOTEN`) extraction, strict `OUTCAR`/`CHGCAR`/multi-frame manifest prechecks, strict `train / val / test` split isolation & decoupled shuffle/probe RNG streams, unbiased with-replacement voxel importance sampling, and **same-parameter bidirectional paired perturbation training** ($\mathcal{L}_\rho + \mathcal{L}_{\Delta\rho} + \mathcal{L}_{\Delta F}$).
- **`wannier_epw.py` (`EquivariantWannierHead` & GPU-capable `PxD-EPW` Engine, `v0.2.0`)**:
  Predicts real-space atom-projected Wannier Hamiltonians $H_{mn}(\mathbf{R})$ up to $f$-shells ($\ell \in \{0, 1, 2, 3\}$) in Wannier90's zero-iteration Löwdin symmetric-orthonormalized spherical-harmonic gauge (`num_iter = 0`, check gauge continuity across displacements), with exact conjugate-$\mathbf{R}$ Hermiticity $H(+\mathbf{R}) = H(-\mathbf{R})^\top$, query-subset $\mathbf{R}$ invariance, $C^1$ `tb_cutoff` boundary continuity, VASP `mlwf.F` `[-0.5, 0.5)` lattice-shift unwrapping (`canonicalize_vasp_hr_to_poscar`), **self-consistent electron-counting Fermi-level determination (`solve_fermi_level`, zero DFT $E_F$ input required on blind structures & invariant to global electrostatic shifts)**, differentiable Bloch `eigh` band/velocity solver, and device-resident tensor calculations of Eliashberg $\alpha^2 F(\omega)$, $\lambda$, $\omega_{\log}$, strong-coupling Allen–Dynes $T_c$, and temperature-dependent EPC electrical conductivity $\boldsymbol{\sigma}(T)$ / resistivity $\rho(T)$.

---

## Megabar Hydride Superconductor Benchmark (`140–225 GPa` Nominal, Hard-PAW VASP DFT, `v0.1.0` Archive)

Evaluated across **117 VASP 6.3.2 hard-PAW (`H_h`, `S_h`, `Ca_sv`, `La`; `ENCUT = 650 eV`, `ISMEAR = 1`, `SIGMA = 0.20`) single-point SCF calculations** spanning 9 nominal pressure-lattice groups of **$Im\bar{3}m\text{-}\mathrm{H_3S}$** (`a = 3.08, 2.98, 2.91 Å`; displaced scan `R-3m` #166), **$Im\bar{3}m\text{-}\mathrm{CaH_6}$** (`a = 3.62, 3.52, 3.44 Å`; displaced scan `P4/mmm` #123), and **$Fm\bar{3}m\text{-}\mathrm{LaH_{10}}$** (`a_conv = 5.18, 5.08, 4.99 Å`; displaced scan `P-1` #2) — **81 training structures** (45 locked-grid `CHGCAR + DOSCAR + OUTCAR` frames + 36 force/stress-only element-scaled Gaussian random perturbation frames) and **36 within-group validation structures** (larger `0.085 Å` symmetry-displacement amplitude `mode_03` + unseen Gaussian random perturbations, 18 with `CHGCAR`, used for checkpoint selection; archived in [`benchmarks/hydride_117_ablation/`](benchmarks/hydride_117_ablation)):

| Within-Group Validation Metric (36 val crystals; 18 with `CHGCAR`) | Zero-Shot (`res_arm0_zero_shot.json`) | Arm 1: `eqv3_only` (`res_arm1.json` Ep2 `[Ep8 log]`) | Arm 2: `epc_no_chgcar` (`res_arm2.json` Ep1 `[Ep8 log]`) | **Arm 3: `PxD-EPC` (`res_arm3.json` Ep8 `[best Ep6]`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Force MAE** (`meV/Å`) | `35.32` | `23.59` `[20.72, best 20.59]` | `26.38` `[19.24]` | **`19.82`** `[best 19.17]` |
| **Two-Frame Force Difference $\Delta\mathbf{F}$ MAE** (`meV/Å`) | `34.56` | `23.51` | `24.98` | **`19.59`** |
| **Virial Stress MAE** (`GPa`) | `4.878` | `1.136` | `0.842` | **`0.408`** |
| **Energy MAE** (`meV/atom`) | `25.19` | `13.92` | `12.60` | **`2.22`** |
| **Full-Grid Valence Deformation Density $E_\rho$** (`%` of $N_e$) | `3.569%` | `3.571%` `[3.586%]` | `2.962%` `[3.883% at Ep8]` | **`0.952%`** |
| — $\mathrm{CaH_6}$ $E_\rho$ | `2.311%` | `2.355%` | `2.054%` | **`0.700%`** |
| — $\mathrm{LaH_{10}}$ $E_\rho$ | `3.323%` | `3.284%` | `2.658%` | **`0.869%`** |
| — $\mathrm{H_3S}$ $E_\rho$ | `5.072%` | `5.074%` | `4.175%` | **`1.285%`** |
| **Paired Redistribution $E_{\Delta, N_e}$** (`%`, denom. $N_e$) | `1.074%` | `1.067%` | `0.899%` | **`0.416%`** |
| **Paired Relative Redistribution $E_{\Delta, \mathrm{rel}}$** (`%`, denom. $\|\Delta\rho_{\mathrm{DFT}}\|_1$) | `55.74%` | `55.46%` | `46.70%` | **`22.17%`** (`19.0%` on $\mathrm{H_3S}$) |
| **Fermi-Level DOS $N(E_F)$ MAE** (`states/eV/atom`) | `0.6662` *(untrained readout)* | `0.6663` | `0.6736` *(DOS off)* | **`0.0201`** |

### Provenance & Audit Notes on `v0.1.0` (`PxD-ERC-Hyd81.pt`) vs. Current Code Fixes

1. **Selector provenance between archived JSONs and 8-epoch logs (`hpc-cluster:logs/arm{1,2,3}.*.out`)**: In the initial `v0.1.0` run (prior to commit `dd0cfdc`), checkpoint selection included `val_rho (%)` even when `density_weight = 0`, saving Epoch 2 for `Arm 1` (`23.59 meV/Å`) and Epoch 1 for `Arm 2` (`26.38 meV/Å, 2.962%`). By Epoch 8, `Arm 2` (without `CHGCAR` supervision) reached **`19.24 meV/Å`** force MAE (comparable to `Arm 3`'s `19.17 / 19.82 meV/Å`) while its real-space density error degraded monotonically from `2.962%` to **`3.883%`**, whereas joint `CHGCAR` training (`Arm 3`) achieved `19.82 meV/Å` force MAE and **`0.952%`** valence density simultaneously.
2. **Force-pathway attribution & explicit screening status**: In `v0.1.0` `PxD-ERC-Hyd81.pt`, all four explicit screening projections were zero-initialized simultaneously (`E_screen = 0.0 eV`), and `v0.1.0` `forces_density_feedback` reported the **joint electronic response** across `coeff` and scalar latents `s_1 / h_1` (`6.56×–69.0×` larger RMS than the frozen-electronic direct geometric term). In the current codebase (following [`codex审阅结果/审查报告.md`](codex审阅结果/审查报告.md)), `ScreenedHartreeLayer` uses cell-independent continuous isolated self-energy integrals (strictly supercell-extensive) with unlocked field-injection receivers, and `decompose_forces=True` separates pure `forces_coeff_feedback` ($-\sum_J \frac{\partial E}{\partial \mathbf{c}_{\rho,J}}\frac{\mathrm{d}\mathbf{c}_{\rho,J}}{\mathrm{d}\mathbf{R}_I}$) from `forces_screen_feedback` and `forces_latent_electronic` via exact VJP.

---

## $O(3)$-Equivariant Wannier-EPW Benchmark: Superconducting $T_c$ & EPC Electrical Conductivity (`v0.2.0`)

> These archived validation and transport values predate the corrections to projection ordering, smearing, acoustic projection, degenerate velocities and spectral normalization. The validation split was used for model selection. The tables have not been regenerated with the corrected solver.

Built a **63-structure megabar zero-iteration (`num_iter = 0`) Löwdin Wannier90 Hamiltonian + `EIGENVAL` dataset** from our converged VASP 6.6.0 (`VASP2WANNIER90`) `CHGCAR.gz` densities (`45` train / `18` held-out within-group displaced validation structures; archived in [`benchmarks/hydride_wannier_epw/wannier_epw_results.json`](benchmarks/hydride_wannier_epw/wannier_epw_results.json)):

- **Zero-iteration (`num_iter = 0`) Wannier90 reference fidelity vs. independent 151-point high-symmetry DFT band paths** (`[E_F - 4.0, E_F + 2.5]` eV, zero fitted shifts):
  - $Im\bar{3}m\text{-}\mathrm{CaH_6}$ (`Ca: s;p;d`, `H: s`, `exclude_bands = 1-8`, `30` WFs): **`5.35–8.24 meV` MAE** (`min_phonon_mode_gauge_corr = 0.9980`);
  - $Im\bar{3}m\text{-}\mathrm{H_3S}$ (`S: s;p;d`, `H: s`, `24` WFs): **`11.00–12.14 meV` MAE** on $6^3$ grid (`3.54 meV` on $8^3$ grid; `min_phonon_mode_gauge_corr = 0.9988`);
  - $Fm\bar{3}m\text{-}\mathrm{LaH_{10}}$ (`La: s;p;d;f`, `H: s`, `exclude_bands = 1`, `26` WFs): **`15.23–16.83 meV` MAE** (`min_phonon_mode_gauge_corr = 0.9984`; unwrapping VASP `mlwf.F` `[-0.5, 0.5)` trial-center folding elevates large-amplitude rattle gauge correlation from `0.8126` to **`0.9995`**).
- **`PxD-ERC-Wannier-Hyd81` ML Hamiltonian & Deformation-Potential Accuracy (18 held-out `mode_03` + `rattle_chg_03` crystals)**:
  - **Phonon / Perturbation Deformation-Potential $\Delta H(\mathbf{R})$ MAE**: **`6.71 meV`** overall (**`6.20 meV`** on $\mathrm{H_3S}$, **`6.98 meV`** on $\mathrm{CaH_6}$, **`6.94 meV`** on $\mathrm{LaH_{10}}$);
  - **Active-Shell Real-Space $H(\mathbf{R})$ MAE**: **`31.70 meV`** (`19.38 meV` on $\mathrm{LaH_{10}}$, `21.81 meV` on $\mathrm{CaH_6}$, `53.92 meV` on $\mathrm{H_3S}$);
  - **Held-Out Near-$E_F$ Bloch Band MAE vs. Raw VASP DFT**: **`196.4 meV`** across strong thermal rattles (**`89.6 meV`** on $\mathrm{LaH_{10}}$ rattles; **`62.2–86.8 meV`** on $\mathrm{LaH_{10}}$ 151-point high-symmetry DFT paths).

### Archived `PxD-EPW` Superconductivity & Normal-State EPC Transport (`22×22×22` / `18×18×18` $\mathbf{k}$-Mesh)

| Hydride Phase | Cell Sampling | $\lambda_{\mathrm{epc}}$ | $\omega_{\log}$ (`meV`) | **$T_c^{\mathrm{AD}}(\mu^*=0.10)$ (`K`)** | Exp. / DFT-EPW Ref. $T_c$ | $\sigma_{\mathrm{epc}}(100\ \mathrm{K})$ (`S/m`) | $\sigma_{\mathrm{epc}}(300\ \mathrm{K})$ (`S/m`) | $\rho_{\mathrm{epc}}(300\ \mathrm{K})$ (`μΩ·cm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathrm{CaH_6}$ (`185 GPa`)** | `14`-atom ($\Gamma+H$) | **`1.95` – `2.21`** | **`114.3` – `120.6`** | **`233.7` – `247.9 K`** | `215 K` (exp.) / `220–235 K` | `2.66 × 10⁹` | `1.67 × 10⁸` | **`0.60` – `0.99`** |
| **$\mathrm{CaH_6}$ (`215 GPa`)** | `14`-atom ($\Gamma+H$) | **`2.13`** | **`116.4`** | **`245.7 K`** | `200–235 K` | — | `7.04 × 10⁷` | **`1.42`** |
| **$\mathrm{H_3S}$ (`175 GPa`)** | `8`-atom ($\Gamma+H$, harm.) | **`1.79` – `1.88`** | **`65.7` – `73.6`** | **`127.6` – `134.3 K`** | `190–203 K` *(SSCHA anharm.)* | `5.42 × 10⁸` | `3.98 × 10⁷` | **`2.51` – `5.38`** |
| **$\mathrm{H_3S}$ (`210 GPa`)** | `8`-atom ($\Gamma+H$, harm.) | **`1.18`** | **`79.3`** | **`88.9 K`** | `~170–185 K` *(SSCHA anharm.)* | — | `1.03 × 10⁸` | **`0.97`** |
| **$\mathrm{LaH_{10}}$ (`195 GPa`)** | `11`-atom (prim. $\Gamma$-only) | `8.63` *(harm. soft)* | `75.0` | `448.2 K` *(prim. $\Gamma$-only)* | `250 K` *(SSCHA full-$\mathbf{q}$)* | `4.20 × 10⁹` | `1.61 × 10⁸` | **`0.57` – `0.62`** |

> The calculation samples harmonic modes folded to $\Gamma$ of the chosen cell. Repeating the cell adds commensurate primitive-cell wavevectors. Full q interpolation, anharmonic renormalization and state-resolved SERTA lifetimes are outside this approximation. On CUDA, force and Hamiltonian responses, eigensystems, filling reductions, EPC matrix elements and transport tensors stay on the model device. ASE geometry, neighbor setup, scalar convergence checks and report serialization still use the host.

---

## Quick Verification & Usage

### 1. Run Physics, Equivariance & Audit Regression Test Suites

```bash
pip install -e ".[dev,dielectric]"
pytest tests -q
# Or run individual physics suites directly:
pytest -q tests/test_variational_scf_physics.py tests/test_sadl_physics.py tests/test_pxd_epc_physics.py
python tests/test_codex_review_fixes.py
python tests/test_wannier_epw.py
```

The regression suites cover the following checks.
- Exact step-0 warm-start identity (`ΔE_epc = 0`, `E_screen = 0`, `F == F_base`, `h_1 == h_0`), from-scratch screening wake-up, frozen `eqv3_finetuned` preservation, and upstream `PxD-Bridge` vs. full `PxD-EPC` checkpoint guards;
- Supercell-extensive screened electrostatics (`1×` through `65×` supercells and small-cutoff boundary continuity to `< 10⁻¹² eV/cell`), plus full $O(3)$ equivariance ($SO(3)$ rotation, spatial inversion, atom permutation);
- Analytical vs. central finite-difference forces (`max_err < 1e-7 eV/Å`), Voigt virial stress (`max_err < 1e-7 eV/Å³`), and active-screening 5-pathway force-component parameter & coordinate derivatives (`d(F_comp)/d(theta)` and `d(F_comp)/dR` to `< 1e-8`);
- Exact triclinic `ProbeMesh` cutoffs, LLL-reduced Voronoi minimum-image secant stiffness & identical-species paired atom-permutation detection, label shape/finiteness prechecks, unbiased importance sampling, same-parameter symmetric paired losses, non-force partial-label gradients, and `train / val / test` group-holdout safety;
- $O(3)$-equivariant Wannier Hamiltonian head (`EquivariantWannierHead`) up to $f$-shells ($\ell \le 3$): rotation + roto-inversion + atom-permutation equivariance, conjugate-$\mathbf{R}$ Hermiticity ($< 10^{-13}$), query-subset $\mathbf{R}$ invariance, `tb_cutoff` boundary continuity, VASP `[-0.5, 0.5)` unwrapping Bloch invariance, analytical vs. FD Bloch velocities (`rel_err < 1e-8`), and end-to-end `PxD-EPW` $T_c$ / $\boldsymbol{\sigma}(T)$ + unified checkpoint round-trip.

### 2. Asymmetric Fine-Tuning on Hydride VASP Datasets

Prepare a JSON manifest mixing `OUTCAR` trajectories and paired equilibrium/phonon-displaced `CHGCAR` runs (see [`examples/hydride_manifest_template.json`](examples/hydride_manifest_template.json)):

```bash
# Train a true variational SCF + SADL model (PxD-SCF-v1):
pxd-world-train \
  --manifest examples/hydride_manifest_template.json \
  --eqv3 omat24_gradient.pt \
  --pxd-weights pxd-bridge-eqv3-edengnn-dft1616.pt \
  --eden-yaml eden-readout.yaml \
  --variational-scf \
  --sadl-weight 0.002 \
  --eqv3-mode top_blocks \
  --flow-steps 2 \
  --epochs 8 \
  --device cuda \
  -o runs/pxd_world_scf/best.pt
```

### 3. Simultaneous Force, Stress (GPa), EPC Force Decomposition & `CHGCAR` Prediction

```bash
# Total pseudo-valence density CHGCAR (FFT grid only; requires --potcar for PAW SAD reconstruction):
pxd-epc-predict POSCAR \
  --ckpt runs/hydride_epc/best.pt \
  --eqv3 omat24_gradient.pt \
  --eden-yaml ../PxD-Bridge/src/pxd_bridge/data/eden-readout.yaml \
  --potcar POTCAR_La_sv_H_h \
  --grid 64 64 64 \
  --chgcar-out CHGCAR.gz \
  --decompose-forces \
  --json-out epc_report.json

# Or export valence deformation density (rho - SAD) directly without POTCAR via --deform-chgcar-out.
```

### 4. Use with ASE / Phonopy / SSCHA in Python

Note: production checkpoints trained with `backbone_type='eqv3'` and `decoder_type='edengnn'` (such as `checkpoints/PxD-SCF-Hyd81-SADL.pt` and `checkpoints/PxD-EPC-Hyd81-SADL.pt`) require external `fairchem-core` + `omat24_gradient.pt` and `edengnn` + `eden-readout.yaml`. Use `PxDWorldModel.from_checkpoint(...)` for `PxD-SCF-v1` checkpoints (or `PxDEPCModel.from_checkpoint(...)` for unrolled EPC checkpoints):

```python
from ase.io import read
from pxd_world import PxDWorldCalculator, PxDWorldModel

atoms = read("POSCAR")
model = PxDWorldModel.from_checkpoint(
    "checkpoints/PxD-SCF-Hyd81-SADL.pt",
    eqv3_checkpoint="omat24_gradient.pt",
    eden_yaml_path="eden-readout.yaml",
    device="cuda",
)

atoms.calc = PxDWorldCalculator(model, decompose_forces=True)
energy = atoms.get_potential_energy()              # eV (includes variational E_scf_relax)
forces = atoms.get_forces()                        # (N, 3) eV/A (exact Hellmann-Feynman)
stress = atoms.get_stress()                        # (6,) Voigt eV/A^3
e_scf = atoms.calc.results["energy_scf_relax"]     # variational relaxation energy (<= 0)
f_scf = atoms.calc.results["forces_scf_relax"]     # SCF relaxation force contribution
deform_rho = atoms.calc.get_deformation_density((64, 64, 64))
```

#### Analytical physical basis (opt-in)

The v2 projector has zero trainable parameters. It pools the natural-parity bridge channels into three shells for each degree from 0 through 6. The same shell integrals determine the bridge screening, the variational Hartree energy and the relaxed density. The backbone, bridge and SCF functional still have learned weights.

```python
import torch
from pxd_epc import PxDSCFModel, build_crystal_graph, build_paw_radial_basis_from_potcar

basis = build_paw_radial_basis_from_potcar("POTCAR", cutoff=4.0)
model = PxDSCFModel(physical_basis=basis).double().eval()
graph = build_crystal_graph(atoms, cutoff=model.config.cutoff, dtype=torch.float64)
out = model.forward_graph(graph, compute_forces=False)
q, p_cart = basis.exact_multipole_moments(out["coeff"], graph.z)
rho = basis.reconstruct_grid(atoms, out["coeff"], (64, 64, 64))
```

The builder reads a concatenated POTCAR or a directory of POTCAR files. A spherical inverse Fourier transform gives the valence profile. Its second moment sets the widths of compact Gaussian shells. Missing elements use the Bohr radius and covalent radii from ASE through Cm and [Pyykkö and Atsumi](https://doi.org/10.1002/chem.200800987) for Bk through Og. Omit the path for an entirely fallback basis. The standalone decoder covers Z=1–118. The existing model graph and embedding tables accept Z=1–99.

The coefficients are neutral to floating-point precision. A finite FFT grid has quadrature error that decreases with refinement. For custom probes pass atom-to-point displacements in cyclic `(y, z, x)` order to `basis.field`. Dipoles are returned in Cartesian `(x, y, z)` order.

The example initializes a fresh model. To reuse trained weights, pass `physical_basis=basis` to `PxDEPCModel.from_checkpoint` or `PxDSCFModel.from_checkpoint`. This explicitly replaces the saved decoder and bypasses EdenGNN. EqV3 checkpoints still require their backbone. Revalidate predictions after replacing a decoder. New analytical checkpoints store the derived tables and reload without a POTCAR. Omitting the option on existing checkpoints preserves their original readout.

#### Fixed-field SCF and zero-field dielectric response

For one insulating crystal, the model accepts a uniform Cartesian **internal field** in V/Å at fixed field boundary conditions. The existing trial and variational on-site dipoles give a response even without additional weights. The Hyd81 checkpoint was trained on metallic hydrides. Its field derivatives alone do not establish an insulating phase or demonstrate accuracy against DFPT.

```python
from pxd_world import PxDWorldCalculator, build_crystal_graph

model.eval()
g = build_crystal_graph(atoms, model.config.cutoff, device=model.dev,
                        dtype=model.scf_layer.w_p.dtype)
response = model.linear_dielectric_response(g)
eps = response["eps_inf"]             # relative permittivity, (3, 3)
born = response["born"]               # e, (site, field_xyz, displacement_xyz)
field = g.pos.new_tensor([0.04, -0.025, 0.03])
reference = g.pos.detach().clone()
out = model.forward_graph(g, external_field=field, field_ref_pos=reference,
                          compute_stress=True)
atoms.calc = PxDWorldCalculator(model, external_field=field, field_ref_pos=reference)
```

* `energy` and `electric_enthalpy` are the minimized enthalpy $F$ in eV. The field derivative gives `macroscopic_dipole` $D=-\partial F/\partial E$ in e·Å and `macroscopic_polarization` is $D/\Omega$ in e/Å². `internal_energy` removes the explicit field terms at the relaxed SCF shift. `legendre_energy` is $F+E\cdot D$ and includes the background polarization cost $E\cdot D_{\rm induced}/2$.
* `eps_inf` is the identity plus `eps_inf_scf` and `eps_inf_bg`. `born` is the acoustic-sum-rule projection of `born_raw`, the sum of `born_scf`, `born_trial_dipole` and `born_bg`. A single zero-field SCF minimum and three shared Sternheimer solves give both tensors. Use `create_graph=True` or training mode to differentiate them. Pass `check_insulator=True` with `gap_eV`, `min_gap` and `provenance` to validate supplied evidence.
* To train new terms, initialize with `VariationalSCFConfig(enable_bond_dipole=True)` for bond transfer and call `model.attach_dielectric_heads(born=True, eps_bg=True)` before building the optimizer for either or both background heads. These optional weights use the `PxD-SCF-Field-v1` checkpoint format. Without them the saved schema remains `PxD-SCF-v1`.
* A residual Born head requires unwrapped `field_ref_pos` at nonzero field. Its dipole is the local tangent $\sum_I Z_{0,I}(R_{\rm ref})(R_I-R_{{\rm ref},I})$. Keep the same site order and unwrapped trajectory. ASE co-deforms the reference from the first evaluation cell. Change fields with `atoms.calc.set(external_field=...)`. The zero-field response needs no reference.

#### Three-stage variational dielectric training

Run from this checkout on a GPU node with the `dielectric` extra and the EqV3 and EdenGNN dependencies of the base checkpoint installed. Set `DATA` to the directory containing both `08_dielectric_response` and `03_nims_phonondb_vasp`. Set `ECHO` to the path of `PxD-ERC-Wannier-MultiDomain-beta.pt`, and `EQV3` and `EDEN` to its matching upstream checkpoint and YAML. Use a separate output directory for each fit.

```bash
common=(--manifest "$DATA/08_dielectric_response/manifest_dielectric.json"
        --eqv3-checkpoint "$EQV3" --eden-yaml-path "$EDEN" --device cuda
        --cache-dir runs/trials --output-dir runs/field)
python scripts/train_variational_dielectric.py "${common[@]}" --base-ckpt "$ECHO" --stage all

# After selection, evaluate the final checkpoint once.
python scripts/train_variational_dielectric.py "${common[@]}" \
    --base-ckpt runs/field/stage3_best.pt --stage eval --evaluate test
```

* Stage I selects `stage1_curvature.pt` by validation force-difference MAE. The small NIMS supercells use a measured net-zero displacement or a site-symmetry check for the reference forces. Each archive is checked against the manifest SHA-256.
* Stage II warms up `w_p_field` and the bond dipole, then fits both residual heads and gently adjusts the zero-field SCF parameters. The on-site field scale starts at `w_p` and can change independently of Hartree screening. Frozen trials give exact clamped-ion permittivity. Cached Born charges retain the exact trial dipole derivative and omit the geometry derivatives of the trial inputs to the SCF correction. The final five epochs and all validation use live derivatives. `stage2_best.pt` selects the lowest live validation loss in refinement.
* Stage III interleaves live dielectric updates with paired force updates. The default paired force loss is 100 times componentwise smooth L1 with a 0.02 eV/Å transition. `stage3_best.pt` minimizes dielectric loss plus `--stage3-force-val-weight` times force-difference MAE in eV/Å. `stage3_best_dielectric.pt` is written if the starting dielectric score improves. Large-cell harmonic diagnostics use the full model force differences and report long-range tensor swaps separately. Set `--tol-k` from the measured modal resolution in eV/(amu Å²) before interpreting static responses. The default is a numerical threshold of `1e-6`.

Use `--stage 2` or `--stage 3` with the preceding checkpoint as `--base-ckpt` to start that stage with a fresh optimizer. Existing heads skip warm-up. The Stage I anchor travels with the fitted checkpoint. Keep the same manifest, `--split` and optional `--fold` for restarts and evaluation. Only train and validation trials enter the cache. The test split is scored only with `--evaluate test` or `--run-test-at-end`.

The JSON reports use the same masked DFPT losses, tensor projections, equal parent weighting and 500-draw bootstrap as `train_dielectric_response.py`. Training weights default to one. Here `--unknown-weight` also applies to missing gaps in PBE records, including NIMS. The original trainer assigns weights by functional alone. Validation and test scores are independent of these training weights.

### 5. `PxD-EPW` Superconducting $T_c$ & EPC Electrical Conductivity $\sigma(T)$ (Auto-Fermi Supported)

```bash
# Omit --fermi on blind structures to solve E_F automatically from Wannier electron conservation
# (or pass --fermi 8.8251 / --valence Ca=2,H=1 / --nelect 16 explicitly):
pxd-epw POSCAR_CaH6_185GPa \
  --eqv3 omat24_gradient.pt \
  --eden-yaml eden-readout.yaml \
  --kmesh 18 18 18 \
  --temps 100 150 200 250 300 \
  --hr-out predicted_wannier90_hr.dat \
  --json-out epw_cah6_185gpa.json
```

### Wannier conventions and reproducibility

- The model indexes orbitals in input atom order. For raw VASP matrices pass the actual `begin projections` lines as `projections=["S: s;p;d", "H: s"]` to `canonicalize_vasp_hr_to_poscar`. The supported format has one full-shell line per species. The converter permutes both orbital axes, unwraps projection centers, and folds the original degeneracies into the matrix elements. Interleaved species require explicit projections. Without them, contiguous POSCAR blocks are assumed to follow projection order.
- `pxd-epc-predict --hr-out` and `pxd-epw` accept `--kmesh`, `--fermi-scheme`, `--fermi-smearing`, and either `--valence` or `--nelect`. Their default meshes are 12³ and 14³, respectively. Supply active-electron counts after excluding filled bands. The legacy Hyd81 shell set assumes Ca = 2 and La = 9. For other semi-core choices provide the counts explicitly. Ambiguous valence yields a warning and a null Fermi estimate for HR-only prediction. EPW requires a resolved filling or an explicit `--fermi` on the same energy scale as H.
- For $x=(E-E_F)/\mathrm{SIGMA}$, the Gaussian delta is $e^{-x^2}/(\sqrt{\pi}\,\mathrm{SIGMA})$. The solver uses this width convention for Gaussian and first-order Methfessel–Paxton (MP1) occupations, and $k_BT$ for Fermi–Dirac. MP1 uses $f=\mathrm{erfc}(x)/2-xe^{-x^2}/(2\sqrt{\pi})$. A nonpositive slope or unstable root triggers a Gaussian fallback recorded in `fermi_solution`. See [VASP smearing guidance](https://vasp.at/wiki/Smearing_technique) and the [occupation polynomial](https://github.com/QEF/q-e/blob/develop/Modules/wgauss.f90). The filling width defaults to 0.20 eV. The separate, positive Gaussian Fermi-surface kernel uses `--smearing` (default 0.20 eV in `pxd-epw` / `pxd-world-epw`). For the same Gaussian width its spin-summed DOS matches the filling derivative. To reproduce the old Gaussian standard deviation, multiply that width by $\sqrt{2}$.
- `--nelect` always refers to the input cell. EPW scales the count with `--supercell` and exports H, DOS per cell and the k mesh for the repeated cell. Reuse the object returned by `return_dynamical_cache=True` only with unchanged geometry, masses, model and displacement. A bare legacy three-array tuple has no cell metadata and is accepted only for a single input cell with matching array shapes.
- At band crossings, `velocity_direction` selects a Cartesian direction for first-order degenerate perturbation theory. The default is the first lattice vector. Transverse components are expectations when projected velocities do not commute. Transport uses the full block traces and squared velocity commutators, so unitary rotations inside a degenerate subspace leave it invariant. Eigenvector gradients at exact crossings are undefined.
- The harmonic calculation uses a symmetric two-sided acoustic projection and the ASE masses. It reports imaginary and excluded soft modes. Each broadened spectrum satisfies $2\int \alpha^2F(\omega)\,d\omega/\omega=\sum_\nu\lambda_\nu$, including its transport analogue. Compare [EPW spectral definitions](https://epwdoc.gitlab.io/source/doc/Electron-phononCoupling.html) and [Allen–Dynes strong-coupling factors](https://doi.org/10.1103/PhysRevB.12.905). Check convergence in supercell size, k mesh, smearing and soft-mode cutoff before interpreting a material prediction.
- Conductivity uses one Allen–Ziman relaxation time for all bands. The Drude tensor includes spin degeneracy 2 and a Fermi derivative at effective width $\sqrt{(k_BT)^2+\sigma_{mesh}^2}$ (default mesh width 0.08 eV). The isotropic resistivity is $10^8/(\mathrm{Tr}\,\sigma/3)$ in μΩ cm. For `no_fermi_surface` (sampled DOS per spin ≤ 10⁻¹² states/eV/cell) or `zero_drude_weight`, the metallic contribution is zero and resistivity is null. For `no_epc_scattering` or `scattering_below_resolution` with a finite Drude weight, conductivity and lifetime are null and the limiting EPC resistivity is zero. Other scattering channels and thermally activated semiconductor transport are outside this model.

### Training and evaluation

`scripts/export_hydride_wannier_suite.py` binds new exports to their inputs and projection order. Use a fresh output root when an older export lacks these signatures. `scripts/train_hydride_wannier_epw.py` trains on `train` only, selects on `val` and reports `test` separately. Published validation displacements share their training reference. This measures within-group interpolation. Frozen features are keyed by model state, configuration and structure. Labels are read anew.

`--align-fermi` shifts each target H and its reference bands by that structure's DFT Fermi level. A constant global shift cancels in displacement differences. Structure-dependent shifts change the scalar deformation potential and must be applied consistently. `--eval-only` loads the combined checkpoint under `--out-dir` and inherits its alignment and architecture. `--skip-epw` writes band validation only. Default prediction precision follows the model. Move the whole model with `.to(device=..., dtype=...)` before requesting a new precision.

### Multi-domain Wannier training

Stage 4 supplies **Tier 1** active Bloch spectra. Stage 5 supplies **Tier 2** zero-iteration Wannier Hamiltonians and paired displacements for $\Delta H(\mathbf R)$. Use the Python exporter on a compute node with the staged directories under `$DB`, including the referenced `CHGCAR.gz` files. It enforces the full VASP mesh (`ISYM = -1`), keeps `num_iter = 0`, and disentangles excess bands with a reference-locked frozen window.

```bash
bundle="$DB/06_hpc_wannier_export_bundle"
python scripts/export_multidomain_wannier_suite.py --mode run-and-harvest \
  --bundle-dir "$bundle" --potcar-root "$POTCAR_ROOT" \
  --vasp-bin "$VASP_W90_BIN" --w90-bin "$W90_BIN" --np 16

python scripts/train_multidomain_wannier_epw.py \
  --epc-ckpt checkpoints/PxD-ERC-Hyd81.pt --eqv3 "$EQV3" --eden-yaml "$EDEN_YAML" \
  --hr-manifest "$bundle/exported_wannier_hr/manifest_wannier_hr.json" \
  --band-manifest "$DB/05_wannier_band_spectra/manifest_wannier_bands.json" \
  --out-dir runs/multidomain --skip-epw
```

For parallel exports use `--mode run --shard-idx I --num-shards N` with zero-based indices. Each phonon family stays together. After all shards finish, run `--mode harvest --bundle-dir "$bundle"` once to collect the manifest and gauge checks.

Both manifest options accept multiple files. Add `--wannier-root` to include legacy groups. Sample IDs must be unique. A uniform-grid Hamiltonian and a line spectrum may share a geometry within one split. The trainer rejects cross-split copies and leaking references. `--basis-spec auto` combines explicit projections and occupations with the sibling Stage 4 basis or the built-in unified table. Use `unified` or a JSON path to select a basis explicitly.

Manifest runs default to Fermi alignment, local Wannier context and `PxD-ERC-Wannier-MultiDomain.pt`. Repeat the training command with `--eval-only` to reload it. Tier 1 compares common active bands from −14 to +2.25 eV relative to the Fermi level, with a 0.50 eV cosine taper on both sides. `--max-band-to-hr-ratio` defaults to 4 and interleaves repeated Tier 2 anchors as needed. Use `--max-bands-per-epoch` to limit Tier 1 sampling.

For external MLWFs use `--mode convert-mlwf --mlwf-index index.json --out-dir bands` on the exporter. Supply a JSON list of records with `id`, `split`, `hr`, `poscar` (or `structure` or `atoms`), and `fermi_eV`. Paths are relative to the index. A directory of `wannier90_hr.dat` files with structure files and `meta.json` sidecars also works. Only eigenvalues enter `bands/manifest_wannier_bands.json` and its NPZ targets.

Use `pxd-epw --kmesh auto` for tubes, monolayers and bulk cells. A nonperiodic axis or a perpendicular vacuum gap of at least 7.5 Å receives one k-point. Dense long cells retain reciprocal-length sampling. Conductivity in S/m still uses the full cell volume, including vacuum.

---

## Checkpoints & SHA-256

| Checkpoint | Training Set (`Hyd81`) | Size | SHA-256 |
| :--- | :--- | :---: | :--- |
| **[`checkpoints/PxD-SCF-Hyd81-SADL.pt`](checkpoints/PxD-SCF-Hyd81-SADL.pt)** (`v0.3.0`) | **True Variational SCF (`PxD-SCF-v1`) + `PxD-SADL`** (`Hyd81` megabar VASP hard-PAW suite; `pol_erank = 4.038`) | `29.10 MiB` | `a98074e952805be27508881b45f423751ecfef27e103699831dfddf9e0eb42f2` |
| **[`checkpoints/PxD-EPC-Hyd81-SADL.pt`](checkpoints/PxD-EPC-Hyd81-SADL.pt)** (`v0.3.0`) | **Unrolled Closed-Loop `PxD-EPC` + `PxD-SADL`** (`Hyd81` megabar VASP hard-PAW suite; `pol_erank = 3.360`) | `28.89 MiB` | `1bdd07725c69ebf3f26a774fa75fb1814a70040c27a30da9965b6fa50fb696dd` |
| **[`checkpoints/PxD-ERC-Hyd81.pt`](checkpoints/PxD-ERC-Hyd81.pt)** (`v0.1.0`) | **81 megabar VASP hard-PAW structures** (`H3S`, `CaH6`, `LaH10`, 140–225 GPa nominal; 45 paired `CHGCAR+DOSCAR+OUTCAR` + 36 element-scaled Gaussian random force/stress frames) | `28.84 MiB` | `7494d6157fbb6a30b3112aa79ee26e4c3f1214ac931a314765d9b94ef900932d` |
| Upstream base EqV3 encoder (`omat24_gradient.pt`) | OMat24 (>100M energies/forces/stresses) | `115.7 MiB` | `1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b` |

---

## License

MIT License · Copyright (c) 2026 Xin Chen (`<HPC_USER>@iat.cn`).


---

## Citation

If you use this code or pretrained checkpoints in your research, please cite:

```bibtex
@misc{Chen2026PxDWorld,
  author        = {Xin Chen},
  title         = {Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models},
  year          = {2026},
  eprint        = {2612.24987},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  url           = {https://arxiv.org/abs/2612.24987}
}
```
