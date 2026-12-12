# PxD-EPC · Closed-Loop $O(3)$-Equivariant Electron–Phonon Coupling Architecture

**Bidirectional coupling between valence electron density $\rho(\mathbf{r})$ and conservative interatomic forces $\mathbf{F}$ / virial stress $\boldsymbol{\sigma}$ for compressed hydride superconductors** (`Private Research Repository`).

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

### Key Modules (`src/pxd_epc/`, `v0.1.2`)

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

## Quick Verification & Usage

### 1. Run Physics, Equivariance & Audit Regression Test Suites

```bash
pip install -e .
pytest tests -q
# Or run individual suites directly:
python tests/test_pxd_epc_physics.py
python tests/test_codex_review_fixes.py
```

Verifies (`14/14` tests):
- Exact step-0 warm-start identity (`ΔE_epc = 0`, `E_screen = 0`, `F == F_base`, `h_1 == h_0`), from-scratch screening wake-up, frozen `eqv3_finetuned` preservation, and upstream `PxD-Bridge` vs. full `PxD-EPC` checkpoint guards;
- Supercell-extensive screened electrostatics (`1×` through `65×` supercells and small-cutoff boundary continuity to `< 10⁻¹² eV/cell`), plus full $O(3)$ equivariance ($SO(3)$ rotation, spatial inversion, atom permutation);
- Analytical vs. central finite-difference forces (`max_err < 1e-7 eV/Å`), Voigt virial stress (`max_err < 1e-7 eV/Å³`), and active-screening 5-pathway force-component parameter & coordinate derivatives (`d(F_comp)/d(theta)` and `d(F_comp)/dR` to `< 1e-8`);
- Exact triclinic `ProbeMesh` cutoffs, LLL-reduced Voronoi minimum-image secant stiffness & identical-species paired atom-permutation detection, label shape/finiteness prechecks, unbiased importance sampling, same-parameter symmetric paired losses, non-force partial-label gradients, and `train / val / test` group-holdout safety.

### 2. Asymmetric Fine-Tuning on Hydride VASP Datasets

Prepare a JSON manifest mixing `OUTCAR` trajectories and paired equilibrium/phonon-displaced `CHGCAR` runs (see [`examples/hydride_manifest_template.json`](examples/hydride_manifest_template.json)):

```bash
pxd-epc-train \
  --manifest examples/hydride_manifest_template.json \
  --eqv3 omat24_gradient.pt \
  --pxd-weights pxd-bridge-eqv3-edengnn-dft1616.pt \
  --eden-yaml ../PxD-Bridge/src/pxd_bridge/data/eden-readout.yaml \
  --eqv3-mode top_blocks \
  --flow-steps 2 \
  --epochs 40 \
  --device cuda \
  -o runs/hydride_epc/best.pt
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

Note: checkpoints trained with `backbone_type='eqv3'` and `decoder_type='edengnn'` (such as `checkpoints/PxD-ERC-Hyd81.pt`) require `fairchem-core` + `omat24_gradient.pt` and `edengnn` + `eden-readout.yaml`; use `PxDEPCModel.from_checkpoint(...)` so the saved architecture configuration is matched automatically:

```python
from ase.io import read
from pxd_epc import PxDEPCCalculator, PxDEPCModel

atoms = read("POSCAR")
model = PxDEPCModel.from_checkpoint(
    "checkpoints/PxD-ERC-Hyd81.pt",
    eqv3_checkpoint="omat24_gradient.pt",
    eden_yaml_path="eden-readout.yaml",
    device="cuda",
)

atoms.calc = PxDEPCCalculator(model, decompose_forces=True)
energy = atoms.get_potential_energy()     # eV
forces = atoms.get_forces()               # (N, 3) eV/A
stress = atoms.get_stress()               # (6,) Voigt eV/A^3
f_coeff_fb = atoms.calc.results["forces_coeff_feedback"]      # exact -sum_J (dE/dc_J)(dc_J/dR_I)
f_elec_joint = atoms.calc.results["forces_electronic_joint"]  # total joint electronic force response
deform_rho = atoms.calc.get_deformation_density((64, 64, 64))
```

---

## Checkpoints & SHA-256

| Checkpoint | Training Set (`Hyd81`) | Size | SHA-256 |
| :--- | :--- | :---: | :--- |
| **[`checkpoints/PxD-ERC-Hyd81.pt`](checkpoints/PxD-ERC-Hyd81.pt)** ([Release `v0.1.0`](https://github.com/klsk007/PxD-EPC/releases/tag/v0.1.0)) | **81 megabar VASP hard-PAW structures** (`H3S`, `CaH6`, `LaH10`, 140–225 GPa nominal; 45 paired `CHGCAR+DOSCAR+OUTCAR` + 36 element-scaled Gaussian random force/stress frames) | `28.84 MiB` | `7494d6157fbb6a30b3112aa79ee26e4c3f1214ac931a314765d9b94ef900932d` |
| Upstream base EqV3 encoder (`omat24_gradient.pt`) | OMat24 (>100M energies/forces/stresses) | `115.7 MiB` | `1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b` |

---

## License

MIT License · Copyright (c) 2026 Xin Chen (`<HPC_USER>@iat.cn`).
