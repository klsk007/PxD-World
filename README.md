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

### Key Modules (`src/pxd_epc/`)

- **`backbone.py` (`EqV3DifferentiableBackbone` & `StandaloneDualParityBackbone`)**:
  Removes the `.detach()` / `@torch.no_grad()` bottleneck in dual-parity $(X^+, X^-)$ extraction so live first- and second-order gradients flow seamlessly from $E_{\mathrm{tot}}$ through $(X^+, X^-)$ back to atomic positions $\mathbf{R}$ and lattice strain $\boldsymbol{\varepsilon}$. Supports frozen, top-$k$ block unfreezing, or domain-finetuned EqV3 checkpoints, plus a self-contained pure-PyTorch/`e3nn` dual-parity backbone for standalone testing and lightweight distillation.
- **`screening.py` (`ScreenedHartreeLayer`)**:
  Differentiable reciprocal-space Yukawa / Thomas–Fermi metallic dielectric solver ($\varepsilon(\mathbf{G}) = 1 + k_{\mathrm{TF}}^2 / G^2$, where $k_{\mathrm{TF}}$ is dynamically predicted from electronic scalar states) with strict unit-cell charge neutrality ($\sum_I q_I = 0$), exact discrete diagonal self-energy subtraction, and $C^1$-smooth raised-cosine $G$-taper for smooth virial stress derivatives.
- **`flow_epc.py` (`ScreenedFlowBridge` & `NativeMultipoleDecoder` / `EdenMultipoleDecoderWrapper`)**:
  Couples $(\Phi_I, \mathbf{E}_I)$ into every Heun/RK2 velocity evaluation of the deterministic SCF ODE (`h_0 → h_1`), then projects onto atom-centered $\ell = 0 \dots 6$ spherical-harmonic deformation density multipoles $\mathbf{c}_\rho \in \mathbb{R}^{N \times 3 \times 49}$ and real-space grids $\Delta\rho(\mathbf{r})$.
- **`epc_functional.py` (`EPCFunctionalHead` & `FermiDOSHead`)**:
  Constructs strictly $O(3)$-invariant on-site multipole reorganization spectra and **directional bond-projected multipole couplings** $B_{IJ, c, \ell} = \sum_m c_{J, c, \ell m} Y_{\ell m}(\hat{\mathbf{r}}_{IJ})$ (capturing covalent bond-charge softening along $\mathrm{S-H-S}$ and clathrate $\mathrm{H-H}$ bonds), alongside an optional Fermi-level DOS head $N(E_F)$.
- **`model.py` (`PxDEPCModel` & `PxDEPCCalculator`)**:
  Drop-in ASE `Calculator` compatible with **`phonopy`**, **`python-sscha`**, and high-pressure enthalpy relaxation, featuring built-in **Hellmann–Feynman force decomposition** (`decompose_forces=True`) to isolate $\mathbf{F}_{\mathrm{density\_feedback}}$ from frozen-density geometric forces.
- **`vasp_io.py` & `trainer.py` (`AsymmetricEPCTrainer`)**:
  Native support for high-pressure hard-PAW `POTCAR`s (`H_h`, `La`, `Y_sv`, `Ca_sv`) SAD subtraction, VASP5 `CHGCAR(.gz)` export, `DOSCAR` $N(E_F)$ parsing, and **asymmetric dataset training**—combining thousands of lightweight `(E, F, stress)` AIMD/SSCHA frames with 50–300 paired phonon-displaced `CHGCAR`s ($\mathcal{L}_\rho + \mathcal{L}_{\Delta\rho} + \mathcal{L}_{\Delta F}$).
- **`wannier_epw.py` (`EquivariantWannierHead` & Pure-GPU `PxD-EPW` Engine, `v0.2.0`)**:
  Predicts real-space atom-projected Wannier Hamiltonians $H_{mn}(\mathbf{R})$ up to $f$-shells ($\ell \in \{0, 1, 2, 3\}$) in Wannier90's zero-iteration Löwdin symmetric-orthonormalized spherical-harmonic gauge (`num_iter = 0`, zero spread-minimization gauge drift across phonon & SSCHA displacements), with exact conjugate-$\mathbf{R}$ Hermiticity $H(+\mathbf{R}) = H(-\mathbf{R})^\top$, VASP `mlwf.F` `[-0.5, 0.5)` lattice-shift unwrapping (`canonicalize_vasp_hr_to_poscar`), differentiable Bloch `eigh` band/velocity solver, and pure-GPU calculation of Eliashberg $\alpha^2 F(\omega)$, $\lambda$, $\omega_{\log}$, strong-coupling Allen–Dynes $T_c$, and temperature-dependent EPC electrical conductivity $\boldsymbol{\sigma}(T)$ / resistivity $\rho(T)$.

---

## Megabar Hydride Superconductor Benchmark (`140–225 GPa`, Hard-PAW VASP DFT)

Evaluated across **117 VASP 6.3.2 hard-PAW (`H_h`, `S_h`, `Ca_sv`, `La`; `ENCUT = 650 eV`, `ISMEAR = 1`) single-point SCF calculations** spanning 9 pressure-phase groups of **$Im\bar{3}m\text{-}\mathrm{H_3S}$** (`140, 175, 210 GPa`), **$Im\bar{3}m\text{-}\mathrm{CaH_6}$** (`150, 185, 215 GPa`), and **$Fm\bar{3}m\text{-}\mathrm{LaH_{10}}$** (`165, 195, 225 GPa`) — **81 training structures** (asymmetric mix of 45 locked-grid `CHGCAR + DOSCAR + OUTCAR` frames and 36 force/stress-only SSCHA rattle frames) and **36 held-out blind test structures** (unseen optical Kohn-anomaly amplitudes `mode_03`, unseen `CHGCAR` quantum-nuclear rattles, and unseen SSCHA rattles; archived in [`benchmarks/hydride_117_ablation/`](benchmarks/hydride_117_ablation)):

| Held-out Blind Metric (36 test crystals) | Zero-Shot (`EqV3` + `FlowGemini`) | Arm 1: `eqv3_only` (Pure MLIP FT, 8 ep) | Arm 2: `epc_no_chgcar` (No-`CHGCAR` Control, 8 ep) | **Arm 3: `PxD-EPC` (Closed-Loop, 8 ep)** | `PxD-EPC` vs. Zero-Shot |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Force MAE** (`meV/Å`, best / final) | `35.32` | `20.59` / `20.72` | `19.24` | **`19.17` / `19.82`** | **`-45.7%`** |
| **Phonon Force-Response $\Delta\mathbf{F}$ MAE** (`meV/Å`) | `34.56` | `23.51` | `24.98` | **`19.59`** | **`-43.3%`** |
| **Virial Stress MAE** (`GPa`, at 140–225 GPa) | `4.878` | `1.136` | `0.842` | **`0.408`** | **`12.0× lower`** |
| **Energy MAE** (`meV/atom`) | `25.19` | `13.92` | `12.60` | **`2.22`** | **`11.3× lower`** |
| **Full-Grid Valence Density $E_\rho$** (`%` of $N_e$) | `3.569%` | `3.571%` | `3.883%` *(drifts)* | **`0.952%`** | **`3.75× lower`** |
| — $\mathrm{CaH_6}$ (`150–215 GPa`) $E_\rho$ | `2.311%` | `2.355%` | — | **`0.700%`** | **`3.30× lower`** |
| — $\mathrm{LaH_{10}}$ (`165–225 GPa`) $E_\rho$ | `3.323%` | `3.284%` | — | **`0.869%`** | **`3.82× lower`** |
| — $\mathrm{H_3S}$ (`140–210 GPa`) $E_\rho$ | `5.072%` | `5.074%` | — | **`1.285%`** | **`3.95× lower`** |
| **Phonon Charge Redistribution $E_{\Delta, N_e}$** (`%`) | `1.074%` | `1.067%` | `0.899%` | **`0.416%`** | **`2.58× lower`** |
| **Relative Redistribution $E_{\Delta, \mathrm{rel}}$** (`%`) | `55.74%` | `55.46%` | `46.70%` | **`22.17%`** (`19.0%` on $\mathrm{H_3S}$) | **`2.51× lower`** |
| **Fermi-Level DOS $N(E_F)$ MAE** (`states/eV/atom`) | `0.6662` | — | — | **`0.0201`** | **`33.1× lower`** |

### Mechanistic Findings from Hellmann–Feynman EPC Force Decomposition (`decompose_forces=True`)

1. **>95% of EPC force correction flows through dynamical charge redistribution ($\partial\mathbf{c}_\rho/\partial\mathbf{R}$)**: Across all 9 held-out optical Kohn-anomaly modes (`mode_03`), the explicit chain-rule density-feedback force RMS ($\|\sum_J \frac{\partial E}{\partial \mathbf{c}_{\rho,J}}\frac{\partial \mathbf{c}_{\rho,J}}{\partial \mathbf{R}}\|$) exceeds the frozen-density geometric EPC derivative by **`10×–69×`** (reaching **`10.1–11.6 meV/Å` RMS** in $\mathrm{LaH_{10}}$, or `5.2%` of the total optical restoring force near the 165 GPa Kohn instability).
2. **Without `CHGCAR` anchoring (`epc_no_chgcar`), latent multipoles lose physical meaning**: Training the exact same closed-loop parameters on forces/stresses alone causes real-space density error to *degrade* monotonically (`2.96% → 3.88%`), whereas joint `CHGCAR` + paired $\Delta\rho$ supervision simultaneously achieves the lowest force response error (`19.59 meV/Å`), `12×` lower stress error (`0.408 GPa`), and sub-1% valence density (`0.952%`).
3. **Emergent pressure-dependent metallic screening**: Without any hard-coded pressure constraint, the predicted Thomas–Fermi screening wavevector $k_{\mathrm{TF}}$ increases monotonically with compression across all three hydride families ($\mathrm{H_3S}$: `1.316 → 1.324 Å⁻¹`; $\mathrm{CaH_6}$: `1.326 → 1.335 Å⁻¹`; $\mathrm{LaH_{10}}$: `1.323 → 1.329 Å⁻¹`).

---

## $O(3)$-Equivariant Wannier-EPW Benchmark: Superconducting $T_c$ & EPC Electrical Conductivity (`v0.2.0`)

Built a **63-structure megabar zero-iteration (`num_iter = 0`) Löwdin Wannier90 Hamiltonian + `EIGENVAL` dataset** from our converged VASP 6.6.0 (`VASP2WANNIER90`) `CHGCAR.gz` densities (`45` train / `18` blind displaced test structures; archived in [`benchmarks/hydride_wannier_epw/wannier_epw_results.json`](benchmarks/hydride_wannier_epw/wannier_epw_results.json)):

- **Zero-iteration (`num_iter = 0`) Wannier90 reference fidelity vs. independent 151-point high-symmetry DFT band paths** (`[E_F - 4.0, E_F + 2.5]` eV, zero fitted shifts):
  - $Im\bar{3}m\text{-}\mathrm{CaH_6}$ (`Ca: s;p;d`, `H: s`, `exclude_bands = 1-8`, `30` WFs): **`5.35–8.24 meV` MAE** (`min_phonon_mode_gauge_corr = 0.9980`);
  - $Im\bar{3}m\text{-}\mathrm{H_3S}$ (`S: s;p;d`, `H: s`, `24` WFs): **`11.00–12.14 meV` MAE** on $6^3$ grid (`3.54 meV` on $8^3$ grid; `min_phonon_mode_gauge_corr = 0.9988`);
  - $Fm\bar{3}m\text{-}\mathrm{LaH_{10}}$ (`La: s;p;d;f`, `H: s`, `exclude_bands = 1`, `26` WFs): **`15.23–16.83 meV` MAE** (`min_phonon_mode_gauge_corr = 0.9984`; unwrapping VASP `mlwf.F` `[-0.5, 0.5)` trial-center folding elevates large-amplitude SSCHA rattle gauge correlation from `0.8126` to **`0.9995`**).
- **`PxD-ERC-Wannier-Hyd81` Blind ML Hamiltonian & Deformation-Potential Accuracy (18 unseen `mode_03` + `rattle_chg_03` crystals)**:
  - **Phonon / SSCHA Deformation-Potential $\Delta H(\mathbf{R})$ MAE**: **`6.71 meV`** overall (**`6.20 meV`** on $\mathrm{H_3S}$, **`6.98 meV`** on $\mathrm{CaH_6}$, **`6.94 meV`** on $\mathrm{LaH_{10}}$);
  - **Active-Shell Real-Space $H(\mathbf{R})$ MAE**: **`31.70 meV`** (`19.38 meV` on $\mathrm{LaH_{10}}$, `21.81 meV` on $\mathrm{CaH_6}$, `53.92 meV` on $\mathrm{H_3S}$);
  - **Held-Out Near-$E_F$ Bloch Band MAE vs. Raw VASP DFT**: **`196.4 meV`** across strong thermal rattles (**`89.6 meV`** on $\mathrm{LaH_{10}}$ blind rattles; **`62.2–86.8 meV`** on $\mathrm{LaH_{10}}$ 151-point high-symmetry DFT paths).

### Pure-GPU `PxD-EPW` Superconductivity & Normal-State EPC Transport (`22×22×22` / `18×18×18` $\mathbf{k}$-Mesh)

| Hydride Phase | Cell Sampling | $\lambda_{\mathrm{epc}}$ | $\omega_{\log}$ (`meV`) | **$T_c^{\mathrm{AD}}(\mu^*=0.10)$ (`K`)** | Exp. / DFT-EPW Ref. $T_c$ | $\sigma_{\mathrm{epc}}(100\ \mathrm{K})$ (`S/m`) | $\sigma_{\mathrm{epc}}(300\ \mathrm{K})$ (`S/m`) | $\rho_{\mathrm{epc}}(300\ \mathrm{K})$ (`μΩ·cm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathrm{CaH_6}$ (`185 GPa`)** | `14`-atom ($\Gamma+H$) | **`1.95` – `2.21`** | **`114.3` – `120.6`** | **`233.7` – `247.9 K`** | `215 K` (exp.) / `220–235 K` | `2.66 × 10⁹` | `1.67 × 10⁸` | **`0.60` – `0.99`** |
| **$\mathrm{CaH_6}$ (`215 GPa`)** | `14`-atom ($\Gamma+H$) | **`2.13`** | **`116.4`** | **`245.7 K`** | `200–235 K` | — | `7.04 × 10⁷` | **`1.42`** |
| **$\mathrm{H_3S}$ (`175 GPa`)** | `8`-atom ($\Gamma+H$, harm.) | **`1.79` – `1.88`** | **`65.7` – `73.6`** | **`127.6` – `134.3 K`** | `190–203 K` *(SSCHA anharm.)* | `5.42 × 10⁸` | `3.98 × 10⁷` | **`2.51` – `5.38`** |
| **$\mathrm{H_3S}$ (`210 GPa`)** | `8`-atom ($\Gamma+H$, harm.) | **`1.18`** | **`79.3`** | **`88.9 K`** | `~170–185 K` *(SSCHA anharm.)* | — | `1.03 × 10⁸` | **`0.97`** |
| **$\mathrm{LaH_{10}}$ (`195 GPa`)** | `11`-atom (prim. $\Gamma$-only) | `8.63` *(harm. soft)* | `75.0` | `448.2 K` *(prim. $\Gamma$-only)* | `250 K` *(SSCHA full-$\mathbf{q}$)* | `4.20 × 10⁹` | `1.61 × 10⁸` | **`0.57` – `0.62`** |

> **Scope & Physical Notes**: `compute_epw_tc_and_conductivity` evaluates harmonic dynamical matrices and $\partial H/\partial\mathbf{u}$ directly from closed-loop `PxD-EPC` + `EquivariantWannierHead` on GPU (`~30–80 s` per phase). In 2-formula-unit BCC cells ($\mathrm{CaH_6}$), folded $\Gamma+H$ modes already match experimental and full-grid EPW $T_c$ (`233.7 K` vs. `215–235 K`); in 1-formula-unit primitive FCC $\mathrm{LaH_{10}}$, $\mathbf{q}=\Gamma$-only harmonic optical softening (`~20–30 meV` before SSCHA quantum hardening) overweights $1/\omega_\nu^2$ in $\lambda$, and in $\mathrm{H_3S}$ harmonic H-bond softening lowers $\omega_{\log}$ relative to anharmonic SSCHA phonons—passing `supercell=(2, 2, 2)` (or pairing `PxDEPCCalculator` with `python-sscha` anharmonic centroids) unfolds finite-$\mathbf{q}$ zone-boundary phonons directly.

---

## Quick Verification & Usage

### 1. Run Physics & Equivariance Test Suite

```bash
pip install -e .
python tests/test_pxd_epc_physics.py
python tests/test_wannier_epw.py
```

Verifies:
- Exact step-0 warm-start identity (`ΔE_epc = 0`, `E_screen = 0`, `F == F_base`, `h_1 == h_0`) and compatibility with `PxD-Bridge` checkpoints;
- Full $O(3)$ equivariance ($SO(3)$ rotation, spatial inversion, atom permutation) across $(E_{\mathrm{tot}}, \mathbf{F}, \mathbf{F}_{\mathrm{density\_feedback}}, \boldsymbol{\sigma}, q, \mathbf{p}, k_{\mathrm{TF}}, N(E_F))$;
- Analytical vs. central finite-difference forces (`max_err < 1e-7 eV/Å`) and Voigt virial stress (`max_err < 1e-7 eV/Å³`) in `float64`;
- Asymmetric hydride fine-tuning loop & VASP5 `CHGCAR(.gz)` round-trip.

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
pxd-epc-predict POSCAR \
  --ckpt runs/hydride_epc/best.pt \
  --eqv3 omat24_gradient.pt \
  --eden-yaml ../PxD-Bridge/src/pxd_bridge/data/eden-readout.yaml \
  --potcar POTCAR_La_sv_H_h \
  --grid 64 64 64 \
  --chgcar-out CHGCAR.gz \
  --decompose-forces \
  --json-out epc_report.json
```

### 4. Use with ASE / Phonopy / SSCHA in Python

```python
from ase.io import read
from pxd_epc import PxDEPCCalculator, PxDEPCConfig, PxDEPCModel

atoms = read("POSCAR")
model = PxDEPCModel(config=PxDEPCConfig(flow_steps=2), device="cuda")
model.load_epc_checkpoint("runs/hydride_epc/best.pt")

atoms.calc = PxDEPCCalculator(model, decompose_forces=True)
energy = atoms.get_potential_energy()     # eV
forces = atoms.get_forces()               # (N, 3) eV/A (includes density-feedback softening!)
stress = atoms.get_stress()               # (6,) Voigt eV/A^3
f_epc_fb = atoms.calc.results["forces_density_feedback"]  # -sum_J (dE/dc_J)(dc_J/dR_I)
deform_rho = atoms.calc.get_deformation_density((64, 64, 64))
```

### 5. Pure-GPU `PxD-EPW` Superconducting $T_c$ & EPC Electrical Conductivity $\sigma(T)$

```bash
pxd-epw POSCAR_CaH6_185GPa \
  --ckpt checkpoints/PxD-ERC-Wannier-Hyd81.pt \
  --eqv3 omat24_gradient.pt \
  --eden-yaml eden-readout.yaml \
  --fermi 8.8251 \
  --kmesh 18 18 18 \
  --temps 100 150 200 250 300 \
  --hr-out predicted_wannier90_hr.dat \
  --json-out epw_cah6_185gpa.json
```

---

## Checkpoints & SHA-256

| Checkpoint | Training Set (`Hyd81`) | Size | SHA-256 |
| :--- | :--- | :---: | :--- |
| **[`checkpoints/PxD-ERC-Wannier-Hyd81.pt`](checkpoints/PxD-ERC-Wannier-Hyd81.pt)** ([Release `v0.2.0`](https://github.com/klsk007/PxD-EPC/releases/tag/v0.2.0)) | **Unified `PxD-EPC` + $O(3)$-Equivariant Wannier-EPW Head** (`Hyd81` + 63 zero-iteration `H/S/Ca/La` `s,p,d,f` Wannier90 Hamiltonians & `EIGENVAL` spectra) | `29.48 MiB` | `7b127f7f31fdfedc9135aac1da7cceefb8876396b417be5f7c6c697e62012524` |
| **[`checkpoints/PxD-ERC-Hyd81.pt`](checkpoints/PxD-ERC-Hyd81.pt)** ([Release `v0.1.0`](https://github.com/klsk007/PxD-EPC/releases/tag/v0.1.0)) | **81 megabar VASP hard-PAW structures** (`H3S`, `CaH6`, `LaH10`, 140–225 GPa; 45 paired `CHGCAR+DOSCAR+OUTCAR` + 36 SSCHA force/stress frames) | `28.84 MiB` | `7494d6157fbb6a30b3112aa79ee26e4c3f1214ac931a314765d9b94ef900932d` |
| Upstream base EqV3 encoder (`omat24_gradient.pt`) | OMat24 (>100M energies/forces/stresses) | `115.7 MiB` | `1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b` |

---

## License

MIT License · Copyright (c) 2026 Xin Chen (`<HPC_USER>@iat.cn`).
