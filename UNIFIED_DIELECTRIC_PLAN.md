# PxD-UniResponse | Stage A and Stage B

**Implemented specification, 14 December 2026.** The code supports frozen-feature dielectric readouts and a fixed-reference harmonic force correction for three-dimensional neutral insulators. It retains the existing `PxDEPCModel` and metal checkpoint schema. No MultiSC weights were available for local verification. No job status or trained accuracy is inferred.

## Running locally

Run from `PxD-EPC`. Use the project's Python environment with the `dielectric` extra in [pyproject.toml](pyproject.toml). The local checks used PyTorch 2.12.1 CPU, e3nn 0.4.4 and Phonopy 4.14.0. This e3nn is older than the project's declared minimum. Repeat the convention and precision tests on each target backend. An EqV3/Eden checkpoint needs the corresponding fairchem, graph and Eden installations and exact external support files.

```powershell
python scripts/prepare_dielectric_dataset.py
python -m pytest -q tests
```

Once the base file is available locally, supply `--base-ckpt PxD-EPC-MultiSC.pt`. For an external backbone or decoder add `--eqv3-checkpoint` and `--eden-yaml-path` as applicable to every invocation. The epochs and seed below are examples. Choose a protocol before scoring the test set.

```powershell
$base = @("--base-ckpt", "PxD-EPC-MultiSC.pt")
foreach ($variant in "onsite", "bond", "preflow", "geometry") {
    python scripts/train_dielectric_response.py @base --stage A --variant $variant --seed 42 --epochs 10 --output "runs/$variant.pt"
}
python scripts/train_dielectric_response.py @base --stage A --variant bond --split transfer_split --output runs/transfer.pt
```

Stage B requires the measured curvature resolution in eV/(amu Å²). Supply it as `$tolK` after establishing step, precision, force-error and cell-size convergence. Reuse the selected head's manifest, split and excluded fold. The retained branch trains against **paired** force differences. Select `--short-range independent` for a fresh harmonic model without the frozen energy.

```powershell
python scripts/train_dielectric_response.py @base --stage B --response-ckpt runs/bond.pt --output runs/polar.pt --tol-k $tolK --lr-tensors reference --short-range retained
python scripts/train_dielectric_response.py @base --stage B --response-ckpt runs/polar.pt --tol-k $tolK --evaluate val --check-steps
```

Each run writes a JSON report. `--limit` limits parent groups for development only. `--evaluate test` is reserved for the locked model. Fit each Matbench head with its own `--matbench-fold i` for i = 0…4. Repeat that option with `--response-ckpt`, `--evaluate` and `--eval-matbench` for scoring. Never select a hyperparameter or normalize on a test fold. This is external-data transfer. Even after excluding matched components, upstream pretraining exposure cannot be ruled out.

## Data contract

[prepare_dielectric_dataset.py](scripts/prepare_dielectric_dataset.py) writes [manifest_dielectric.json](../public_epc_databases/08_dielectric_response/manifest_dielectric.json), [summary_dielectric.json](../public_epc_databases/08_dielectric_response/summary_dielectric.json), [matbench_dielectric.json](../public_epc_databases/08_dielectric_response/matbench_dielectric.json) and [SHA256SUMS](../public_epc_databases/08_dielectric_response/SHA256SUMS). The manifest itself is the tensor dataset. It retains excluded rows for audit. Use only the selected split, honor individual masks and map missing labels to no loss. The summary records the exact source hashes, threshold values, exclusions and group census.

* The 103 NIMS phono3py archives supply primitive lattice, atom order, masses, positions, Born charges and electronic permittivity on 272 sites. Check both primitive orders, periodic maps and NAC factor 14.4. Neither the 8,755 Scheme B relatives nor the synthetic equilibria supply new dielectric labels. Ionic and total labels are absent here. Gaps are unknown. Four wurtzite parents are flagged for possible cross-polymorph duplication.
* The [resubmitted MACE-Field release](https://github.com/mdi-group/2025-04-mace-field/releases/tag/resubmitted) has SHA-256 `b58ac226a9d4bc8d59e92eec2333383a64759b0ac42df9baf60e4526ca56f964`. Use only the aggregate `MP-Dielectrics-filtered.extxyz`, 5,274 material/task pairs and 89,208 sites. Never append its separate 5,281-row partition. The archive's `REF_epsilon_static` is electronic, `REF_polarizability` is ε∞−I and the nine site values are row-major field-first charges.
* [dielectric_mp_tasks.py](scripts/dielectric_mp_tasks.py) joins actual task IDs to [core task columns](https://materialsproject-parsed.s3.amazonaws.com/core/tasks/_delta_log/00000000000000000009.json) and [MP dielectric origins](https://materialsproject-build.s3.amazonaws.com/collections/dielectric/version=2026-09-28/part-00000-f078b9b8-0518-4085-8979-f1d2b01c5d4d-c000.zstd.parquet). All 5,274 geometries and dielectric tensors match raw task coordinates, species and ordering within numerical precision. The largest electronic and ionic discrepancies are about 4×10⁻⁸ and 5×10⁻⁸. Of these records 5,221 match nondeprecated origin, material ID and site count. The IEEE electronic tensors differ by over 10⁻⁶ in 3,517 comparisons. Never replace one axis convention with the other by key name. A change of lattice basis alone leaves Cartesian tensors unchanged. Reject ambiguous atom maps or a frame mismatch.
* A nested successful OUTCAR sample independently checks sign, orientation and indexing for 33 archive structures including asymmetric space group 9. There are no independent finite-field labels. The flattened core projection lacks an explicit success field. All 5,274 joined OUTCAR summaries report `is_stopped=False`. Require matched published origin and settings for eligibility and distinguish these checks from direct OUTCAR inspection. Store INCAR, PAW titles and hashes, spin information, gap, task type, run type and warnings when available. Preserve unknown U separately. No +U response is paired with unrelated PBE forces.
* Verify shapes, finiteness, periodic site symmetry, total ≃ electronic + ionic, dielectric skew before symmetrization, eigenvalues and both the summed Born residual norm and maximum absolute mean. Keep the original Born tensors, including 3,885 records with skew above 0.01. Reject mean ASR above 0.05, materially subunit electronic eigenvalues, identified metals and known gaps below 0.10 eV. Distinguish electronic roundoff, severe asymmetry and suspect soft ionic labels. No nominal-charge clipping. A gap alone cannot certify stability or absence of carriers.
* [dielectric_splits.py](scripts/dielectric_splits.py) builds connected components over normalized material and task namespaces, source parents, periodic structure matches, published Matbench matches and all 22,364 Scheme B rows. It matches positions modulo rotation, translation, wrapping, site permutation and cell representation using periodic fingerprints. A fingerprint is a conservative similarity test, with possible false matches and misses for substantially different relaxations. Existing assignments take precedence and conflicting components go to quarantine. A head split cannot undo trunk training. The second split additionally binds entire chemical systems and reserves Ti–O, Sc/Y/lanthanide and complex oxide systems with at least four elements. Trunk train or validation exposure disqualifies a target from this transfer test.
* [dielectric_matbench.py](scripts/dielectric_matbench.py) checks hashes, record order, all 4,764 original [scalar targets](https://ml.materialsproject.org/projects/matbench_dielectric.json.gz) and disjoint [official folds](https://github.com/materialsproject/matbench/blob/main/matbench/matbench_v0.1_validation.json). They contain 953, 953, 953, 953 and 952 test IDs. Score n = √(tr ε∞/3) only. Each test component is excluded from fitting and selection for that fold. Inspect the per-record trunk exposure alongside the aggregate result.

### Materialized census

| Dataset or split | Train | Validation | Test | Quarantine |
|---|---:|---:|---:|---:|
| NIMS primary | 70 | 6 | 4 | 23 |
| MACE-Field primary | 4,046 | 496 | 541 | 191 |
| **Primary total** | **4,116** | **502** | **545** | **214** |
| NIMS chemistry | 56 | 1 | 0 | 46 |
| MACE-Field chemistry | 3,022 | 328 | 1,611 | 313 |
| **Chemistry total** | **3,078** | **329** | **1,611** | **359** |

The primary split retains 5,163 of 5,377 structures and 86,401 of 89,480 sites. Of these structures 4,541 are PBE and 622 are PBE+U. All have active Born and electronic labels. There are 5,083 with active ionic and total tensors. QC removes 168 records. The 23 primary components with conflicting trunk assignments contain 52 records, six already excluded by QC. Both audits report zero active crossing groups under the specified match rules. There is **no eligible NIMS test record** in the chemistry split. The CLI abstains on an empty evaluation split and uses a predeclared final epoch when validation is empty.

The primary match uses 32 periodic neighbor distances per central species with both absolute and volume-normalized tolerances, detailed in the [data README](../public_epc_databases/08_dielectric_response/README.md). Closer shells alone conflate wurtzite and zincblende. Of the MP archive IDs, 179/18/25 overlap Scheme B CHGCAR train/val/test. The primary groups link 3,031 Matbench structures to response data and identify 242 Matbench records exposed to trunk training. The chemistry grouping links 3,716 and identifies 913 such exposures.

The chemistry test set includes 56 Ti–O structures, 456 structures containing Sc, Y or lanthanides and 842 oxides with at least four elements. Categories overlap. None of these retained targets appears in training or validation on this split.

| Generated file | SHA-256 |
|---|---|
| `manifest_dielectric.json` | `87da82262a2a08128158d4344b9dffd258f4a761372cda0ffc3ab63fb6edd594` |
| `summary_dielectric.json` | `06c6b2730a3bf04be2d2fa8d1bf58a60af70dfd3faf801a2dfbe38451970eb16` |
| `matbench_dielectric.json` | `0fd2da12fb881eb415781158768e7e7a9b56e2584da21c004a5e8974d0f87e43` |

## Response API and tensor convention

[dielectric.py](src/pxd_epc/dielectric.py) and the re-exported [_polar.py](src/pxd_epc/_polar.py) use one crystal per graph. Direct lattice vectors are rows. Energies, lengths, masses, charges, fields and angular rates use eV, Å, amu, positive elementary charge, V/Å and s⁻¹. Relative permittivity is dimensionless. Static tensors here are **clamped strain**, at the local zero-macroscopic-field reference.

The site matrix is \(Z^*_{I,ab}=\partial(d_a/e)/\partial u_{Ib}\), with field/polarization first, displacement second. Stack as \(Z=[Z_1\cdots Z_N]\) so that \(Zu\) is a dipole change in eÅ. Keep both tensor indices in physical xyz. For the bridge, \(P_c(x,y,z)=(y,z,x)\), \(v=P_c^Tv_c\), and

\[
\mathcal A(v)=\begin{pmatrix}0&v_z&-v_y\\-v_z&0&v_x\\v_y&-v_x&0\end{pmatrix},\quad
S(q)=\begin{pmatrix}
-q_2/\sqrt6+q_4/\sqrt2&q_0/\sqrt2&q_3/\sqrt2\\
q_0/\sqrt2&-q_2/\sqrt6-q_4/\sqrt2&q_1/\sqrt2\\
q_3/\sqrt2&q_1/\sqrt2&2q_2/\sqrt6
\end{pmatrix}.
\]

\(S\) already converts both axes. Under any orthogonal \(R\), \(v\mapsto\det(R)Rv\) and the matrices transform as \(RXR^T\). The test locks the e3nn component harmonic identity \(S(Y_2(P_c\hat x))=\sqrt{15/2}(\hat x\hat x^T-I/3)\). Keep the unsorted bridge layout.

| Input | Role |
|---|---|
| `flow_info["s_1"]`, 64 scalars | Invariant gates alongside a separate learned species embedding, signed asinh monopoles and 21 asinh powers |
| `h_1[:,128:188]`, 20 × 1o | Cartesian polar channels for directed bonds and optional distinct-channel products |
| `h_1[:,188:248]`, 20 × 1e | Axial readout for the skew sector |
| `h_1[:,328:408]`, 16 × 2e | Concatenate `coeff[:,:,4:9]` (three 2e shells) along multiplicity |

### Stage A

`BornChargeHead` uses unconstrained \(sI+\mathcal A(v)+S(q)\), with one scalar weight for each full multiplet. `--tensor-product` adds skew and STF projections of distinct polar dyads. For `--variant bond`, the full directed periodic list defines \(J_{ij}=(B_{ij}-B_{ji})/2\). Each oriented \(B\) includes ordered endpoint chemistry, scalar contexts, radial functions, an isotropic term, a bond dyad and both ordered polar dyads. The C² switch is \((1-t)^3(1+3t+6t^2)\) for \(t=\min(r/r_c,1)\). Scatter half the directed tensor with opposite signs at both ends. Preserve diagnostic pre-projection values. Subtract the per-crystal FP64 mean from predictions and clean labels. This enforces translation neutrality, without asserting integrability along polarization loops.

`EpsInfHead` uses Gaussian polarizability volumes in Å³,

\[
B=A/\sqrt{1+\|A\|_F^2/c^2},\qquad
\alpha_I=(\alpha_{\min}+\mathrm{softplus}(a_I))\exp B,\quad
\chi=\sum_I\alpha_I/|\det L|,\quad
\varepsilon_\infty=I+4\pi\chi.
\]

The bounded **exponent** remains traceless, so its matrix exponential has determinant one. Defaults are \(c=3,\ \alpha_{\min}=10^{-6}\). A phenomenological ablation replaces \(\chi\) by \(\chi+\gamma_{\rm LF}(4\pi/3)\chi\,\mathrm{solve}(I+c_{\rm sat}\chi,\chi)\) with nonnegative γ, default zero, and positive saturation scale, default one. It does not determine microscopic local fields.

Use a fixed SPD target \(Y\) and \(s=\|Y^{-1/2}(\hat Y-Y)Y^{-1/2}\|_F^2\). The robust loss is \(s/(\sqrt{1+s/\delta^2}+1)\). The optional log-Euclidean loss uses stable log1p divided differences and \(1/\lambda\) at equality in its **first-order** custom backward. Use the default relative loss for higher derivatives. Born errors use invariant Frobenius penalties per site. Report Cartesian component MAE and RMSE on the full tensor and its trace matrix, skew and STF projections, plus trace/3, raw and projected ASR diagnostics, parent-group bootstrap intervals and PBE/+U strata.

The pre-flow ablation uses `h_0`, `s_0` and a recomputed decoder output. The geometry control learns chemistry and periodic scalar, vector, axial and quadrupolar neighbor moments without evaluating the trunk in `response()`. Reuse the same grouped splits, seeds, label masks and selection criteria. No global normalization or persistent feature cache is fitted. Compare parent-level uncertainty over independent seeds before changing the trunk. The setup supplies no measured stress targets.

### Branches, gradients and serialization

`PxDUniResponseModel.from_base_checkpoint` restores the saved configuration and verifies external dependencies with `reinit_dead_screening=False`. `forward_graph(graph, regime="metal")` calls the original object. Use `model.metal` for legacy Wannier, spectrum, calculator and export calls. Its parameter gradient flags, buffers and mode do not change when the response modules train. A distinct, permanently frozen eval view (`model.base`) shares read-only weight storage. Do not mutate the base during a fit. The parameter whitelist includes only the active heads/control in A or the residual in B.

Use `regime="insulator"` only after establishing an insulating phase and keep it fixed across the entire trajectory. `evidence={"provenance": ..., "insulating": True, "gap_eV": ...}` enables explicit evidence checks. Unknown regimes and rejected evidence raise an abstention error. Supplying a regime without evidence is an explicit caller assertion. There is no DOS gate. The standalone Stage A potential remains the frozen baseline.

For forces and stress the wrapper deforms positions and lattice first, assembles the total energy and differentiates once. Set `graph.pos.requires_grad_(True)` for a live force Jacobian and `create_graph=True` for gradient-based force fitting. The Stage B reference uses a fixed unwrapped atom map and co-deforms under strain. A supplied reference tensor pair is held fixed under strain. With predicted reference tensors, retain their strain dependence. Keep a single reference for every displaced endpoint. Rebuild periodic edges at each endpoint. Check one-sided derivatives near the legacy C¹ cutoffs. Casting noisy FP32 forces to FP64 cannot restore curvature accuracy.

`save_checkpoint` writes a versioned sidecar of FP64 response weights. `from_checkpoint(response_path, base_path, ...)` checks the base file and loaded tensor digests, external EqV3/Eden hashes, forward configuration, response code revision, range convention, axes, units, irrep layout, scale audit and payload integrity. Trainer metadata binds split lineage, source manifest, parent records, calibration status and optimizer settings. Model changes require an explicit migration or refit. There is no learned uncertainty calibration in this release.

## Stage B and polar phonons

### Range separation

At fixed equilibrium sites \(\tau_I\), with unwrapped displacements \(u_I\), use

\[
E_{\rm LR}^{\rm sc}=\frac{2\pi C_e}{\Omega}
\sum_{K\ne0}\frac{e^{-\eta^2K^2/2}\,f(K)}{K^T\varepsilon_\infty K}
\left|\sum_I e^{-iK\cdot\tau_I} K^TZ_I(u_I-\bar u)\right|^2 .
\]

\(C_e=14.39964547842567\) eV Å. Sum both signs, omit only the uniform sector and center the Fourier rows to project both sides of the Hessian. The quintic C² taper equals one through 75% of the cutoff and falls to zero at the cutoff. Defaults are η = 1.5 Å and cutoff 4.5 Å⁻¹. This defines a fitted reciprocal split. There is no implicit real-space Ewald complement or Yukawa self correction. `long_range_energy`, `long_range_forces` and `long_range_ifc` use identical maps, units, reference tensors, volume and damping. Changing the split requires a new fit.

[HarmonicResidual](src/pxd_epc/_response_residual.py) fits local signed spring coefficients for linearized bond stretches and angular variations. The total energy is \(E_b+\Delta E_{\rm fit}+E_{\rm LR}\), with \(E_b=0\) in the independent control. Fit \(\Delta F_{\rm ref}-\Delta F_b-F_{\rm LR}\), including the actual base equilibrium endpoint. Keep the reference fixed and subtract the tail once. The harmonic correction vanishes with its first derivative at that reference. It cannot relax a nonstationary base into the correct equilibrium. A supplied reference-trained checkpoint requires `tensors=(born, eps_inf)` for the full supercell. To evaluate substitution, supply both predictions from the same reference. Predicted-tensor fits use `--lr-tensors predicted` and default to the live reference readout.

[NIMS harmonic extraction](src/pxd_epc/_response_residual.py) uses Phonopy with the supplied primitive map, symmetry tolerance and dedicated single displacements in 512- or 300-site cells. Remove mean force drift, reconstruct total periodic IFCs without NAC, retain raw diagnostics, symmetrize and project translations. The comparison mesh uses only first displacements from 64- or 72-site families. Double displacements and synthetic equilibria never become central force derivatives. The one-sided data retain finite-step uncertainty. Neither grid establishes convergence by itself.

[Training and evaluation](scripts/train_dielectric_response.py) measures signed force differences, projected IFC errors, standing waves in longitudinal and two transverse polarizations for each reciprocal axis, primitive versus repeated tensors, step sensitivity and Γ size dependence. Report reference and predicted long-range tensors separately. For each force law `response_swaps` evaluates the four \(Z,\Phi\) combinations at fixed geometry, then swaps electronic tensors for directional LO limits. Compare oscillator strength summed over each near-degenerate subspace and unstable-subspace recall. A uniform field couples only to the uniform sector of a perfect repeat. Accurate static response alone leaves folded dispersion untested.

`long_range_q_ifc` uses \(u_{Rj}=\exp(iq\cdot R)u_j\). `interpolate_polar_ifc` accepts the full unshifted Hermitian mesh, subtracts this same tail, Fourier-interpolates the short-range remainder and restores the tail at the requested q. At Γ, request a Cartesian direction only when a longitudinal limit is wanted. Apply the homogeneous term once. An external NAC-enabled solver must receive the corresponding zero-field IFCs.

`neutral_coulomb` is an independent diagnostic. Validate physical neutrality with a dtype- and size-aware FP64 reduction. Remove the entire zero Fourier component before division, including in the potential. The reciprocal potential has zero spatial mean. The finite Gaussian self integral uses the matching taper at exactly zero screening. It provides no claim about a continuous screening derivative there. The positive-screening metallic implementation is unchanged.

### Γ solver, fields and spectra

Use `model.force_constants(atoms, ...)` on a double-precision base or `force_constants_fd` on an FP64 force closure. The model method rebuilds neighbors for each signed displacement. The three default steps are 0.005, 0.010 and 0.015 Å. Record residual force, one-sided differences, IFC asymmetry, row and column sums, projection changes and inter-step differences. Central differences cost \(6N\) force calls per step plus a common equilibrium evaluation. Record backend, graph time, memory and wall time. Compare reverse-over-reverse derivatives on the supported backend. A fixed graph cannot certify cutoff crossing behavior.

For mass-weighted optical coordinates the existing `_optical_modes` returns signed energies \(h\) in meV and physical vectors \(V\) satisfying \(V^TMV=I\). With \(C=4\pi C_e/|\det L|\),

\[
k=\operatorname{sign}(h)\mu_s(10^{-3}h/\hbar_s)^2,\quad p=ZV,\quad
\varepsilon_{\rm ion}=C(p/k)p^T,\quad \varepsilon_0^\eta=\varepsilon_\infty+\varepsilon_{\rm ion}.
\]

Use \(\hbar_s=6.582119569\times10^{-16}\) eV s and \(\mu_s=1.036426965\times10^{-28}\) eV s²/Å² per amu. Apply no further mass scaling, EPC threshold or zero-point factor. `modal_response` returns signed curvatures and flags negative, unstable (\(k<-\mathrm{tol}\)), unresolved (\(|k|\le\mathrm{tol}\)) and near-soft (\(\mathrm{tol}<k\le10\mathrm{tol}\)) modes. Any unresolved or unstable optical mode, even one with zero charge, suppresses the static tensor. An empty optical subspace contributes zero.

For static derivatives, let \(W\) span the unweighted translation complement. `projected_response` uses \(A=ZW\), \(K=W^T\Phi W\), checks conditioning and the residual, and returns \(C A\,\mathrm{solve}(K,A^T)\) by Cholesky. Its tolerance is in eV/Å². The modal tolerance is in eV/(amu Å²). Use measured resolution appropriate to each operator.

`cartesian_wavevector` converts row coordinates by \(q_{\rm cart}=2\pi q_{\rm frac}L^{-T}\). With Cartesian direction \(n\), `nonanalytic_correction` returns \(\Phi^{NA}=C(Z^Tn)(Z^Tn)^T/(n^T\varepsilon_\infty n)\), or \(M^{-1/2}\Phi^{NA}M^{-1/2}\) when masses are supplied. Keep this term out of the static TO denominator. The determinant test compares the product of all LO/TO squared frequency ratios to \(n^T\varepsilon_0^\eta n/(n^T\varepsilon_\infty n)\).

`ir_permittivity` uses the \(e^{-i\omega t}\) convention and denominators \(k_\nu-\mu_s\omega^2-i\mu_s\gamma_\nu\omega\). Supply nonnegative damping rates, equal within a degeneracy. Broadening is assumed. `site_group_response` sums \(C\,\mathrm{sym}(p_{g\nu}p_\nu^T)/k_\nu\) over complete multiplets. The additive attribution includes cross terms and can be negative. `write_phonopy_born` verifies expansion on the supplied Phonopy primitive before writing row-major ε∞ and the actual independent-site tensors. The VASP factor excludes \(4\pi\). Preserve the parent primitive map and tolerance.

`harmonic_electric_enthalpy` adds \(-\mathcal E^T(d_0+Zu)-\Omega\mathcal E^T(\varepsilon_\infty-I)\mathcal E/(8\pi C_e)\) for a fixed insulating branch. Mixed derivatives recover the signed charges. The electronic response is linear. There is no inferred globally single-valued polarization, nonlinear-field response, microwave linewidth, ceramic microstructure or disorder model.

## Verification boundary

The final local run of `python -m pytest -q tests --tb=short --durations=10 -n 3` passed **108/108** in 368.76 s with no failures, errors or skips. All 70 existing tests and 38 dielectric tests ran. The 15 warnings were repeated PyTorch TorchScript deprecation notices. The optional parallel invocation used pytest-xdist with one OMP, MKL and OpenBLAS thread per worker. The serial command above requires only pytest and the project dependencies.

The CPU tests cover the native decoder's rotated density and shell order, exact intertwiners and active-bond tensors below 10⁻¹³, polar displacements and strain, repeated-eigenvalue gradients, isotope independence, non-symmetric charge orientation, stability, generalized LST, passivity, field reversal, translational projections, disrupted repeats, interpolation, neutral electrostatics, BORN expansion, training and checkpoint round trips. The metal regression compares complete deterministic forward trees, forces, stress, screening, probes, DOS, optional Wannier Hamiltonians, band alignment, transport spectra and \(T_c\). Construct FP64 CG coefficients initially for the representation tests. Converting old rounded buffers to double cannot recover that accuracy. No trained buffer is rewritten.

The local rocksalt MgO internal check gives TO 46.2873 meV, LO 84.4673 meV, ionic 7.5378 and static 10.7728. The 512-site harmonic cell gives 81.57 and 47.17 meV for the upper branches at \(2\pi/L\) with longitudinal and transverse polarization. These values use reference forces and NAC labels. MgO is a training parent.

Local CLI smoke runs used disposable standalone weights. All four Stage A variants saw identical train and validation groups with Matbench fold 1 excluded and reproduced their validation metrics after reloading. Both Stage B variants completed a single-group fit on zincblende AgI with wurtzite AlP validation, including the 300- and 72-site cell checks. These runs exercised the training and scoring paths without scoring the test set.

Do not infer a polar Hessian from a pooled force MAE. Before a material claim, verify the real backend and external model files, report failed and abstained cases, establish convergence in cell, strain, displacement and precision, test the long-wavelength acoustic and rotational behavior of the restored total IFCs, then repeat at independently relaxed geometries. Check unseen phases, vacancy orderings and charge compensation against matched reference calculations. No evidence here establishes MultiSC accuracy or transfer to a specific ceramic.

