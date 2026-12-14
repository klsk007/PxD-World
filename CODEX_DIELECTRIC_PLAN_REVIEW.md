# PxD-EPC dielectric design review

**14 December 2026 · Design decision · Revise before implementation**

**Keep MultiSC as a candidate frozen baseline. Start the response work now. Redesign the insulating force path before claiming transferable polar phonons.** A successful fit to static response tensors would establish useful information in the representation. It would leave the long-wavelength force law untested. A new local trunk trained from scratch would face the same electrostatic limitation.

| Decision | Recommendation | Evidence needed to change it |
|---|---|---|
| Existing training | Leave it undisturbed. Run data, solver and equivariance work independently of its completion. | Select a checkpoint by held-out response and curvature tests once available. |
| Stage A | Proceed with a thin, separately saved tensor readout and a directional bond variant. Benchmark against a geometry-only model. | If frozen features lose to a matched geometry baseline on unseen chemistry or distortions, try an insulator-only copy with trainable upper layers. |
| Stage B | Make a consistent long-range split and folded-mode validation mandatory for large polar cells. Keep a separate, limited small-cell Γ baseline. | Accept the frozen local part only if its **residual** curvature, stability and transfer pass across sizes, phases and strains. |
| Stage C and ceramic claims | Defer nonlinear-field, microwave-loss, speed and superiority claims. | Require field-order consistency, relevant disordered structures, reference spectra and measured cost. |

**Scope.** I reviewed [the plan](UNIFIED_DIELECTRIC_PLAN.md), the six requested Python files, the supporting graph/backbone and data preparation paths, the [Scheme B summary](../public_epc_databases/manifests/pxd_epc_scheme_b_unified_summary.json), its row manifest and the local NIMS data. Source lines below refer to `src/pxd_epc/` unless otherwise marked. Checks used read-only local inputs and public data in memory. No job control, training, source edits or checkpoint changes. The local `checkpoints/` contained `PxD-ERC-Hyd81.pt` and `PxD-ERC-Wannier-Hyd81.pt`. **MultiSC itself was unavailable for this review.** Job state, runtime remaining, epoch numbers, validation figures, trained Wannier capability and end-to-end MultiSC accuracy are unverified.

P0 blocks the affected result or release. P1 can invalidate transfer, interpretation or reproducibility. P2 covers scope and evidence required for optional claims. A P0 on ionic response need not halt a standalone electronic-response experiment.

**Reading guide** · [Force evidence and screening](#1-what-the-model-actually-learns) · [Mode equations](#2-exact-γ-response-and-lo-convention) · [Polar supercells](#3-large-polar-supercells) · [Tensor heads](#4-tensor-heads-and-numerical-differentiation) · [Label census](#5-label-census-and-training-validity) · [Integration](#6-integration-and-release-gates) · [Acceptance tests](#7-recommended-sequence-and-stop-conditions)

## 1. What the model actually learns

### P0 · The force metrics do not certify a polar Hessian

Plan lines 5–17 infer accurate Γ restoring forces from a pooled validation force error, a density error and a training force-difference error. The inference fails even if all three reported numbers are correct.

* The summary has **22,364 frames, 22,294 distinct geometries, 718,156 atoms**, split 17,684 / 2,463 / 2,217 train / validation / test. There are 20,765 force frames, 1,599 MP charge-density frames, 1,057 Fermi-DOS labels and 8,654 paired references. The force and MP density subsets are disjoint. The 11,388 Alexandria frames are **low-dimensional**. The manifest supplies no count of verified insulating bulk phases.
* Every active row sets `include_energy=false` and `include_stress=false`. `trainer.py:519–549` drops those targets. There is no supervised stress term for plan line 99 from this manifest. A conservative energy can learn from forces, but its energy offsets and homogeneous strain dependence are underconstrained.
* `trainer.py:969–985,997–1027,1067–1120` averages component errors within frames. Paired ΔF uses a live reference in training. Validation here does not report ΔF, projected IFC errors, frequencies or oscillator strengths. Density error probes a different observable. Core trainer parameter groups do not train a Wannier head.
* NIMS-only check using the actual stored pairs and the training MAE aggregation, predicting **zero ΔF**, gives **8.08 / 10.09 / 12.65 meV/Å** on the three splits. Even zero absolute force scores 9.97 meV/Å on NIMS validation including references. The plan's global 10.11 has a different population and cannot be compared directly. Many weakly responding atoms dilute the mean. Even a 2 meV/Å error on one 0.03 Å linear response corresponds to 0.067 eV/Å² in that component. The quoted training MAE is no bound on any projected curvature.

**Fix.** Hold geometry fixed first. Measure signed optical curvatures, unstable-mode recall, mode-subspace oscillator strengths, longitudinal/transverse force projections and static response by parent. Then test model-relaxed geometries separately. For one contribution proportional to $p^2/\lambda$, the relative error to first order is $2\delta p/p-\delta\lambda/\lambda$. A small absolute error can change the sign of a soft mode. Log the four combinations of reference/predicted $Z$ and reference/predicted $\Phi$ on the same cell to isolate the bottleneck, then swap $\varepsilon_\infty$ for LO tests.

### P0 · A positive screening mass cannot deliver the insulating limit

[model.py:580–668](src/pxd_epc/model.py#L580) computes $E_b=E_{\rm base}+E_{\rm epc}+E_{\rm screen}$. `flow_epc.py:587–596,645–647,676–738,796–810` injects the potential and polar field **during** integration and calls the same layer again at the end. `epc_functional.py:95–193` reads multipole powers, relaxation features and directional contractions. The learned charges, dipoles and deformation coefficients have no imposed equality to polarization derivatives. Removing only the final screened energy leaves the feedback in the other terms. `disable_screening=True` changes the trajectory and still reports a predicted `k_tf`.

* `model.py:41–57` gives a default 4 Å bridge cutoff, two Heun steps and a 4.5 Å⁻¹ reciprocal cutoff. These are defaults. `backbone.py:342–374` has three standalone interaction blocks. EqV3 uses an independent on-the-fly graph and layer hooks (140–213). Neighborhood moments, the neighbor correction, successive velocity evaluations and the decoder add more hops. No single 4 Å bound describes the full force field. Reciprocal terms, neutrality and cell averages already couple the whole cell.
* `screening.py:52–53,136–157,271–282` enforces positive initialization and $k_{\rm TF}=\mathrm{softplus}(f(\langle s\rangle))+10^{-3}$ Å⁻¹. The value is learned independently of any exact compressibility identity. For longitudinal dipolar fluctuations the small-wavevector factor scales as $q^2/(q^2+k_{\rm TF}^2)\to0$. The insulating limit contains $q_aq_b/(\mathbf q^T\varepsilon_\infty\mathbf q)$, finite and direction dependent. Global averages may single out exactly Γ but do not supply that limit. Finite-cell fits can conceal this difference. A nonzero floor alone does not quantify the error at any particular 200-atom cell size.

**Fix.** Preserve the legacy metal route. Give the insulator a separate range-separated harmonic or conservative force route (§3). Benchmark frozen screened features, pre-flow features and an independently fitted short-range model. Refit the upper layers or separate the local insulator branch if the frozen energy's residual cannot be represented. Replace the trunk only after a matched-data, matched-cost comparison shows persistent errors or a demonstrated symmetry/derivative failure that a side branch cannot correct.

### P0 · The proposed zero-screening guard leaves a NaN path

Plan lines 23–27 propose guarding only `e_g0` below $10^{-6}$. That branch is unreachable in the usual forward pass. Directly calling `solve_electrostatics` at zero is singular. `screening.py:336–351` uses **both** $k_0Q^2/2$ in the energy and $k_0Q$ in `phi`, which is fed to the next flow step. A direct CPU test with neutral $q=(1,-1)$, zero dipoles and a 4 Å cube gave NaN energy and both potentials at zero. Subtracting the mean need not give a bitwise zero sum. A hard threshold is not $C^\infty$.

**Fix.** Keep the legacy positive-$k$ expression on its original route. For a distinct neutral Coulomb route, validate neutrality before evaluation, omit the entire zero Fourier component from both energy and potential, choose zero mean reciprocal potential and reject physically charged inputs absent a defined background. Use FP64 reductions and a tolerance scaled to dtype, site count and absolute charge. Branch **before** division. A masked `where` containing a division by zero can still poison backward. Preserve the zero geometry/parameter derivatives of the omitted component. Test energy, potential, field, first and second derivatives, including cells with no nonzero vectors inside the cutoff. Never interpret this fix as generating the physical $Z^*,\varepsilon_\infty$ kernel.

**P1 · Self term.** At positive cutoff the fixed Gauss–Legendre nodes in `screening.py:88–134` are strictly positive, so the discrete sum is finite at zero. The continuum monopole integral has $C_q(k)-C_q(0)=-C_e|k|+O(k^2)$, with $C_e=$ `COULOMB_EV_A`. This follows by integrating $-k^2/(g^2+k^2)$ near the origin. The finite quadrature has zero slope at zero. Do not infer uniform derivative accuracy near zero. For an anisotropic Ewald kernel derive the matching self term, or define the smooth reciprocal term directly as part of a fitted split.

## 2. Exact Γ response and LO convention

### P0 · The analytical mass factor is correct for the abstract eigenvector. Applying it to the returned vector would be wrong

Plan lines 65–75 switch between two eigenvectors. [wannier_epw.py:1702–1724](src/pxd_epc/wannier_epw.py#L1702) is unambiguous. Let $u$ be atom-major Cartesian displacements in Å, $M=\mathrm{diag}(M_I)\otimes I_3$ with masses as numerical amu, $T=\mathbf1_N\otimes I_3$, and $\Phi=-\partial F/\partial u$ in eV/Å² under fixed strain and zero macroscopic field. Use the [VASP field-first convention](https://vasp.at/wiki/index.php/Born_effective_charges)

$$
Z_{a,I b}=Z^*_{I,ab}=\frac{\Omega}{e}\frac{\partial P_a}{\partial u_{Ib}}
=\frac{1}{e}\frac{\partial F_{Ib}}{\partial \mathcal E_a},
\qquad ZT=0 .
$$

$P$ is polarization, $Z$ is the dimensionless $3\times3N$ concatenation of site tensors in units of positive elementary charge. In these axes the dipole change in $e$Å is $Zu$. OUTCAR and py4vasp conventions can be transposes of each other. Test an asymmetric site tensor. A cubic example cannot detect this error.

1. `_project_force_constants` computes $P_T\,\mathrm{sym}(\Phi)\,P_T$ with $P_T=I-TT^T/N$ in **unweighted** coordinates. Record raw symmetry and row/column-sum errors before applying it.
2. Complete QR gives $Q$ spanning the orthogonal complement of $M^{1/2}T$. The code sets $B=M^{-1/2}Q$, solves $B^T\Phi B=U\Lambda U^T$, and returns **`vectors` $=V=BU$**, with $V^TMV=I,\ V^TMT=0,\ V^T\Phi V=\Lambda$. The plan's $\tilde e=QU=M^{1/2}V$. Therefore **$p=ZV$**, once.
3. `optical` is signed **meV**, $h_\nu=\mathrm{sgn}(\lambda_\nu)\sqrt{|\lambda_\nu|}\,10^3\hbar_s/\sqrt{\mu_s}$. Lines 46–49 use $\hbar_s=6.582119569\times10^{-16}$ eV s and $\mu_s=1.036426965\times10^{-28}$ eV s²/Å² per amu. Equivalently use 0.6582119569 and 103.6426965 **together** in fs. The multiplier is 64.6541513443 meV for unit curvature. Using raw meV as eV makes the ionic answer $10^6$ too small. Mixing seconds and fs in a squared frequency introduces a factor $10^{30}$ or its inverse.
4. In a field in V/Å the harmonic energy in eV is $\tfrac12u^T\Phi u-\mathcal E^TZu$. The mode amplitudes at equilibrium are $\Lambda^{-1}p^T\mathcal E$. Dividing the induced dipole by volume and converting to relative permittivity gives

$$
C=\frac{4\pi C_e}{\Omega},\quad C_e=14.39964547842567\ {\rm eV\,Å},\quad
\lambda_\nu=\mathrm{sgn}(h_\nu)\mu_s(10^{-3}h_\nu/\hbar_s)^2,\quad
\varepsilon_{\rm ion}=C\,p\Lambda^{-1}p^T,\qquad
\varepsilon_{\rm static}^{\eta}=\varepsilon_\infty+\varepsilon_{\rm ion}.
$$

$C$ has units eV/Å², $p$ has units amu$^{-1/2}$ and $\lambda$ has units eV/(amu Å²). The plan's $4\pi$ is **required** because `screening.py:35` defines $C_e=e^2/(4\pi\epsilon_{\rm vac})$. No other $e^2$, $4\pi$, $2\pi$, zero-point factor or electronic screening divisor belongs in this sum. Use the volume and normalization of the same cell. This is a harmonic, fixed-strain response. A stress-free piezoelectric crystal can have an additional strain-mediated term.

**Reference implementation contract** for positive masses, finite FP64 tensors and a separately established curvature uncertainty `tol_k`, in the same units as `k`. Use a stable reference geometry.

```python
phi = _project_force_constants(phi_raw)
h, V = _optical_modes(phi, masses)
Z = born.permute(1, 0, 2).reshape(3, 3 * len(masses))   # born[I, field, displacement]
C = 4 * math.pi * COULOMB_EV_A / torch.linalg.det(cell).abs()
k = h.sign() * AMU_TO_EV_S2_A2 * (1e-3 * h / HBAR_EV_S).square()
if not torch.isfinite(k).all() or (k <= tol_k).any():
    raise ValueError("Unstable or unresolved optical subspace")
p = Z @ V
eps_ion = C * ((p / k[None, :]) @ p.T)
```

**P0 · Stability and gradients.** Lines 1719–1722 only remove numerical zeros. Lines 1928 and 2012–2015 apply an EPC-specific default 18 meV cutoff and zero-point normalization. Neither belongs here. Sum all resolved stable optical modes, including weak ones. Negative $h$ denotes instability. Squaring it without retaining the sign would disguise that instability. Report negative, unresolved and near-soft curvatures separately, including nonpolar instabilities. Reject a saddle as a stable equilibrium prediction. Do not silently floor, drop or take absolute values. Determine `tol_k` from displacement-step, numerical precision, force uncertainty and cell convergence. A large positive ionic response alone does not establish instability.

For a static solver or differentiable loss, take an orthonormal basis $W$ of $T^\perp$ independent of masses and geometry. With $K=W^T\Phi W,\ A=ZW$,

$$
\varepsilon_{\rm ion}=C A\,\mathrm{solve}(K,A^T).
$$

Use a positive-definiteness/conditioning check and a Cholesky solve with three right-hand sides. Translation gauges give the same result because $ZT=0$. Handle an empty optical subspace as zero ionic response. This also proves static isotope independence for fixed $\Phi,Z,\Omega$. A matrix-free projected Hessian solve can give the static quantity without all modes. Check residuals and stability independently. Avoid differentiating individual eigenvectors within degenerate subspaces. If optimizing forces through a predicted Hessian, budget for higher mixed derivatives.

### P0 · Specify the missing nonanalytic correction and its domain

For a **Cartesian** direction $n$ and $b=Z^T n$, solving the source-free longitudinal Maxwell condition $n^TD=0$ yields a depolarizing field. The extra positive restoring term is

$$
\Phi^{\rm NA}=\frac{C\,bb^T}{n^T\varepsilon_\infty n},\qquad
D^{\rm NA}_{I\alpha,J\beta}=\frac{C}{\sqrt{M_I M_J}}
\frac{(\sum_a n_a Z^*_{I,a\alpha})(\sum_b n_b Z^*_{J,b\beta})}
{n^T\varepsilon_\infty n}.
$$

With lattice rows $L$, convert reciprocal fractional row vectors by $q_{\rm cart}=q_{\rm frac}\,2\pi L^{-T}$ and normalize a nonzero direction. Add **$\Phi^{\rm NA}$** before calling `_optical_modes` for a directional limit, or add **$D^{\rm NA}$** to an already mass-scaled dynamical matrix. In the optical basis diagonalize $\Lambda+C(p^Tn)(p^Tn)^T/(n^T\varepsilon_\infty n)$. This mixing generally precludes assigning independent scalar shifts to each TO mode. The term is even under $n\to-n$, PSD, rank at most one and annihilates translations in the appropriate metric. Keep it out of the zero-field static denominator. See [Gonze and Lee](https://doi.org/10.1103/PhysRevB.55.10355) and [Phonopy's NAC formula](https://phonopy.github.io/phonopy/formulation.html#non-analytical-term-correction).

**Checks performed with the repository functions.** For $\Phi=2\begin{pmatrix}1&-1\\-1&1\end{pmatrix}\otimes I$, $Z=[3I,-3I]$, $\Omega=64$ Å³, $\varepsilon_\infty=5I$:

| Masses (amu) | TO (meV) | LO along x (meV) | Correct ionic xx | Extra mass division |
|---|---:|---:|---:|---:|
| 16, 48 | 26.3949 | 49.6942 | 12.723137 | 0.636029 |
| 26, 78 | 20.7059 | 38.9834 | 12.723137 | 0.391403 |

Reversing $\Phi$ gives negative signed energies. A stronger regression for a stable multimode system follows from the matrix determinant lemma. The product of all directional squared frequencies divided by the product of zero-field squared frequencies must equal $(n^T\varepsilon_{\rm static}^{\eta}n)/(n^T\varepsilon_\infty n)$. Compare whole multiplets at degeneracies.

**Additional asymmetric test performed.** CPU FP64, seed 272, five sites, masses $(137.327,47.867,15.999,15.999,15.999)$, $\Omega=64$, $\Phi=P_T(X^TX+3I)P_T$ for a 15×15 standard-normal draw, followed by mean-projected normal site tensors. The modal answer matched the projected static solve within $2.7\times10^{-15}$ in max absolute component, also after reversing the mass list. With electronic diagonal $(5,4,2)$ and off-diagonals $(xy,xz,yz)=(0.4,-0.2,0.1)$, the maximum absolute determinant-ratio error over 32 random directions was $4.2\times10^{-14}$ or less. Transposing the site tensors changed a static component by **3.51**. This exposes an axis error that ASR and parity tests alone miss.

## 3. Large polar supercells

### P0 · Tin foil removes the homogeneous field only

A periodic zero-field IFC is a **total** periodic curvature. For a supercell of $m$ identical primitive cells, its reciprocal lattice is the union of $\mathbf q_{\rm fold}+\mathbf G_{\rm prim}$ over commensurate primitive wavevectors. Only the exact $\mathbf K=0$ sector is excluded by the macroscopic boundary condition. Longitudinal modulations at nonzero $\mathbf K$ still generate bound charge and restoring fields. Replicating a short-range model does not manufacture this interaction.

There is an important qualification to plan lines 14–17. In a perfect repeat the site charges repeat. Each normalized folded mode carries a cell phase $e^{i\mathbf q\cdot R}/\sqrt m$. At a nonzero folded wavevector the phase sum vanishes, so the **homogeneous** mode charge is zero. The uniform sector has $p_{\rm sc}=\sqrt m\,p_{\rm prim}$ and $\Omega_{\rm sc}=m\Omega_{\rm prim}$. Thus exact replication leaves $\varepsilon_{\rm ion}$ intensive **even if a model has wrong folded frequencies**. A Γ-only NAC cannot fix modes orthogonal to $Z$. In a vacancy-ordered or disordered bronze the small-cell translation need not be a symmetry. The modes can mix, borrow oscillator strength and modify the static tensor. An actual 200-atom primitive cell may have no exact smaller-cell unfolding.

**Local counterexample.** In `03_nims_phonondb_vasp/raw/rocksalt-MgO_phono3py_params.yaml.xz` the separate 512-atom harmonic cell has side 17.02262754 Å. For each of the two +0.03 Å x displacements of sublattice $j$, form
$K_{ij}(q)=-\sum_{l\in i}\cos[q\cdot(r_l-r_j)]F_{lx}/0.03$.
Symmetrize the two-by-two result and mass-scale it. At $|q|=2\pi/L=0.369108$ Å⁻¹ the upper branch is **81.57 meV for $q\parallel x$ and 47.17 meV for $q\parallel y$**. Both are Γ of the supercell. This is an estimate from finite displacements, including short-range dispersion. The entire difference cannot be assigned to electrostatics.

At Γ, averaging the two diagonal restoring constants gives 4.94513 eV/Å². With the two-sublattice ASR, primitive volume 19.26814 Å³, masses 24.305 and 15.9994, $Z^*=\pm1.9922767 I$ and $\varepsilon_\infty=3.235 I$, the same formulas give approximately **46.29 meV TO, 84.47 meV LO, 7.54 ionic and 10.77 static**. Use this training parent only as an internal consistency test.

### P0 · Define a matched force split to avoid double counting

Choose one consistent decomposition. A practical **harmonic reference** option is a smooth long-range reciprocal energy. Let $\tau_I$ be fixed equilibrium coordinates, $u_I$ unwrapped displacements relative to the reference, $\bar u=N^{-1}\sum_Iu_I$, and evaluate $Z^*,\varepsilon_\infty$ at the reference. For both signs of each vector use

$$
E_{\rm LR}^{\rm sc}=\frac{2\pi C_e}{\Omega_{\rm sc}}
\sum_{K\ne0}\frac{w(K)}
{K^T\varepsilon_\infty K}
\left|\sum_I e^{-iK\cdot\tau_I}
 K^T Z^*_I(u_I-\bar u)\right|^2,\qquad
w(K)=e^{-\eta^2|K|^2/2}.
$$

$K$ runs over supercell reciprocal vectors, $\eta$ is a range-separation length and $w(0)=1$. Centering implements a double-sided translational projection of the unweighted Hessian. Charge ASR alone need not cancel the individual finite-$K$ phases of a rigid displacement. Preserve Hermiticity, test the acoustic dispersion and rotational sum rules, and recheck strain derivatives. This Gaussian convention defines a tail with its own short-range remainder. See [Monacelli and Marzari, especially the reference, double-counting and sum-rule discussion](https://arxiv.org/pdf/2412.01642).

1. For every reference and supercell, compute $\Phi_{\rm LR}$ or $F_{\rm LR}$ with the **same** PBC, volume, atom map, tensors, damping and cutoff at training and evaluation. For a true anisotropic dipole Ewald implementation include the complementary real-space interaction, reciprocal term, self subtraction, consistent on-site/ASR terms and specified surface boundary. Verify convergence and independence of the Ewald splitting parameter. A reciprocal-only fitted split instead requires refitting the residual when its range changes. Do not substitute the latent Yukawa self coefficients.
2. With a retained frozen model $b$, fit
   $\Delta\Phi_{\rm fit}=\Phi_{\rm ref}^{E=0,\rm sc}-\Phi_b^{\rm sc}-\Phi_{\rm LR}^{\rm sc}$,
   or train the total conservative energy $E_b+\Delta E_{\rm fit}+E_{\rm LR}$ against the original data. The equivalent force target is $F_{\rm ref}-F_b-F_{\rm LR}$ and similarly for paired differences. Blindly adding the tail to a fit to full forces can double count analytic and finite-wavevector electrostatics. A branch trained only on unsplit Γ errors may compensate at one size and fail at the next. If the residual remains long-ranged, refit an independent short-range insulator model after subtracting the tail. Test reference tensors first, then model tensors to quantify train/inference mismatch.
3. For interpolation of existing total IFCs, subtract the same periodic long-range contribution on the commensurate mesh, interpolate the short-range residual, restore the long-range term at the requested $q$. At Γ omit the homogeneous term unless a directional limit is requested. Add that limit **once**. Do not add a second NAC through an exporter or external solver. Verify exact recovery on the input mesh. Beyond leading order, test sensitivity to higher multipoles and strain coupling where acoustic or piezoelectric dispersion matters.
4. Validate polar standing waves with longitudinal and transverse displacements at several sizes, directions and aspect ratios. Compare $-\Delta F/\delta$ projected onto the imposed pattern, branch subspaces and the small-$q$ limit. Also test primitive versus exact repeats, permutations, atom wrapping and disrupted repeats. A global $3\times3$ dielectric tensor is an effective-medium approximation in a heterogeneous cell. Test against ordered configurations before extrapolating to random vacancies.

**P1 · Reference validity.** This quadratic energy has zero force at its reference. It cannot establish equilibrium, reconstruct permanent dipoles of arbitrary configurations or guarantee anharmonic forces during diffusion. A structure-dependent extension must define the reference under strain, image tracking and permutation, and differentiate all live position/cell dependence including phase, volume, screening, charges and damping. Recomputing a new zero-displacement reference at each displaced configuration destroys the restoring force. Silently detaching changing tensors generally breaks energy–force consistency. Restrict the first release to harmonic neighborhoods or build and validate a separate conservative polarization model.

## 4. Tensor heads and numerical differentiation

### P0 · Convert the cyclic e3nn basis on both tensor axes

The plan's parity decomposition is right. Both axes transform as $1o$, and $1o\otimes1o=0e\oplus1e\oplus2e$. The missing coordinate change is consequential. `graph.py:312–325` forms $r_{IJ}=r_J-r_I+S_{IJ}L$ and emits Cartesian and cyclic vectors. `backbone.py:140–142,210–213,386–393` and `screening.py:150–153,350–351` confirm the cyclic basis. `flow_epc.py:25–35,54–70,238–242,287–323` defines the unsorted layout. Do not sort irreps, collapse parity partners, or use the polar dipole slice for a skew tensor.

| Irrep | Zero-based slice of `out["h_1"]` | Reshape after slicing | Use |
|---|---|---|---|
| 64×0e | 0:64 | N × 64 | Prefer `out["flow_info"]["s_1"]` standardized at 547–550 |
| 64×0o | 64:128 | N × 64 | Reserved zero block in this bridge |
| 20×1o | 128:188 | N × 20 × 3 | Polar features, may enter even tensor products |
| 20×1e | 188:248 | N × 20 × 3 | Axial, skew part of $Z$ |
| 16×2o | 248:328 | N × 16 × 5 | Wrong parity for direct tensor readout |
| 16×2e | 328:408 | N × 16 × 5 | Symmetric traceless part |

Use `GROUPS` or a keyed $(\ell,p)$ lookup with dimension assertions. The native `c_rho` is actually `out["coeff"]`, shape $(N,3,49)$, with natural parity, $\ell=2$ slice `[:,:,4:9]` and monopoles `[:,:,0]` (`flow_epc.py:861–909,939–946`). Concatenate the three shells to the 16 channels **along multiplicity**, then reduce multiplicities with scalar-gated weights shared across all $m$. `epc_functional.py:95–105` supplies signed asinh monopoles and 21 asinh mean powers. `z_embed` belongs to specific modules. Define explicitly whether to reuse or train a separate embedding. Eden uses an external reshaping/probe path (950–991). Verify with a rotated density reconstruction and shell-order fixture on the actual decoder.

Define $P_c(x,y,z)^T=(y,z,x)^T$. Under any orthogonal $R$, the internal rotation is $P_c R P_c^T$. For pooled axial components $v_c$, set $v=P_c^Tv_c$ (row indexing `[..., [2,0,1]]`). Then $v'=\det(R)Rv$. Use the plan's sign

$$
\mathcal A(v)=\begin{pmatrix}0&v_z&-v_y\\-v_z&0&v_x\\v_y&-v_x&0\end{pmatrix}.
$$

This is minus the conventional cross-product matrix. For orthonormal Frobenius coordinates use $\mathcal A/\sqrt2$ and scalar $s I/\sqrt3$. With the plan's unfactored $zI+\mathcal A$ absorb the scales in learned outputs and specify the convention for decomposed labels.

For $q=(q_0,\ldots,q_4)$ already in the **cyclic-input e3nn** basis, the following is the **final physical xyz** matrix. With $d=\sqrt6,\ r=\sqrt2$,

$$
S(q)=\begin{pmatrix}
-q_2/d+q_4/r & q_0/r & q_3/r\\
q_0/r & -q_2/d-q_4/r & q_1/r\\
q_3/r & q_1/r & 2q_2/d
\end{pmatrix}.
$$

Equivalently construct $B_{ijk}=\sqrt5\,\mathrm{wigner\_3j}(1,1,2)_{ijk}$ in FP64 and return $P_c^T(\sum_k B_{::k} q_k)P_c$. Do **one** of the two conversions. The explicit formula fixes the phase. Check the installed library against the [e3nn harmonic convention](https://docs.e3nn.org/en/stable/api/o3/o3_sh.html) via

$$
S(Y_2(P_c\hat x))=\sqrt{15/2}\,(\hat x\hat x^T-I/3)
$$

for `normalize=True, normalization="component"`. Check that $S$ preserves norms and both maps satisfy $Z'=RZR^T$ under proper rotations, mirrors and inversion. For inversion alone all even blocks are unchanged. No componentwise activation, bias in $\ell>0$, independent $m$ normalization or dropout is allowed in this linear intertwiner. The orthogonal Wannier90 orbital transform at `wannier_epw.py:110–134` is a different target basis.

**Tests and limits.** Local CPU PyTorch 2.12.1, e3nn **0.4.4**, FP64, 40 normalized random directions, one QR rotation, a reflection and inversion gave maximum harmonic identity error $2.7\times10^{-15}$, STF covariance $3.4\times10^{-15}$ or less and axial skew covariance below $6\times10^{-16}$. The local e3nn is older than `pyproject.toml`'s ≥0.5.1. Repeat on the training stack and lock the basis fixtures. A separate synthetic five-site standalone/native flow check with nonzero screening projections gave errors around $10^{-10}$ after default construction then `.double()`, falling below $3\times10^{-16}$ with FP64 CG buffers regenerated in memory. `backbone.py:229–233` and `flow_epc.py:238–242` can construct constants in default precision. Casting rounded constants later cannot recover the lost bits. Audit saved readout, radial and hidden scale buffers for constancy over each $m$ multiplet (`flow_epc.py:85–126,179–184,318–319,626–627`). Keep any precision upgrade isolated from the legacy route. Neither this test nor formal equivariance certifies the external EqV3/Eden checkpoint, graph tie handling or GPU reduction order.

### P1 · A large Born charge is representable. Transfer under bond distortion is the harder test

In a local insulating polarization branch with occupied Wannier centers $r_n$ and occupancies $f_n$, the dipole in units of $e$ is $\sum_I Z_I^{\rm core}R_I-\sum_n f_n r_n$ up to a lattice quantum. Its displacement derivative contains $Z_I^{\rm core}I_3-\sum_n f_n\,\partial r_n/\partial R_I$. This explains how motion of electronic centers on several bonds can produce a charge far from a formal valence. Neither a ground-state monopole nor a fitted Hamiltonian spectrum by itself fixes this derivative.

A cubic Ti site permits $zI$ with $z\simeq+7.3$ from one unrestricted scalar. The existing site features already encode neighbors. A large magnitude alone proves no need for extra edges. The concern is that a scalar-gated linear combination can only span the **available** axial and STF features at that site. Frozen multipoles supervised on ground-state densities need not resolve changes of hybridization along Ti–O chains, strain, vacancies and symmetry lowering. See [Ghosez et al. on dynamical charge transfer](https://arxiv.org/abs/cond-mat/9805013).

**Fix and ablation.** Start with the gated readout. Compare a tensor-product readout adding $1o\otimes1o\to1e,2e$ using distinct channels, and a directional bond residual with smoothly cut off periodic edges. A concrete conserving construction for each paired edge $(i,j,S)$ and $(j,i,-S)$ is

$$
B_{ij}=f_c(r)\,[a_{ij}I+b_{ij}(\hat r\hat r^T-I/3)+c_{ij}\hat r\,d_{ij}^T+d'_{ij}\hat r^T],
\qquad J_{ij}=(B_{ij}-B_{ji})/2 .
$$

Here $a,b,c$ are invariant **ordered-endpoint** functions of chemistry, radial basis, $s_i,s_j$ and scalar contractions. The $d,d'$ are polar Cartesian vectors from the endpoints or neighboring bonds. A single $\hat r\hat r^T$ gives no skew part. Symmetric endpoint weights would cancel the even dyads under antisymmetrization. Accumulate $\sum_j J_{ij}$ once on the full directed graph, or scatter $+J,-J$ once per undirected image pair. This construction conserves the tensor sum. It makes no claim to measure a microscopic current. It cannot create missing nonlocal physics by itself.

Apply $\tilde Z_i-\langle\tilde Z\rangle_{\rm cell}$ to the site part **per crystal** for neutral insulating cells at each strained and displaced geometry. Both terms then have zero sum, including their derivatives at fixed atom count. Sum in high precision and record raw and projected ASR errors. Project clean reference labels consistently. Do not erase real asymmetry by symmetrizing $Z$. Charge ASR and the acoustic projection of $\Phi$ are distinct constraints. Test symmetry-equivalent sites, replicated cells, finite differences of $Z$ under strain and polar displacement, and a chemistry holdout containing Ti–O and rare-earth environments. Compare trace, skew and STF errors separately. If the frozen model's features collapse, add trainable geometry updates or unfreeze an isolated copy before broad retraining.

**P1 · Topology.** Plan line 31 overstates the obstruction. For dimensionless charges the line integral $\int Z_I^*\,dR_I=(\Omega/e)\Delta P$ has units of length. An insulating adiabatic loop may transport a quantized charge, possibly zero. It need not equal the bare ionic charge. A gapped path and a specified polarization branch matter. A globally single-valued periodic dipole cannot carry nonzero winding. This does not force singularities on every switch. A local branch, or explicit transport plus a periodic residual, can be differentiated. See [Jiang, Levchenko and Rappe](https://arxiv.org/abs/1106.2836). Direct $Z$ is practical for equilibrium linear response but ASR alone does not enforce $\partial_{Jc}Z_{I,ab}=\partial_{Ib}Z_{J,ac}$ at fixed cell. Check local closed loops or enforce mixed derivatives of a common enthalpy before field-driven dynamics.

### P0 · Do not backpropagate through an eigenvector reconstruction at degeneracy

Plan lines 45–60 and 98 combine spectral tanh, exponential and a log loss. An analytic matrix function can be smooth at repeated eigenvalues while naïve eigenvector backward divides by zero. On this CPU, for both $4I$ and $\mathrm{diag}(3,3,5)$, backward through `(U * evals.log()) @ U.T` from `torch.linalg.eigh` with a summed output produced nonfinite gradients. Direct `torch.matrix_exp` gradients were finite. See [PyTorch's eigenvector warning](https://docs.pytorch.org/docs/stable/generated/torch.linalg.eigh.html). Isotropic jitter does not split repeated eigenvalues. Fixed-axis noise breaks symmetry.

**Recommended first version**

* Use a dimensionless symmetric traceless $A$, $B=A/\sqrt{1+\|A\|_F^2/c^2}$ for $c>0$, and $\alpha_I=(\alpha_{\min}+\mathrm{softplus}(a_I))\,\mathrm{matrix\_exp}(B)$ in Å³. This bounds the anisotropic factors by $e^{\pm c}$ and preserves tracelessness of $B$. Exponentiation alone has no such bound. Spectral tanh generally destroys tracelessness. If indispensable, evaluate $\tanh A=(\exp(2A)+I)^{-1}(\exp(2A)-I)$ via a solve with bounded inputs. Avoid entrywise tanh on a tensor.
* Pool $\chi=\sum_I\alpha_I/|\det L|$ and start with $\varepsilon_\infty=I+4\pi\chi$. The atomic sum is extensive, the result intensive assuming replicated features agree. Only the total electronic susceptibility must be PSD in the intended gapped static regime. A positive decomposition at every site is an inductive bias. Exclude metals, avoid using vacuum-padded cells as bulk labels and mask missing tensors.
* For a simple differentiable loss take the Frobenius norm of $Y^{-1/2}(\hat Y-Y)Y^{-1/2}$ with $Y$ a fixed SPD target and robustify its squared norm $s$ by $\delta^2(\sqrt{1+s/\delta^2}-1)$. Compute the target transform without gradients. This is a relative-error objective. If retaining the log loss, apply the same invariant robust penalty to $\|\log\hat Y-\log Y\|_F^2$. Componentwise Huber on a matrix is frame dependent, also for $Z$. Weight crystals or sites explicitly to avoid a large-cell bias.
* **Exact log derivative.** A custom first-order backward may use the spectral decomposition $X=U\mathrm{diag}(\lambda)U^T$ outside eigenvector autograd. For upstream symmetric $G$, return $U[L\odot(U^T G U)]U^T$, with $L_{ij}=(\log\lambda_i-\log\lambda_j)/(\lambda_i-\lambda_j)$ and the **repeated-value limit $1/\lambda_i$**. Use stable divided differences, e.g. `log1p` near equality and a series for very small gaps, never form a masked $0/0$. For higher derivatives, prefer a tested differentiable matrix-function routine or the solve quadrature $\log X=\int_0^1[I+t(X-I)]^{-1}(X-I)\,dt$ with convergence checked across the spectrum. Test `gradcheck`, and `gradgradcheck` where needed, on cubic, uniaxial and nearly repeated spectra. Use FP64 and disable mixed precision for these checks.

**P1 · Local fields.** For $x>0$ the proposed eigenvalue map is $1+4\pi x[1+\gamma(4\pi/3)x/(1+c_{\rm sat}x)]$. For $c_{\rm sat}>0,\gamma\ge0$ it is positive, pole-free and increasing. The amplification saturates while the permittivity keeps growing. This phenomenological scalar enhancement preserves eigenaxes and leaves the microscopic local-field problem unsolved. Effective polarizabilities fitted to DFPT already have freedom to absorb local fields, so $\gamma$ and atomic $\alpha$ are poorly identifiable. Ablate with $\gamma=0$ first. If kept, constrain $c_{\rm sat}$ positive, use `solve(I+c_sat*chi, chi)`, symmetrize roundoff and check eigenvalues. Document Gaussian polarizability-volume units. A dataset field equal to $\varepsilon_\infty-I$ is not an atomic Å³ polarizability.

## 5. Label census and training validity

### P0 · There are several different denominators for MP availability

I checked a versioned [MP Open Data](https://docs.materialsproject.org/downloading-data/aws-opendata) snapshot and public task-derived data. Counts below refer to those files. A timestamped live authenticated API count is not established.

| Source inspected | Verified coverage | Interpretation |
|---|---|---|
| [Summary schema](https://raw.githubusercontent.com/materialsproject/emmet/main/emmet-core/emmet/core/summary.py#L217-L226) | **0 direct per-site BEC fields** | `e_electronic`, `e_ionic`, `e_total` and `n` are scalars. No 3×3 labels in those fields. |
| [MP dielectric 2026-09-28 Parquet](https://materialsproject-build.s3.amazonaws.com/collections/dielectric/version=2026-09-28/part-00000-f078b9b8-0518-4085-8979-f1d2b01c5d4d-c000.zstd.parquet) | **7,332** nondeprecated material IDs and distinct dielectric origin tasks, all with finite 3×3 `electronic`, `ionic` and `total`. **0/7,332** direct `born`. | `e_*` are traces divided by three. No structure column in this file. Get the matching task geometry. |
| [Flattened MP core tasks](https://materialsproject-parsed.s3.amazonaws.com/core/tasks/_delta_log/00000000000000000009.json) | 7,332/7,332 origins joined. **0 populated** `output.outcar.born` for this storage route. | Seven files, 44 row groups, zero nonnull numeric leaves in that field. These physical schemas omit `calcs_reversed`. A null path does not establish absence from VASP. |
| [Full task JSONL index](https://materialsproject-parsed.s3.amazonaws.com/tasks_atomate2/format=jsonl/manifest.parquet) | All 7,332 origin IDs indexed in 575 compressed shards. [One inspected shard](https://materialsproject-parsed.s3.amazonaws.com/tasks_atomate2/format=jsonl/nelements=3/symmetry_number=121/dt=2011-05-13-23-58-29-000000.jsonl.gz) had **35/35** matching tasks with site-shaped `calcs_reversed[0].output.outcar.born`. | The full shard set totals 19,498,805,340 compressed bytes. Only the index and a sample were checked for this route. No extrapolation from the 35. |
| [MACE-Field MP release](https://github.com/mdi-group/2025-04-mace-field/releases/tag/resubmitted), `MACE-Field-MP-Dielectrics.zip` | **5,274** distinct material/task pairs with finite `REF_becs:R:9` on **89,208 sites**, and finite electronic, ionic and total matrices in `MP-Dielectrics-filtered.extxyz`. **5,221** match this snapshot by material ID, origin task ID and site count. | Strongest immediately reproducible large paired training candidate in this audit. It requires provenance, frame, functional and split checks. |
| [Separate MP DFPT phonon records](https://materialsproject-build.s3.amazonaws.com/static-collections/phonon/phonon_method=dfpt/part-00000-25e5c7d0-1051-468f-b0c5-fda071deaa6e-c000.zstd.parquet) | **1,513/1,513** have finite site-shaped `born` and finite `epsilon_electronic`. 1,377 also have `epsilon_static`. | Use `len(structure.sites)` where `nsites` is null. 1,288 materials overlap the 7,332. |
| [Separate MP Pheasy phonon records](https://materialsproject-build.s3.amazonaws.com/static-collections/phonon/_delta_log/00000000000000000013.json) | **13,052/26,330** with finite site-shaped `born` and `epsilon_static`, 13,278 without the pair. | 3,570 materials overlap the 7,332. Confirm the BORN-file convention per workflow. |

**What the counts mean.** The plan's “~2,500+” is an unsupported budgeting number. The [MACE-Field raw analysis CSV](https://raw.githubusercontent.com/mdi-group/2025-04-mace-field/main/scripts/Dielectrics/analysis_outputs/summary_raw.csv) has 7,332 distinct historical pairs with finite BEC ASR norms, of which 7,241 match the snapshot's material, origin and site count. These scalar diagnostics document wider historical coverage. The CSV itself omits the tensors. In the ZIP the three separate splits have 4,225 / 528 / 528 unique records, **5,281** combined. The aggregate file's IDs are a subset with seven fewer entries. Pin one version. Do not stack both. The direct in-memory scans establish 5,274 finite payloads and 5,221 matched payloads. Live API retrieval rates may differ.

For the separate phonon data, join `identifier` to exploded `task_ids` of nondeprecated [materials records of the same release](https://materialsproject-build.s3.amazonaws.com/?list-type=2&prefix=collections/materials/version=2026-09-28/). The DFPT set maps to 1,512 materials. Pheasy gives 13,030 linked materials and 22 unmatched identifiers. The intersection **within the 7,332** is 936. Thus **3,922/7,332** have a phonon BEC candidate by material ID and **3,410** lack one in these two partitions. This union is neither a same-calculation join nor an upper limit on BEC availability. Do not sum these routes.

**Extraction and QC contract**

1. Normalize IDs using [MP's AlphaID mapping](https://docs.materialsproject.org/data-production/identifiers), keeping material and task namespaces distinct. For the snapshot, read `origins[name=="dielectric"].task_id`. Select the successful corresponding DFPT calculation and preserve its exact final lattice, atom order, run type, task gap, pseudopotentials, U settings, spin state, warnings and source version. Probe the nested OUTCAR route above, version-specific [DielectricProperties.born_charges](https://materialsproject.github.io/emmet/_reference/emmet.core.vasp.calculation.DielectricProperties.html), and the matching raw VASP output where available. Log missing, duplicate and invalid data separately. Read only the tensor columns needed for public Parquet audits. The flattened task join gave part counts 0 / 2,399 / 0 / 1,209 / 3,723 / 1 / 0, with `statistics.num_values=0` for the Born numeric leaf in all groups.
2. **Avoid an IEEE/Cartesian frame mismatch.** [Emmet's dielectric builder](https://raw.githubusercontent.com/materialsproject/emmet/main/emmet-core/emmet/core/polar.py#L47-L69) converts tensors to IEEE axes. The [MACE-Field extraction code](https://github.com/mdi-group/2025-04-mace-field/blob/main/scripts/Dielectrics/get-mp-dielectrics.py#L1209-L1265) prefers endpoint dielectric tensors and takes the structure and charges from the task. Verify the particular archive against task tensors before training. Prefer a single raw task frame for all three. Otherwise obtain the physical orthogonal transform $R$, site permutation $\pi$ and periodic image map. Transform both tensors by $R X R^T$ and assign site $i$ to $\pi(i)$. A change of integer lattice basis alone is not a Cartesian rotation. Verify a low-symmetry asymmetric case, finite-field sign and symmetry-equivalent sites. Reject ambiguous mappings.
3. Do not map by key spelling. [Legacy phonon migration](https://github.com/materialsproject/emmet/blob/main/emmet-core/emmet/core/phonon.py#L650-L662) maps total to `epsilon_static` while the [BORN loader](https://github.com/materialsproject/emmet/blob/main/emmet-core/emmet/core/phonon.py#L805-L830) can put the **electronic NAC dielectric** there. The MACE bundle's `REF_epsilon_static` denotes electronic response and `REF_polarizability` is $\varepsilon_\infty-I$. Require exact shapes, finiteness, $\varepsilon_{\rm total}\simeq\varepsilon_\infty+\varepsilon_{\rm ion}$ and consistent settings. Macroscopic symmetric tensors cannot uniquely recover site $Z$ even with known $\Phi$ (at least $Z\to-Z$ is invisible). Mask missing labels independently.
4. The 7,332 origin tasks split into **6,079 GGA and 1,253 GGA+U** DFPT dielectric tasks, with 63 output gaps below 0.10 eV. Tag from actual task inputs. Separate unknown U from zero. Report PBE and +U results separately and avoid mixing a +U response with unrelated PBE forces as a controlled reference. A gap threshold alone cannot diagnose free carriers or structural stability.
5. Log antisymmetry before symmetrizing the dielectric. In the MP snapshot 1,590 electronic tensors have max absolute antisymmetry above $10^{-6}$, three symmetrized minima are below one, two negative, and 28 ionic tensors have largest symmetrized eigenvalue above 500. Use magnitude-aware tolerances. In the 5,274-file scan, `mp-18310` has an electronic minimum about 0.9999999, `mp-556005` about −3.19, and `mp-10161` exceeds the plan's mean Born threshold (0.05845). Distinguish roundoff, failed calculations and physical softening. Record both $\|\sum Z\|$ and max absolute mean. Preserve nonzero Born skew. **3,885** archive frames have $\max|Z-Z^T|>0.01$. Only 111 contain Ti, with max absolute Ti component 8.46. Validate anomalous values rather than imposing a nominal valence cap.

### P0 · The local NIMS labels are real but sparse and strongly symmetry restricted

[Local NIMS directory](../public_epc_databases/03_nims_phonondb_vasp/) contains `raw/`, `extxyz/`, `manifest_phonondb_pbe.json`, `summary_phonondb_pbe.json` and `phono3py_103compounds_fd_PBE_README.md`. All **103** compressed `raw/*_phono3py_params.yaml.xz` files have **`nac.born_effective_charge`** of shape (number of primitive sites,3,3), **`nac.dielectric_constant`** of shape (3,3) and `nac.unit_conversion_factor=14.4`. They are already available without extracting a standalone `BORN` or downloading more data. The [NIMS MDR index](https://github.com/atztogo/phonondb/blob/main/mdr/phono3py_103compounds_fd_PBE/README.md) also links the calculation settings.

| Local quantity | Verified result |
|---|---|
| Primitive structures and sites | 103 and 272. Train 80 / 214, validation 13 / 34, test 10 / 24. |
| Families | 37 rocksalt, 33 zincblende, 33 wurtzite. 70 chemical systems, 12 spanning splits. No Ti or rare-earth training example in this subset. |
| Tensor checks | Maximum absolute summed Born residual $2.22\times10^{-16}$, maximum off-diagonal about $4.33\times10^{-8}$, skew at roundoff. Electronic eigenvalues 1.775–25.985. Only 29 anisotropic electronic tensors. |
| Example | Wurtzite GaN has Ga diagonal $(2.624005,2.624005,2.770775)$ and electronic diagonal $(5.908,5.908,6.059)$. |
| Unified force rows | 103 × 85 = 8,755. 6,800 / 1,105 / 850 split. 103 synthetic equilibria, 338 `d1` and 8,314 `d2` displacement records. |
| Dedicated harmonic data | 70 × 2 single displacements of 512-site cells, 33 × 6 of 300-site cells, in `phonon_supercell` and `phonon_displacements`. These are distinct from the selected 64/72-site force frames. |

**Immediate extraction sketch** using a safe YAML loader and compressed streams. Construct the cell from the same primitive lattice, symbols, masses and fractional `coordinates` and validate the phono3py primitive mapping before any symmetry reduction.

```python
with lzma.open(path, "rt", encoding="utf-8") as fh:
    obj = yaml.safe_load(fh)
prim, nac = obj["primitive_cell"], obj["nac"]
Z = np.asarray(nac["born_effective_charge"], dtype=np.float64)
eps = np.asarray(nac["dielectric_constant"], dtype=np.float64)
assert Z.shape == (len(prim["points"]), 3, 3) and eps.shape == (3, 3)
assert np.isfinite(Z).all() and np.isfinite(eps).all()
```

* [The fetch script](scripts/fetch_public_epc_databases.py#L1214-L1301) reads `displacement_pairs` and subsamples. Lines 1357–1402 synthesize **zero** equilibrium forces and omit stress and energy. Of 8,652 displaced rows, 8,141 move two distinct sites at a $10^{-6}$ Å tolerance. These data can train forces. They are not 8,652 central derivatives or independent BEC labels. Reconstruct harmonic IFCs using the dedicated larger-cell sets with phono3py symmetry expansion, residual-force handling and convergence checks. Keep all relatives of a parent together. Do not copy equilibrium labels onto displaced structures.
* NIMS alone cannot supervise the axial readout or establish oxide transfer. Some wurtzite GaSb, InAs, InN and InSb NAC tensors coincide numerically with zincblende counterparts. Flag for provenance and gap checks rather than assuming distinct high-quality labels. MgO is training, both GaAs polymorphs are validation, wurtzite SiC is training and zincblende SiC test. BaTiO₃ and TiO₂ are absent. Obtain phase-specific, strain-resolved and vacancy-ordered holdouts before a bronze claim.

### P0 · The proposed split rule misses demonstrated leakage

The local `02_mp_vasp_chgcars/legacy_summary_manifest.parquet` indexes chemistry, IDs and paths. The 1,599 active CHGCAR entries do not supply DFPT tensors. Exactly **257** overlap the 7,332 by normalized material ID (201 / 22 / 34). The 5,274 aggregate archive overlaps **222** (179 / 18 / 25). Its separately distributed training file includes **11 local validation and 15 local test IDs**, and its test file contains **31 local training IDs**. These are ID-level conflicts, independent of any later geometry matching.

**Fix.** Build connected groups from normalized material and task identifiers, structure matching modulo primitive/conventional/supercell choices, site permutations and rotations, parent displacement families, duplicates and near-identical relaxations. Keep a second, stricter chemistry/prototype transfer split. Freeze existing held-out groups. If an intended test group already reached trunk training, quarantine it from a strictly unseen test or retrain a clean fold. Resolve conflicting assignments at group level and publish attrition. An already-trained representation cannot be made unseen by changing a head's split.

[Matbench dielectric](https://github.com/materialsproject/matbench/blob/main/matbench/matbench_v0.1_dataset_metadata.json) has 4,764 scalar targets. Use its actual targets and five official folds. $\sqrt{\mathrm{tr}(\varepsilon_\infty)/3}$ is the MP scalar convention. It cannot validate anisotropy, BEC or ionic physics. The [released structure-matching analysis](https://github.com/mdi-group/2025-04-mace-field/blob/main/scripts/Dielectrics/MP-Dielectrics-filtered-vs-matbench-dielectric-overlap.json) reports **2,894** matched Matbench records for its 5,281-record version. Exclude every fold's test relatives from response fitting, model selection and normalization, and disclose upstream pretraining exposure. Report external-data transfer separately from a strictly fold-isolated benchmark. Never tune on test or present a fit to all MP tensors as blind cross-validation.

## 6. Integration and release gates

### P0 · A head attached to the Python object is insufficient

| Location | Failure mode | Required design change |
|---|---|---|
| `model.py:580–668` | No `regime`, `born` or dielectric return path. `s_1` is nested. | Wrap the unchanged metal model. For Stage A, freeze **all** parameters, including `potcar_ref`, set the base to eval, run `forward_graph(..., compute_forces=False)` and train separate modules outside its no-grad context on `h_1`, `coeff`, `flow_info["s_1"]`, species and geometry. Key caches by geometry/order, cell, dtype, checkpoint and configuration. |
| `model.py:594–612,645–697,698–827` | Forces/stress are computed inside the call. Attaching a new energy after that gradient yields stale forces. Eval can clone/detach positions or free the graph. | In the new route assemble the total energy on the **same live** deformed positions and cell before taking the gradient. Return updated energy, forces, stress and attribution. Alternatively expose a pure energy closure and differentiate it once. Keep geometry gradients through frozen parameters. Explicitly request higher derivatives for force fitting. |
| `trainer.py:43–56,247–269,528–549,821–847,866–875,946–1029,1067–1120` | No dielectric schema, masks, groups or validation. All frozen existing groups trigger an empty-optimizer error. `self.model.train()` resets module modes. | Use a response dataset/trainer with parent IDs, tensor axes, task settings, masks, uncertainties, split lineage, independent head groups and a gradient whitelist. Hold frozen modules in eval. Use live paired endpoints, method-aware weights, validation by parent and tensor metrics. Require real stresses before enabling that loss. |
| `model.py:60–99,319–411,436–545` | Explicit checkpoint lists and config validation. A dynamic module or `extra` payload gets no automatic restoration. A Wannier head is optional. | Save a versioned response payload bound to the base hash, external EqV3 and Eden hashes, code revision, irrep layout, units, calibration, split, target convention and range split. Strictly validate and round-trip it alongside the original checkpoint. Preserve `reinit_dead_screening=False` and the saved forward configuration. Refuse missing dependencies or unsupported settings. |

**P0 · Remove the DOS sigmoid from the production energy path.** `epc_functional.py:216–232` sums positive site terms into **states/eV per cell**. Exact replication multiplies that value by $m$. The proposed fixed threshold can change the regime of the same material and destroy extensivity. The optional DOS model is not a calibrated gap classifier. Only 1,057 Scheme B frames have DOS labels. Even a normalized sigmoid is nonzero on metals. For $E=E_b+g(R)\Delta E$,

$$
F=F_b+g\Delta F-\Delta E\nabla g .
$$

The last term makes a constant shift in the force-trained adapter observable, and the Hessian contains additional gate derivatives. Detaching a changing gate would violate conservativity. Select an explicit insulating or metallic branch with a gap/provenance check and an abstain state. Keep the regime fixed over displacements, strain and each trajectory. If a classifier assists triage, validate an intensive DOS per volume or atom, smearing and uncertainty. Keep it outside the differentiable energy route.

**P1 · Quantify preservation.** The metal branch should call exactly the old path, bypassing new computation and state mutation. Test identical checkpoint/configuration, mode flags, buffers, edge order, dtype and hardware before and after head training and save/load. Compare energy components, forces, stress, density probes, screening outputs, DOS, and where present $H(R)$, band alignment, EPC spectra and $T_c$. Test absent optional modules. Use bitwise comparison on a deterministic backend, otherwise measure repeated-run variation and publish tolerances. Distinguish unchanged weights from unmeasured physical fidelity. The plan's “0.0%” and automatic-gate bound have no evidence.

### P1 · Hessian and cost assumptions require backend tests

* `wannier_epw.py:1763–1832` uses $[F(-\delta)-F(+\delta)]/(2\delta)$ and stores the displaced coordinate as a row, equivalent after symmetrization. It also computes a full Wannier derivative tensor. Implement a force-only solver. Rebuild edges for each displaced geometry or prove a padded edge list covers it. Use FP64 throughout the path where supported, compare several displacements such as 0.005, 0.010 and 0.015 Å, and report residual forces, symmetry error, ASR error and changes after projection. Casting the resulting forces to double cannot repair noisy float32 evaluation.
* In eval mode set the caller's `graph.pos.requires_grad_(True)` **before** the forward for a live force Jacobian (`model.py:596–608,681–687`). For an energy closure use `compute_forces=False` with live positions. Check reverse-over-reverse or Hessian-vector products against central differences. A small standalone fixed-graph CPU Hessian can run. EqV3 creates NumPy/ASE objects, installs hooks and casts to external batch dtypes (`backbone.py:144–184`). Reciprocal enumeration extracts host scalars (`screening.py:179–185`). Do not promise `torch.func` compatibility or full FP64 precision until tested on that stack.
* The raised cosines at `flow_epc.py:152–160,553–559,875–878` and `epc_functional.py:174–187` are generally $C^1$ at the cutoff. Shells near 4 Å in oxides can cross it, altering second derivatives. The reciprocal taper at `screening.py:233–238` has a related strain issue. Compare one-sided curvatures and step convergence. Use at least $C^2$ switching in new branches. Changing trained envelopes requires controlled refitting and regression.
* Central differences cost **$6N=1,200$ force evaluations at 200 atoms** before relaxation, convergence studies or symmetry reduction. Direct reciprocal work per evaluation scales like $N N_G$ at fixed cutoff with $N_G\propto\Omega$. Chunking limits intermediate size. Total compute and retained autograd state can still be large. Profile graph builds, peak memory, precision and wall clock. For static-only response consider projected iterative solves. For full spectra use validated symmetry reduction or batched Hessian products. Parameter counts, training-hour estimates and “seconds” remain unmeasured.

### P1 · Field response and observables require a defined thermodynamic model

For a local insulating branch in eV, dipole $d_0$ in $e$Å and field in V/Å, a consistent matter enthalpy through second order is

$$
\mathcal F=E_0-\mathcal E^T d_0(R)
-\frac{\Omega}{8\pi C_e}\mathcal E^T(\varepsilon_\infty(R)-I)\mathcal E+O(\mathcal E^3).
$$

Then $\partial d_0/\partial u=Z$. A purely quadratic correction cannot supply the linear Born coupling. A quadratic model with a linear term has constant clamped-ion susceptibility at fixed geometry. Relaxation can still give nonlinear ionic tunability. For genuine electronic field dependence include higher orders consistent with point symmetry or a validated field-conditioned energy. Nonresonant Raman derivatives require the geometry dependence of the clamped-ion tensor. A finite-field label count alone does not guarantee them. Check mixed derivatives, branch continuity, field reversal, cell conventions and insulating stability throughout. Vanishing identically at zero field for every geometry preserves the zero-field potential derivatives but does not guarantee correct mixed derivatives.

**P2 · IR, sublattices, export and experiment.** For the $e^{-i\omega t}$ convention in a diagonal damping approximation use

$$
\varepsilon(\omega)=\varepsilon_\infty+
C\sum_\nu\frac{p_\nu p_\nu^T}
{\lambda_\nu-\mu_s\omega^2-i\mu_s\gamma_\nu\omega}.
$$

Use angular frequencies and nonnegative damping rates in s⁻¹, check the zero-frequency limit and passivity. The labels here do not determine linewidths, microwave loss, conductivity, temperature renormalization, grain boundaries or porosity. State assumed broadening. For a site group $g$ define $p_{g\nu}=\sum_{I\in g}Z_I V_{I\nu}$. A symmetric additive attribution is $C\,\mathrm{sym}(p_{g\nu}p_\nu^T)/\lambda_\nu$. Group self-squares alone lose cross terms. Contributions can be negative. Combine degenerate multiplets and avoid double counting shared oxygens. This convention is nonunique and differs from the [elemental-unit decomposition study](https://www.nature.com/articles/s41524-024-01366-8).

For [Phonopy BORN export](https://phonopy.github.io/phonopy/input-files.html#born-optional), use its calculator default or appropriate conversion factor (about 14.4 for VASP, **without** $4\pi$), row-major Cartesian $\varepsilon_\infty$, then tensors for symmetry-independent primitive atoms in Phonopy's actual order. Symmetrize over the verified space group only where justified. Round-trip expansion and compare directional LO eigenvalues for a low-symmetry crystal. Preserve the exact primitive matrix, map, tolerances and units.

**P2 · Scope of a bronze demonstration.** Explicitly model integer occupancies, orderings, vacancies, charge compensation, rare-earth valence, magnetism and functional settings for $\mathrm{Ba}_{6-3x}\mathrm{RE}_{8+2x}\mathrm{Ti}_{18}\mathrm O_{54}$. Check species support, including the 1–99 graph constraint (`graph.py:20–36`). Use an ensemble and report spread, relaxed geometry and phase. Compare against matched direct calculations for smaller ordered cells, then sample larger ones. A 3D periodic harmonic bulk response cannot be validated by vacuum-diluted 1D/2D data or equated to a ceramic microstructure measurement. Cubic BaTiO₃ is a useful anomalous-charge and instability test. Use a verified stable phase for a finite harmonic static benchmark.

## 7. Recommended sequence and stop conditions

1. **Now** — fix the tensor convention and benchmark split in a design specification. Build a versioned data inventory with independent masks. Reproduce the isotope, asymmetric Born, inversion, degeneracy, Γ/LO determinant, MgO folded-mode and neutral-screening tests. These are independent of MultiSC completion.
2. **When weights are available** — audit the real backbone, decoder, buffers and support files. Establish the deterministic metal baseline. Compare frozen on-site, on-site plus directional residual, and a geometry-only control on identical grouped splits. Score MAE per tensor sector, ASR before projection, stress/strain sensitivity, uncertainty and held-out chemistry. If the former two lose consistently to geometry alone, fine-tune a separate insulator copy with upper blocks unfrozen. Check independent seeds and parent-level uncertainty before deciding to replace a backbone.
3. **Before reporting ionic permittivity** — require stable reference phases, convergence with step and cell, equality of modal and projected-solve responses, and reference/prediction factor swaps. Test the long-range split on several commensurate meshes and perturbed repeats. Reject any version that reproduces Γ alone while missing the longitudinal limit, that changes regime on replication, or that hides unstable modes.
4. **Before a general model claim** — predeclare accuracy targets by application and reference noise, include all failures and abstentions, bootstrap by parent, audit train/test relations and repeat metal checks after serialization. If the residual remains systematically size dependent, redesign the insulating force branch before scaling training. No evidence here warrants discarding the ongoing checkpoint or promises zero new reference calculations for the target ceramics.

**Reproducibility note.** SHA-256 prefixes at review time were `951422d7dad1` (plan), `d3ea1b09fc60` (summary), `0f9b598fb04d` (model), `2b96b4b3ccc2` (flow), `e55d5f5ce141` (screening), `46be3b82bf72` (functional), `753e660df193` (Wannier) and `798d18051715` (trainer). The MP dielectric Parquet SHA-256 is `e7ce0a5cd6266845934a7c279f86094caac456974ad30c96ee535766df32099c`. The inspected release ZIP SHA-256 is `b58ac226a9d4bc8d59e92eec2333383a64759b0ac42df9baf60e4526ca56f964`. Counts describe observed file contents before physics and leakage filters. The report's proposed implementation changes and acceptance tests have not been applied to the project.
