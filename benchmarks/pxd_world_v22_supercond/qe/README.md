# NC wavefunctions and independent optical controls

## Electronic calculations

The two prediction inputs are separate equilibrium `pw.x` runs at the v2.1 geometries. Each contains 1,728 complex wavefunction files on a full unshifted 12³ k mesh and a 48³ charge grid. Each predictor receives zero displaced electronic calculations. Four additional SCFs provide held-out labels for the optical checks. The two displaced structures per material use the same k sampling density as equilibrium with symmetry enabled.

| Material | Equilibrium job | +0.01 Å job | −0.01 Å job | Cutoffs in Ry | Pressure in GPa | Mean validation gap in meV |
|---|---:|---:|---:|---:|---:|---:|
| MgB₂ | 328489 | 328491 | 328492 | 96 / 384 | −0.186 | 251.549462 |
| H₃S, a = 2.98 Å | 328490 | 328493 | 328494 | 84 / 336 | 202.553 | 61.544486 |

Both calculations used scalar PBE, Methfessel–Paxton smearing of 0.02 Ry and an SCF tolerance of 10⁻¹² Ry. [validation.json](validation.json) records XML energies, isolation from other bands, pressures, convergence, hashes, UPF source URLs and charges. The independent reference is the mean of the two positive gaps. The calculation uses the same displacement amplitude in both signs.

* MgB₂ uses opposite B displacements along y. The Γ doublet consists of bands 7 and 8 in one-based NC indexing.
* H₃S uses the normalized transverse/longitudinal H pattern of the v2.1 optical control, q = (½, 0, 0) and alternating sign along **a**₁. The 2×1×1 cell folds primitive band 5 at k = (±¼, 0, 0) to bands 9 and 10 at k′ = (½, 0, 0). The unperturbed doublet is obtained directly from the primitive equilibrium calculation. No extra undistorted supercell calculation was needed.

## Provenance

The site used `/path/to/hpc_home/apps/qe-env/bin/pw.x` v7.6 for the original Route A calculations and this work. Under `/path/to/hpc_home/running/PxD_EPC/bench_routeA`, both `MgB2_dfpt` and `H3S_175GPa_dfpt` use PAW inputs. Their `scf_coarse.in` and `scf_dense.in` specify 12³ and 24³ k meshes respectively, and `ph.in` uses interpolated EPC. The original launcher uses `qe_ph_fix/ph.x`. All four original UPF headers specify PAW.

| Element | Original Route A file | NC file in PseudoDojo | NC valence | NC model core |
|---|---|---|---:|---|
| Mg | Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF | Mg/Mg_std.upf | 10 | no |
| B | B.pbe-n-kjpaw_psl.1.0.0.UPF | B/B_std.upf | 3 | yes |
| S | S.pbe-n-kjpaw_psl.1.0.0.UPF | S/S_std.upf | 6 | yes |
| H | H.pbe-kjpaw_psl.1.0.0.UPF | H/H_std.upf | 1 | no |

The search for element-prefixed UPFs under the account home, `/public/soft`, `/public/software` and `/public/tools` also found legacy H-only BLYP NC and PBE ultrasoft files in LAMMPS examples. A consistent PBE NC set for all four came from [PseudoDojo scalar-relativistic PBE](https://github.com/PseudoDojo/ONCVPSP-PBE-SR/tree/823b18f7701b6303e0e69114eaa645173f706600). The original Route A PAW setup is a different electronic reference. H₃S has 204.110 GPa on the original coarse mesh and 204.656 GPa on its dense mesh.

## Operator checks

[hamiltonian.json](hamiltonian.json) checks the full equilibrium Hψ−εψ residual across all bands at four k points per system. Adding the NC projectors reduces RMS residuals from 51.67 eV to 0.619 meV in MgB₂ and 20.16 eV to 5.615 meV in H₃S. The latter includes high, empty bands. The two H₃S states in the folded optical pair each have about 0.242 meV residual. The local potential includes the analytic finite G=0 ionic term. No energy offset is fitted.

As a **validation-only diagnostic**, `check_response.py` substitutes the central QE valence-density difference into the Hartree and PBE derivative, adds analytic ionic, nonlinear core and KB derivatives and compares to held-out SCF gaps. This yields 251.648072 meV for MgB₂ and 61.540390 meV for H₃S. These numbers use displaced reference densities. They quantify the remaining operator and finite-step error and must be kept separate from zero-probe model results. The diagnostic also compares model responses with the same QE labels after projecting onto the optical mode and restoring the NC atomic derivative.

## Fixed-potential bands on the 24³ electronic mesh

[bands24.py](bands24.py) uses the same equilibrium density, FFT grids, wavefunction cutoffs and NC projectors as the operator check. It computes only eigenvalues of this fixed Hamiltonian. There is no second charge iteration or additional invocation of `pw.x`. Both crystals are centrosymmetric. The calculation averages V(r) and V(−r) to remove an inversion defect of at most 2.47×10⁻⁷ eV and uses the real part of the separable operator in the plane-wave basis. A real symmetric block Davidson solver acts by FFT, kinetic diagonal and projector products. Spglib maps each irreducible point back to the full mesh. The NPZ field `energies_eV[i,j,k,n]` is indexed at (i,j,k)/24.

| Check | [MgB₂](mgb2_bands24.json) | [H₃S](h3s_bands24.json) |
|---|---:|---:|
| Irreducible k points | 793 | 413 |
| Independent start job | 328512 | 328513 |
| QE-seeded job | 328516 | 328517 |
| Largest eigenvector residual across stored bands, meV | 0.988 | 0.995 |
| Matches to original 12³ states within 3 eV of the Fermi level | 3,538 | 1,839 |
| Largest absolute energy difference from those states, meV | 0.298 | 0.259 |
| Largest difference between starts over **all** 24³ energies, meV | 0.000183 | 0.003372 |

The first pass used low-kinetic-energy plane waves and seeded random directions. The second added projected 12³ orbitals. All 1,728 shared k points were checked, retaining the raw energy gauge. There were 29 and 5 energy differences above 5 meV, respectively, all more than 9 eV above the Fermi level. The largest differences were 0.525 and 0.745 eV. The original `pw.x` spectra themselves show comparable time-reversal discrepancies in the highest empty bands. These bands lie well outside the EPC integration window. The JSON files give both unrestricted and Fermi-window errors.

## Reproduction

The remote directory is `/path/to/hpc_home/running/PxD_EPC/v22/qe`. Use a new directory to repeat the jobs. The six `scf.in` files are included here. To regenerate them, run `python prepare.py` from this directory in the repository. Retrieve the UPFs using `python fetch_upf.py` on a machine with network access. Copy this directory including `pseudo/` to the cluster via `scp -O`. The scheduler commands below run via SSH stdin and `bash -l`. The audit scripts expect the package under `../epc/src`.

```bash
bash pw.sh submit mgb2/eq h3s/eq
bash pw.sh submit mgb2/plus mgb2/minus h3s/plus h3s/minus
# After the six jobs finish
bash audit.sh submit validation.py
bash audit.sh submit check_hamiltonian.py
bash audit.sh submit bands24.py mgb2 --cold
bash audit.sh submit bands24.py h3s --cold
# After the two independent initializations finish
bash audit.sh submit bands24.py mgb2
bash audit.sh submit bands24.py h3s
# After validation.json and model deformation arrays are available
bash audit.sh submit check_response.py v21 v22
```

The raw equilibrium wavefunctions and charge files remain under `{mgb2,h3s}/eq/out/*.save`. The independent validation densities are under the corresponding `plus` and `minus` directories. The last command writes `response_v21_v22.json` and needs both `../epc/{v21,v22}/{mgb2,h3s}/{converged,frozen_trial}_deformation.npy` sets.
