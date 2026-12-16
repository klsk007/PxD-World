# Dense phonons and independent reference data

The two arms use identical primitive cells, atomic masses, q grids and normalization. For each material the `_ml.npz` and `_dfpt.npz` files contain signed `energies_meV[q,mode]` and complex, mass-weighted, unit-norm `eigenvectors[q,mode,atom,xyz]`. The physical displacement of atom *a* in cell *R* is proportional to `exp(2πi q·R) e[a] / sqrt(masses[a])`. The cell vectors are rows in Å, positions are Cartesian Å and `qpoints` are fractional reciprocal coordinates in `numpy.ndindex` order. Omitting the first three Γ translations by rank is essential. The raw MgB₂ DFPT translations have negative frequencies and the raw H₃S translations are slightly positive.

## ML forces

The ML arm uses the frozen OMat24 energy gradient, central differences of ±0.01 Å, translationally averaged force constants and a projection onto the internal subspace at Γ. The available Hyd81 force checkpoints saw H₃S at this same lattice parameter during training, so using them here would compromise the holdout. Neither reference dynamical matrices nor reference electron–phonon couplings enter the ML arm. Every q point is commensurate with the force supercell, which contains 432 atoms for MgB₂ and 864 atoms for H₃S. The smaller density-response supercells used to obtain the electronic vertex are separate.

Job 328487 saved the completed MgB₂ forces and modes before exhausting GPU memory on H₃S. An unbatched retry on a free L40 also exceeded memory. A test with three lower-symmetry H₃S subcells produced inconsistent matrices on overlapping q points (up to 5.5% of the largest matrix entry), so these were discarded. Job 328503 evaluated H₃S in the full 6³ supercell by batching Equiformer attention over groups of 144 target atoms. Every target retains its full list of neighbors. The maximum difference between batched and unbatched forces in a 2³ displaced cell was 1.41 × 10⁻⁶ eV/Å.

| Material | ML Γ mode (meV) | QE Γ mode (meV) | Full-mesh sorted MAE (meV) |
|---|---:|---:|---:|
| MgB₂ E₂g doublet | 60.773 | 73.213 | 0.732 |
| H₃S lowest optical triplet | 80.901 | 71.764 | 11.554 |

The MAE ranks each spectrum by signed energy and skips the three Γ translations. It averages over all remaining modes at all q points. All retained ML frequencies are positive.

## QE reference

The data come from `/path/to/hpc_home/running/PxD_EPC/bench_routeA/{MgB2_dfpt,H3S_175GPa_dfpt}`. Both runs used PBE PAW, a 24³ electronic grid, 12³ coarse grid and the site's corrected QE 7.6 `qe_ph_fix/ph.x`. The direct q grids are 6 × 6 × 4 and 6³. Every complex Cartesian dynamical matrix in each star was separately mass weighted and diagonalized. The printed representative eigenvectors were checked against the eigen-equation, and every reconstructed frequency outside the Γ translations was compared to the printed star frequencies. The archives retain the latter frequencies to match the original direct sums. Inversion and q/−q reciprocity checks are recorded in the per-material JSON.

Only the separate `_reference.npz` files contain printed `ph.x` mode couplings from `elph_dir/elph.inp_lambda.N`. Use the full q mesh, equal weights, and sums over degenerate sets. Individual members of a degenerate multiplet have an arbitrary basis. At a QE Gaussian width of 0.020 Ry (standard deviation 0.192414 eV), μ* = 0.10 and both Allen–Dynes factors, the direct sums give the following values.

| Material | λ | ωlog (K) | Tc (K) |
|---|---:|---:|---:|
| MgB₂ | 0.647318 | 706.758 | 20.698 |
| H₃S | 6.278727 | 473.890 | 243.378 |

The H₃S folder label is historical. At the cubic lattice parameter *a* = 2.98 Å, the reference reports 204.656 GPa in QE and 201.230 GPa in the v2.1 VASP equilibrium run. The 6³ reference has a positive minimum of 18.922 meV after dropping translations. This soft mode contributes 2.3951 to λ across its 12-point star. The 24³ `matdyn.x` interpolation contains 19 imaginary modes at 19 of 413 irreducible points, down to −593.7015 cm⁻¹. The large direct sum is a mesh-specific comparison with a potentially unstable harmonic reference. It does not establish a converged transition temperature. No imaginary mode was converted to a positive frequency.

## Reproduction

Place `v22_ml_modes.py`, `v22_ml_modes.sh`, `v22_dfpt_modes.py` and `compare_realspace_phonons.py` under `scripts/` in a fresh directory at the same depth as `PxD_EPC/v22/phonons`. The shell launcher uses the existing project modules and cluster Python environment. Submit the two force jobs through a login shell. After both jobs finish, run the QE reader with Python, ASE, NumPy and SciPy in the output directory.

```bash
bash scripts/v22_ml_modes.sh --tag mgb2 --checkpoint-blocks
bash scripts/v22_ml_modes.sh --tag h3s --checkpoint-blocks --h3s-target-batch 144
python scripts/v22_dfpt_modes.py --qe ../../bench_routeA --out .
```

The local artifact tests reconstruct every ML dynamical matrix independently from the origin rows of the archived force constants. Run `python -m pytest tests/test_v22_phonons.py` from the repository root.
