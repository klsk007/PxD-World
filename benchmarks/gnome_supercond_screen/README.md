# GNoME superconductivity screen at 0 GPa

**LiZrH6Ru** (0f97a7734c) leads at 20 mRy. The model gives λ = 1.1416, ωlog = 343.28 K and Allen–Dynes Tc = **31.70 K** for μ* = 0.10. Its 15 / 20 / 25 mRy predictions are 36.95 / 31.70 / 28.19 K. The highest minimum across the three widths is 28.19 K for LiZrH6Ru.

Of 8 metals, **2 exceed 10 K** and **1 exceed 30 K** at 20 mRy. The corresponding counts across **all three widths** are 2 and 0. These are finite-mesh predictions for OMat24 geometries. Experimental superconductivity, synthesizability and novelty remain unverified.

**New DFT budget** — 12 converged equilibrium QE calculations, one per shortlisted structure. This run used zero DFT calls for relaxation, force constants or fast scoring, zero displaced DFT probes, zero NSCF calculations, zero DFPT and zero Wannier90 runs. The starting catalog contains published DFT data.

![Funnel, fast score comparison, spectra and predicted Tc](gnome_screening_summary.png)

**Figure.** (a) Candidate counts after each selection, with bar lengths proportional to log₁₀(1 + count). Blue shows catalog cuts and green the final selection and calculations. (b) Optical score times both-spin DOS versus λ at 20 mRy. (c) Eliashberg spectra of the three highest Tc predictions at 20 mRy. Curves use 0.1 meV bins and Gaussian smoothing with 2 meV standard deviation for display only. (d) Bars and table show 20 mRy predictions, with whiskers spanning 15, 20 and 25 mRy. Green, orange and purple identify the first three materials in (b)–(d). Blue identifies the rest. Whiskers show numerical sensitivity.

## Dense-q results

Rows are sorted by 20 mRy Tc. Within each cell values follow **15 / 20 / 25 mRy**. All integrations use μ* = 0.10 and the Allen–Dynes shape and strong-coupling factors.

| Material | GNoME ID | λ | ωlog (K) | Tc (K) |
|---|---|---|---|---|
| LiZrH6Ru | 0f97a7734c | 1.2678 / 1.1416 / 1.0608 | 345.83 / 343.28 / 340.94 | **36.947 / 31.702 / 28.189** |
| NaZrH6Ru | 1681f14701 | 1.2518 / 1.1687 / 1.0916 | 263.17 / 263.99 / 264.28 | **27.628 / 25.203 / 22.822** |
| Sc2ReH6 | e7cf86c3f4 | 0.6611 / 0.6112 / 0.5733 | 237.78 / 239.78 / 241.42 | **7.441 / 6.000 / 4.943** |
| NbMoH4 | 2cfcca8bd6 | 0.5065 / 0.5472 / 0.5887 | 234.01 / 233.52 / 233.13 | **3.070 / 4.081 / 5.199** |
| LiNbH4 | d643242a4b | 0.6296 / 0.5086 / 0.4482 | 296.20 / 297.64 / 299.75 | **8.089 / 3.971 / 2.318** |
| NaTaH4 | fa1295d01a | 0.6631 / 0.5287 / 0.4518 | 226.86 / 226.65 / 230.81 | **7.150 / 3.498 / 1.852** |
| SrLi(H3Pt)2 | 20ec23fb02 | 0.3219 / 0.3580 / 0.3806 | 489.94 / 504.91 / 521.54 | **0.457 / 1.070 / 1.655** |
| LiCa(H3Pt)2 | f19c8bcd10 | 0.3379 / 0.3278 / 0.3269 | 590.54 / 601.41 / 615.89 | **0.817 / 0.653 / 0.653** |

### Sensitivity to low modes and q sampling

Each entry below uses 20 mRy. The three λ estimates restrict the same vertex and phonons to nested q grids. They share the same electronic mesh. The last columns show the fraction of λ from energies below 5 meV and the largest single q contribution divided by λ.

| Material | Min nontranslation (meV) | λ on 2³ / 3³ / 6³ | Below 5 meV | Largest q |
|---|---:|---|---:|---:|
| LiZrH6Ru | 4.435 | 1.136 / 1.135 / 1.142 | 0.61% | 0.64% |
| NaZrH6Ru | 4.412 | 1.142 / 1.165 / 1.169 | 1.02% | 0.63% |
| Sc2ReH6 | 3.500 | 0.607 / 0.587 / 0.611 | 1.86% | 0.81% |
| NbMoH4 | 5.206 | 0.543 / 0.593 / 0.547 | 0.00% | 0.93% |
| LiNbH4 | 4.111 | 0.293 / 1.422 / 0.509 | 0.09% | 1.70% |
| NaTaH4 | 2.766 | 0.420 / 1.720 / 0.529 | 0.54% | 1.97% |
| SrLi(H3Pt)2 | 3.234 | 0.339 / 0.549 / 0.358 | 0.56% | 0.99% |
| LiCa(H3Pt)2 | 3.005 | 0.251 / 0.449 / 0.328 | 0.57% | 0.80% |

The count of omitted nontranslational modes in the dense sums is 0. The last computed electronic band entered the five-width window for 0 materials. The largest absolute QE pressure on a metallic OMat24 geometry is 1.2241 GPa and the largest QE force is 0.03226 eV/Å. The target of zero pressure applies to the model relaxation. Residual DFT stresses and forces can change soft branches and rankings.

## Where the candidates came from

Google DeepMind expanded the [GNoME release](https://github.com/google-deepmind/materials_discovery) to include near-hull entries. Its [field definitions and version history](https://github.com/google-deepmind/materials_discovery/blob/main/DATASET.md) distinguish the reference-hull energy from the combined-hull distance.

| Cumulative selection | Count |
|---|---:|
| Official CSV rows | 554,054 |
| Decomposition Energy Per Atom ≤ 0.025 eV/atom | 553,887 |
| Only the requested element list | 72,993 |
| B + C + N + H fraction ≥ 0.45 | 3,905 |
| At most 10 sites | 305 |
| Space group number ≥ 75 | 182 |
| Cubic, tetragonal or hexagonal | 112 |
| All elements covered by verified UPFs | 112 |
| Distinct reduced formula and space-group number | 112 |
| Official CIF verified and submitted | 112 |
| Converged OMat24 cell and positions | 112 |
| Stable at eight commensurate q points | 98 |
| Stable also on 6³ and scored | 95 |
| Top-ranked equilibrium SCFs | 12 |
| Metallic on sampled mesh | 8 |
| Dense EPC | 8 |

The ≤25 meV cut retains 2 selected entries with a positive reference-hull energy. The largest selected combined-hull distance is 0.800 meV/atom. The element list is a chemical proxy for low magnetic risk. No spin-state search was performed. The prototype key uses the space group within each reduced formula. Catalog symmetry is an input criterion. Relaxation allowed symmetry lowering.

The [summary CSV](https://storage.googleapis.com/gdm_materials_discovery/gnome_data/stable_materials_summary.csv) and [CIF ZIP](https://storage.googleapis.com/gdm_materials_discovery/gnome_data/by_id.zip) are stored under `raw/`. Local Windows TLS validation failed, so the public downloads used a certificate override. Both byte counts and MD5 values matched a second HTTPS metadata check from the cluster with normal certificate verification. Extracted CIFs preserve original bytes. Site counts, composition and volume were checked against metadata. The cluster verified SHA-256 for all inputs. The 50 scalar-relativistic [PseudoDojo PBE NC standard files](https://github.com/PseudoDojo/ONCVPSP-PBE-SR/tree/823b18f7701b6303e0e69114eaa645173f706600) were staged in `pseudo/` after Git blob and UPF header checks.

## How the fast screen works

1. Frozen EquiformerV3 OMat24 forces and stresses drive unconstrained variable-cell BFGS at 0 GPa with a 0.008 eV/Å target. The largest final atomic force was 0.0078903 eV/Å. The largest absolute residual pressure was 0.1197 GPa.
2. Phonopy central differences of ±0.01 Å on 2×2×2 supercells used 2,528 force evaluations over the unique structures. Force drift removal, symmetrization and translation projection precede Wigner–Seitz Fourier interpolation. Only the three rigid Γ translations are excluded. A minimum below −0.5 meV rejects the candidate. The direct grid rejected 14 and interpolation rejected 3 more. The smallest retained frequency was 0.5954 meV.
3. The paired v2.2 checkpoint with zero trainable decoder parameters evaluates the model's electronic relaxation form at Γ. Each mass-weighted polarization gives a dimensionless ratio e†M⁻¹ᐟ²CᵀH⁻¹CM⁻¹ᐟ²e / ω² in consistent units. The fast raw score multiplies the arithmetic mean over positive optical modes by their geometric mean energy in meV. This Γ descriptor is a heuristic. It has no direct calibration to λ.
4. The prespecified composite multiplies the raw score by (0.2 eV / gap)² only for catalog gaps above 0.2 eV. Smaller and missing gaps retain weight one. The catalog had 25 missing gaps in the selected set. The score uses no new electronic calculation. The table preserves the raw score, gap weight and final score. All 12 shortlisted structures contain H, which limits extrapolation to other material classes.

## Single-SCF metallicity audit

Quantum ESPRESSO 7.6 used 96/384 Ry, Gaussian 20 mRy occupations, a 10⁻¹⁰ Ry electronic threshold and an unshifted full 6³ k mesh with symmetry reduction disabled. A pass requires zero sampled gap, a band straddling the QE Fermi level and positive DOS. Even fillings use the indirect gap between the last filled and first empty bands, clipped at zero. Odd electron counts imply partial filling under spin degeneracy. Positive sampled gaps reject materials regardless of DOS tails. DOS here is a finite-mesh estimate in **states/eV per simulated cell, both spins**, at the charge-neutral Gaussian chemical potential. Values below are rounded. Full floating-point results at all widths are in `summary.json`.

| Fast rank | Material | GNoME ID | Gap (eV) | N(EF), 20 mRy | QE P (GPa) | Decision |
|---:|---|---|---:|---:|---:|---|
| 1 | LuAgH6Ru | 347b334451 | 2.306532 | 2.57087472e-09 | 0.6446 | Gapped |
| 2 | LiNbH4 | d643242a4b | 0.000000 | 0.867821485 | -0.5628 | Metal |
| 3 | SrLi(H3Pt)2 | 20ec23fb02 | 0.000000 | 1.11590586 | 0.0557 | Metal |
| 4 | Li2HfH6 | b5dd48781d | 3.409543 | 3.21257762e-18 | 0.0510 | Gapped |
| 5 | LaAgH6Ru | d0eff11ca6 | 2.250137 | 6.31438429e-09 | -0.0265 | Gapped |
| 6 | NbMoH4 | 2cfcca8bd6 | 0.000000 | 1.71058981 | -1.2241 | Metal |
| 7 | Sc2ReH6 | e7cf86c3f4 | 0.000000 | 3.4953495 | -0.6761 | Metal |
| 8 | LiCa(H3Pt)2 | f19c8bcd10 | 0.000000 | 1.18268695 | 0.2859 | Metal |
| 9 | NaZrH6Ru | 1681f14701 | 0.000000 | 3.81043288 | 0.1805 | Metal |
| 10 | NaTaH4 | fa1295d01a | 0.000000 | 0.815298954 | 0.0133 | Metal |
| 11 | LiZrH6Ru | 0f97a7734c | 0.000000 | 3.43812634 | 0.2427 | Metal |
| 12 | Li2H4Pt | f9df17f948 | 2.115402 | 5.68949076e-08 | 0.0979 | Gapped |

## Cross-material comparison

Each smearing uses the corresponding both-spin N(EF) and one observation per evaluated metal. The primary predictor is the composite fast score × N(EF). The last two columns drop the frequency prefactor and use the optical mean ratio × N(EF).

| mRy | n | ρ with λ | ρ with Tc | Ratio ρ with λ | Ratio ρ with Tc |
|---:|---:|---:|---:|---:|---:|
| 15 | 8 | 0.45238 | 0.59524 | 0.26190 | 0.30952 |
| 20 | 8 | 0.76190 | 0.78571 | 0.54762 | 0.54762 |
| 25 | 8 | 0.69048 | 0.71429 | 0.54762 | 0.54762 |

At 20 mRy, leaving one material out gives ρ ranges of 0.643 to 0.857 for λ and 0.679 to 0.821 for Tc. With only 8 metals selected by fast rank, these are descriptive associations. There is no independent validation set. The product with DOS is a retrospective test because N(EF) first becomes available at the SCF stage.

## Zero-probe calculation and limitations

The saved equilibrium wavefunctions and density feed `src/pxd_epc/realspace_epc.py`. Only v2.2 is evaluated on ±0.01 Å atomic displacements of the 2³ response cell (390 model evaluations). The neutral deformation response is combined with the analytic NC atomic, ionic and core derivatives, the PBE potential response and the analytical two-sided Kleinman–Bylander projector derivatives. The PAW-trained bonding response is transferred approximately to the NC representation. Atom-centered Wigner–Seitz folding gives 216 q points matched to the 216 equilibrium k points. No new bands are generated. Each Gaussian width uses charge neutrality and per-spin DOS in the EPC normalization. Frequencies ≤0.1 meV and Γ translations are omitted from the sums.

The calculation assumes a nonmagnetic harmonic crystal, scalar relativity without explicit spin–orbit coupling and isotropic pairing. The 2³ response range, finite k and q grids, smearing, model force errors, heavy-element relativistic effects and hydrogen anharmonicity can all change Tc. A sampled zero gap cannot establish exact bulk metallicity. A finite mesh cannot exclude all instabilities. The nested-grid check does not establish k-point or supercell convergence. Further evidence would require independent structural, electronic and vibrational validation.

## Audit trail and timings

| Stage | Elapsed span (s) | Sum over retained materials (s) |
|---|---:|---:|
| Relaxation through fast score | 599.947 | 4400.145 |
| Equilibrium MPI runs | 192.698 | 440.130 |
| Dense EPC | 656.509 | 2778.867 |

The span from the first material start through the last numerical export was 1376.266 s. Stage spans use first start to last finish, excluding initial queueing and process startup. Individual timings, scheduler timestamps and transfer records are saved separately. Jobs used `jsub` without an added walltime. Two redundant workers stopped during startup before processing a structure. Five overlapping GPU evaluations were kept separate from canonical counts. Their stability decisions agreed and the maximum relative score difference was 0.0907%.

The offline checks rebuild IFC spectra, scores, band classifications, DOS, Gram projections and spectral moments. The maximum commensurate frequency discrepancy is 3.03e-12 meV, the maximum projected linear residual is 9.99e-12, the maximum folding error is 4.33e-13 eV/Å and the maximum vertex reciprocity error is 1.03e-13 Å⁻².

- [Summary](summary.json) and [stable ranking](candidates_ranked.csv) join on GNoME MaterialId. Blank QE or EPC fields mean unevaluated. [Top CIFs](top_cifs/) are relaxed OMat24 geometries for the eight metallic candidates.
- `gpu/<id>/` stores the relaxation log, geometry, IFCs, mode data and result. `qe/<id>/` stores SCF input, log, bands, XML and full local equilibrium save files. `qe_save.sha256` covers saved HDF5 files and UPFs. Large local caches are excluded from Git.
- `dense/<id>/spectra.json` holds frequencies, q points, λ per mode and q-weighted α²F stick areas in meV at every width. Summing twice each area divided by energy yields λ. The companion `cartesian.npz` allows reprojection. `result.json` includes timings, checksums and numerical diagnostics.
- The v2.2 checkpoint SHA-256 is `14ba582eaf353ecaf6d6fa83b95f42bbf0eb193d4502da21a8f2e552218e839b`. The frozen OMat24 backbone SHA-256 is `1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b`. Both were loaded read-only.

### Reproduce or verify

Run in this benchmark directory. With the repository's `src` and `scripts` on PYTHONPATH, run `python verify_gpu.py`, `python verify_qe.py`, then `python dense_epc.py --verify 0f97a7734c 1681f14701 e7cf86c3f4 2cfcca8bd6 d643242a4b fa1295d01a 20ec23fb02 f19c8bcd10`. Rebuild the deliverables with `python summarize.py`, `python plot.py` and `python report.py`. The run used the project environment on hpclogin and the sibling `../v22/epc` code. Remote run directory is `/public/home/xin.chen/running/PxD_EPC/gnome_supercond_screen/`.

For a fresh calculation in a separate run directory, `fetch_dojo.py` and `prepare.py` stage inputs. After checking both input hash lists, submit `bash submit_gpu.sh`. After all shards finish, `python3 rank.py` writes the ranking and prints the QE shortlist. Pass these IDs to `bash qe_run.sh submit` exactly once. After the SCF audits finish, `bash submit_dense.sh` submits the first eight metals in rank order. The supplied collection and archive scripts preserve this run's output layout. The summary also checks the specific archived balancing and transfer logs.

GNoME data © Google LLC, 2023, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original catalog and input CIFs are unchanged. Relaxed geometries and predictions are derived here. See [Merchant et al., Nature 624 (2023)](https://doi.org/10.1038/s41586-023-06735-9).
