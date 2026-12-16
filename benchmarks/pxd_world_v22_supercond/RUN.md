# Reproducing the dense NC comparison

The experiment root is `/path/to/hpc_home/running/PxD_EPC/v22` on hpc-cluster. The raw files are large and the PAW data are licensed. They stay on the cluster. Use a fresh sibling directory for a new run. Copy text with LF line endings using `scp -O`, and send scheduler commands on stdin to `bash -l`. No wall time was added. The cutoffs, electronic convergence thresholds, iteration limits and displacement steps are in the inputs and scripts.

1. In `epc/`, stage `src/pxd_epc` and the Python scripts from this checkout, including the v2.1 model, evaluation code and `supercond.sh`. The production snapshot copied the v2.1 superconductor environment into the new directory first, then added the changed modules and new scripts. The separate v2.1 output directories are read-only inputs. The local project imports use `PYTHONPATH=src`, with the cluster-specific extra paths in `supercond.sh`.
2. Follow [QE preparation](qe/README.md) in `qe/`. Only the two equilibrium directories and the fixed-potential energy tables are prediction inputs. The four reference SCFs and their XML/density files are for independent audits.
3. Follow [phonon preparation](phonons/README.md) in `phonons/`. The spectrum calculation reads only `{mgb2,h3s}_{ml,dfpt}.npz` here. The separate printed QE couplings are used for comparisons.
4. Follow [paired training](TRAINING.md) in `train/`, including native reload and evaluation. The selection criterion is defined on validation data. Bench500, pert100 and the two superconducting materials play no role in checkpoint selection.
5. In `epc/`, run the following submissions. The v2.1 controls can run during training. The v2.2 jobs require the final checkpoint. Each run evaluates both the converged and zero-iteration model branches. The larger cells are a sensitivity test. The primary cells use 2³ repeats.

```bash
bash scripts/submit_v22_nc.sh v21
bash scripts/submit_v22_nc.sh v22
jjobs -w
```

For example, to repeat one stage on already generated densities, use `bash scripts/supercond.sh submit nc_mgb2 v22_nc_epc.py mgb2 v22 vertex dense`. The script also accepts `--larger`. Check job success and logs before continuing. The first v2.1 production runs were split into density, vertex and validation followed by dense integration. A preliminary fixed-Fermi 12³ integration and an attempt on a GPU with insufficient free memory were superseded. All archived tensor files use the charge-neutral two-mesh integrator.

6. Once the primary densities have been generated, run the separate post hoc optical audit under `qe/`. After dense integration finishes, pack only the numerical tensors and diagnostics in `epc/`. This packaging step uses the site Python.

```bash
cd ../qe
bash audit.sh submit check_response.py v21 v22
cd ../epc
~/running/eqv3_nep_v1/venv/bin/python scripts/v22_export.py v21 v21_large v22 v22_large
```

Download the four `*_bundle.tar.gz` files and unpack into this benchmark directory. Save `qe/response_v21_v22.json` under the same relative path. For each run, `controls/` records the checkpoint, supercell, response and charge diagnostics, wavefunction norm error, hashes and independent optical checks. The two main `*_dense_epc.json` files contain per-mode spectra, Gaussian widths and 12³ controls. The other cases can be reprojected from `*_cartesian.npz`.

## Numerical conventions

- The [UPF format](https://pseudopotentials.quantum-espresso.org/home/unified-pseudopotential-format) uses Ry and bohr. The NC reader treats PP_BETA as rβ and PP_RHOATOM as 4πr²ρ. The radial form factors use Simpson quadrature on the UPF index mesh and cubic interpolation at 0.005 bohr⁻¹ spacing. Both sides of every projector product carry their own Cartesian k+G, volume normalization and atomic phase. The NC displacement derivative is analytical, subject to the radial and plane-wave discretizations.
- For each signed 0.01 Å displacement the decoder produces the neutral deformation field alone. The pipeline differentiates this field, restores the analytic **NC** atomic density derivative, and includes the translated nonlinear core only in XC. The Poisson term uses the NC valence response. The derivative of the ionic Coulomb tail is analytic. The PBE directional difference uses 10⁻⁴ Å about the QE equilibrium density at the same charge cutoff. The uniform potential coefficient is removed. Transfer of a PAW-trained deformation field to an NC reference is approximate.
- For site a and primitive grid location r, each supercell block T uses the shortest Cartesian vector r+T+L−τₐ over superlattice translations L. Equal minima share weight. The phase is exp(−2πi q·(T+L)) in fractional lattice coordinates. The screened field is interpolated, while the nonlocal operator is evaluated directly for the actual pair of Bloch states. The eight original commensurate folds are checked on the primary cell. The 3³ H₃S control uses interpolation even for the half-grid folded optical test.
- Wavefunctions are taken from the full unshifted 12³ equilibrium calculation. The 24³ eigenvalues are from rediagonalizing its fixed Hamiltonian. At each width, Gaussian charge neutrality determines the Fermi level on each electronic grid. The code follows the [QE electron–phonon sum](https://github.com/QEF/q-e/blob/develop/PHonon/PH/elphon.f90) and [periodic trilinear interpolation](https://github.com/QEF/q-e/blob/develop/PHonon/PH/clinear.f90) of the Cartesian outer products. Applying the transpose to the fine-grid double-delta weights gives exactly the same sum. The Fermi window is five Gaussian widths and includes all adjacent coarse corners. Transition weights below 10⁻¹⁴ eV⁻² across every width and grid are omitted.
- Each archive stores the complex Cartesian tensor averaged over k after weighting by both Gaussian deltas. Axis order is density branch, electronic grid/width, q, Cartesian bra index, Cartesian ket index. The first axis is SCF then frozen trial. Widths 5, 10, 15, 20 and 25 mRy on 24³ are followed by the same five widths on 12³. Per-spin DOS is in states per eV. The verification script checks q reversal, positivity, and an independent SI projection of every 20 mRy mode. It also recomputes both spectra and the blind metrics.
- All q weights are uniform. The three acoustic translations at Γ are excluded by rank. Other modes require positive energies above 0.1 meV. No additional modes are excluded on either production mesh. Allen–Dynes temperatures include f₁ and f₂ with μ* = 0.10. The reported log average is in kelvin.

## Local verification

From the repository root in PowerShell with the project, dev dependencies and Matplotlib available, run

```powershell
$env:PYTHONPATH = "src"
python scripts/verify_v22_supercond.py
python scripts/plot_v22_supercond.py
python -m pytest -q --disable-warnings
```

The verification script uses the v2.1 checkpoint and benchmark JSONs as read-only references. It verifies the current checkpoint hash and unchanged frozen modules before computing the summary. The plotting code reads the two dense JSONs, the verified summary and the two independent reference arrays. No spectral smoothing, fit, frequency rescaling or vertical offset is applied.

## Job ledger

The site paths for all IDs are under the `v22` run root unless noted. The reference PAW data are under the pre-existing `bench_routeA` directory.

| Stage | MgB₂ | H₃S |
|---|---:|---:|
| NC equilibrium | 328489 | 328490 |
| Independent ± optical validation | 328491, 328492 | 328493, 328494 |
| ML force constants | 328487 | 328503 |
| 24³ bands, independent initialization | 328512 | 328513 |
| 24³ bands, equilibrium initialization | 328516 | 328517 |
| v2.1 control density and NC optical | 328501 | 328502 |
| v2.1 control dense integration | 328520 | 328519 |
| v2.1 larger cell | 328522 | 328523 |
| v2.2 primary | 328531 | 328530 |
| v2.2 larger cell | 328533 | 328532 |

Single-L40 training job 328495 produced the final checkpoint. Jobs 328525–328529 evaluated the blind suites. The scheduler placed all five shards on one GPU. Shard 1 (328526) exhausted shared memory and resumed as 328585 on node23 with 40,000 MB requested. The same evaluator skips completed cases after checking their identities. Independent post hoc optical response job 328534 used the QE validation densities after both models had produced their deformation fields. MgB₂ force constants from 328487 were retained when the subsequent H₃S part needed a smaller memory footprint. See [phonon provenance](phonons/README.md) for the independent force checks. The previous output of 328506 and failed allocation in 328518 are excluded from the reported dense integrations.
