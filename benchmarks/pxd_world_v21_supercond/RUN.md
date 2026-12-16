# Scheduler and reproducibility notes

The jobs ran under `/path/to/hpc_home/running/PxD_EPC/pxd_world_v21_supercond` on <HPC_HOST>. Use a separate working directory under the same parent for a repeat. The commands below assume the v2.1 training snapshot's `src/pxd_epc` and Python scripts, plus this repository's `realspace_*.py` modules and benchmark scripts. The VASP and OMat24 environments, licensed PAWs in `~/bin/potcar/PBE`, and the two sibling directories are site-specific. The checkpoint SHA-256 and the OMat24 digest are checked at load time. Upload text with LF newlines via `scp -O`. Run the submission lines through a login Bash shell via SSH stdin. Each block depends on successful completion of the preceding block. Use `jjobs -w` and the corresponding `logs/` files to verify completion.

The shell wrapper submits to `jsub -q gpu` with a single GPU and 16 CPU slots on one host. The phonon launcher uses eight slots. The 24³ inner products and CUDA parity check used eight slots. VASP 6.3.2 Intel uses 16 MPI ranks on the allocated compute host. Model inference and the PBE gradient run on CUDA. The direct integrations use CPU FFTs up to 16³ and CUDA FFTs at 24³. There are no added wall-clock limits.

## 1. Equilibrium, force constants and paired densities

```bash
submit() { bash scripts/supercond.sh submit "$@"; }
bash scripts/run_realspace_phonons.sh
for m in mgb2 h3s; do
    submit rho_$m supercond_density.py "$m"
    for b in scf atomic; do
        submit v_${m}_$b supercond_vasp.py "$m" "$b"
    done
done
```

## 2. Fixed charge and PAW probes

```bash
submit compare_phonons compare_realspace_phonons.py
submit density_audit check_realspace_density.py
for m in mgb2 h3s; do
    for b in converged frozen_trial; do
        submit v_${m}_$b supercond_vasp.py "$m" "$b"
        submit probe_${m}_$b supercond_probe.py "$m" "$b"
    done
    for n in 12 16 24; do
        submit k${n}_$m supercond_vasp.py "$m" converged eq --mesh "$n"
    done
done
```

The comparison script only reads completed Route A output. The force and density scripts use the physical structure, checkpoint and pseudopotential data independently. The combined phonon NPZ also includes reference arrays for plotting. Only OMat24 frequencies, modes, masses and q coordinates enter the electronic integration.

## 3. Optical controls and operator reconstruction

```bash
submit check_potential check_realspace_potential.py both --device cuda
submit fo_rho supercond_folded.py density
submit fo_scf supercond_folded.py vasp scf
submit projectors check_projectors.py
for m in mgb2 h3s; do
    for b in converged frozen_trial; do
        submit D_${m}_$b supercond_paw.py "$m" "$b"
    done
done
```

## 4. Matrix elements and spectra

```bash
submit fo_fixed supercond_folded.py vasp converged frozen_trial
submit controls supercond_controls.py
for m in mgb2 h3s; do
    for b in converged frozen_trial; do
        submit g_${m}_$b supercond_integrate.py "$m" "$b"
    done
    for n in 12 16 24; do
        submit g${n}_$m supercond_integrate.py "$m" converged converged_k$n
    done
done
```

## 5. Validation and export

```bash
submit fo_sum supercond_folded.py summary
submit gpu_check check_realspace_gpu.py
```

After the jobs complete, run

```bash
submit report supercond_report.py
```

The report independently checks the transition archives. Once it finishes, run

```bash
submit verify verify_supercond_epc.py results
submit plot plot_supercond_epc.py results
```

Transfer only the contents of `results/` to the benchmark directory. The local tests, README and these instructions supplement the cluster outputs. Raw supercell densities, potential derivatives, PAW strength matrices and VASP outputs stay under `{mgb2,h3s}/{density,operators,probes,scf,atomic,converged,frozen_trial,converged_k12,converged_k16,converged_k24}`. The finite-q H₃S control is under `h3s/folded`.

## Completed job IDs

| Stage | MgB₂ | H₃S |
|---|---|---|
| SCF and atomic | 328412, 328413 | 328414, 328415 |
| Density pairs | 328421 | 328422 |
| ICHARG 11, converged and trial | 328430, 328431 | 328432, 328433 |
| PAW probes, converged and trial | 328435, 328438 | 328436, 328439 |
| Operator recovery, converged and trial | 328442, 328443 | 328444, 328449 |
| 8³ integration, converged and trial | 328450, 328451 | 328452, 328453 |
| 12³, 16³, 24³ VASP | 328454, 328455, 328471 | 328456, 328457, 328472 |
| 12³, 16³, 24³ integration | 328473, 328474, 328479 | 328476, 328460, 328478 |

Shared jobs include 328424 for forces and curvature, 328437 for potential checks, 328446–328448 and 328458 for the folded H₃S control, 328470 for Γ checks, 328475 for CUDA parity, 328477 for charge diagnostics, 328480 for projector validation, and 328481–328483 for export, verification and plotting. Earlier attempts with an incorrect activation directory, insufficient GPU memory, rejected CHGCAR line widths or incomplete probe output were superseded. Results require successful completion markers and the VASP checks. No calculation was stopped to change a time limit.
