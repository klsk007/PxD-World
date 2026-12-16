# PxD-World v2 on DFT-1616

Open [summary.json](summary.json) for verified means, win counts and SHA-256 digests. Lower errors are better. Each mean gives equal weight to each crystal. The training checkpoint contains the analytical basis tables, bridge and SCF state. It requires the separate, frozen OMat24 checkpoint for inference. No POTCAR contents are distributed.

| File | Contents |
| --- | --- |
| [metrics.json](metrics.json) | Training history, measured timing, best epoch, SCF residuals and independent-cell gradient checks |
| [probes_manifest.json](probes_manifest.json) | Ordered material IDs, density and PAW hashes, blind ID overlap checks and sampler replay |
| [bench500.json](bench500.json) | Full grids on both members of each of the 578 locked pairs, e.g. density error, redistribution and charge integrals |
| [pert100.json](pert100.json) | The 100 perturbed structures with the archived CSV comparison convention |
| [bands.json](bands.json) | VASP 6.3.2 band and gap errors on ten H-free crystals, matching inputs, grid hashes and EIGENVAL hashes |
| [bands_eigenvalues.npz](bands_eigenvalues.npz) | Per-material k points and raw eigenvalues in eV, indexed by material ID and model |
| [precision_check.json](precision_check.json) | Independent FP64 SCF checks at a tighter 1e-11 residual tolerance |
| [comparison.png](comparison.png) | Validation curve, density errors and per-crystal band errors |
| [logs](logs/) | Scheduler output and error streams |
| [PxD-World-v2-PAWBasis-DFT1616.pt](PxD-World-v2-PAWBasis-DFT1616.pt) | Best checkpoint by mean held-out uniform probe error |

## Training

The run used the same 1,544 bulk, 40 W and 32 low-dimensional caches in the same order as the DFT-1616 reference. Every training structure contributes held-out grid points. Validation measures interpolation in those same structures. The two blind suites use disjoint material IDs from training. Pert100 is a subset of the 578 pairs.

The sampler replays seed 42, a 2% validation fraction capped at 2,048 voxels per structure and 1,024 training probes per epoch split equally between uniform and importance draws. The target is the VASP valence density minus the cached superposition of atoms (SAD). Neighbor lookup uses the exact physical 4 Å sphere about the atom. The reference neural readout used a sphere about its nearest grid point. There are no paired distortion labels in this training cache, so the loss has no SADL term.

The frozen EquiformerV3 OMat24 features are the reference even and odd BF16 caches at depths 2, 4 and 7. The warm start loads only the v2.0.0 bridge from the upstream file. The projector pools natural-parity features into three shells through angular degree six. Its widths are calibrated by positive valence-density second moments from PBE POTCAR form factors. The radial functions are compact Gaussian solid harmonics. No neural density decoder or learned on-site augmentation participates in PxD-World predictions. The bridge retains its dual-parity architecture. The physical readout directly uses natural-parity channels only.

The batch contains eight independent cells, the same effective batch size as reference accumulation. Each has separate charge constraints, screening and reciprocal-space operators. The response uses the variational solver and its implicit Sternheimer derivative. The maximum iteration counts are 100 for SCF and 160 for PCG, with convergence required. The packed root solver uses FP64 and tightens its RMS tolerance by the square root of the smallest cell's share of the batch to keep every cell below 1e-7. The adjoint relative tolerance is 1e-7. Unbatched evaluation uses the standard FP32 model with a 1e-7 SCF RMS tolerance. The two-step Heun flow and trajectory regularization are retained. AdamW uses 1e-4 on the anchored base bridge and 3e-4 on flow and SCF, cosine decay, gradient clipping and zero weight decay. Density loss combines L1, 0.25 times RMSE and 0.1 times the uniform mean residual magnitude. The backbone energy and force weights stay frozen. Training supervises density only and does not establish total coupled energy or force accuracy.

## Evaluation conventions

Zero iterations skips the variational SCF update only. Both predictions keep the same two Heun steps. The native solve runs in FP32. If the FP32 root stalls, the evaluation helper replays the same trial, promotes the functional to FP64, restores the FP64 moment tables, and solves to the original tolerance. Such records retain the failed residual under `fp64_retry_after`. The independent precision check covers both grids of mp-1224584, every recorded retry and any solve requiring at least 80 iterations.

The converged and zero-iteration predictions use one checkpoint, one backbone pass and the identical trial state per geometry. Each mode uses the basis monopole and Cartesian dipole integrals. The evaluator checks the SCF moments against those integrals, reapplies the same neutral projection in FP64 to remove FP32 rounding and records the changes. The grid sum is independent of the analytical test. Fields in each record include

- `before_fp64_reprojection_abs_charge_e` and `analytic_abs_charge_e` for absolute analytical charge before and after FP64 reprojection
- `grid_raw_abs_charge_e` for the absolute periodic grid integral of the projected deformation density
- `grid_abs_charge_e` for its integral after removing only the grid mean
- `total_abs_nelect_error_e` for total charge error after adding the finite-precision SAD
- `raw_erho_pct` and `erho_pct` for full-grid density error before and after removing the grid mean

Bench500 uses 100 times the mean absolute error in Vρ divided by NELECT. Pert100 follows the CSV protocol with the rounded CHGCAR header volume and FP32 reference density. Bench500 compares density changes at fixed fractional coordinates across each pair. All units for integrated charges are electrons.

The VASP band reference is an ICHARG=11 calculation on the converged VASP SCF charge density. The error mask includes all states at or above the DFT SCF Fermi level minus 4 eV. Aligned MAE removes one mean signed shift for each crystal. Gaps use the band-path extrema at fixed occupation. The primary comparison uses identical VASP ICHARG=12 atomic PAW occupancies for every predicted grid, including new EdenGNN and Bridge runs. The `_archived` entries separately preserve the original learned-augmentation results.

## Reproduction

The remote experiment root is `/path/to/hpc_home/running/PxD_EPC/pxd_world_v2_dft1616`. Run the following commands from that directory under a login shell. Use a fresh experiment directory and update the absolute paths in the runner when starting a new training run. Wait for each stage to finish successfully before starting the dependent one.

```bash
jsub -q gpu -n 8 -gpgpu 1 bash scripts/run_pxd_world_v2_dft1616.sh prepare_world_v2_probes.py
jsub -q gpu -n 8 -gpgpu 1 bash scripts/run_pxd_world_v2_dft1616.sh prepare_world_v2_probes.py --verify-only
jsub < scripts/run_pxd_world_v2_dft1616.sh
bash scripts/submit_pxd_world_v2_eval.sh
jsub -q gpu -n 8 -gpgpu 1 bash scripts/run_pxd_world_v2_dft1616.sh check_world_v2_precision.py
bash scripts/world_v2_bands.sh baselines
bash scripts/world_v2_bands.sh world
"$HOME/running/eqv3_nep_v1/venv/bin/python" scripts/world_v2_bands.py summarize
```

Use `python scripts/verify_pxd_world_v2_dft1616.py` from the local repository root to check the downloads and rebuild the summary from per-crystal data. This verification uses no GPU or external files. Rebuild the figure with `python scripts/plot_pxd_world_v2_dft1616.py`. The inference entry point is `load_eval(checkpoint, device)` in `scripts/train_pxd_world_v2_dft1616.py` with the cluster environment activated.

### Run provenance

Training job 328220 ran on one L40. The earlier allocation 328215 was released during data preparation, before optimization. The exact training script is archived in `logs/training_source_328220.py`. The working script subsequently gained the inference-only precision retry. The density jobs were 328223–328226. Job 328237 resumed the unfinished part of 328223, using the same checkpoint. Jobs 328227–328236 produced the paired World bands. Baseline jobs were 328205–328214 with replica 328221 for mp-13067. The replica used identical input hashes and supplied the completed Bridge band calculation. The redundant original was stopped after verification. VASP and model logs are separate from the checkpoint. No scheduler walltime was specified.
