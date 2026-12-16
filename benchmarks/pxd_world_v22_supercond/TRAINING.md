# Paired-response fine-tuning

The parent is `../pxd_world_v21_dft1616/PxD-World-v21-PAWBasis-DFT1616.pt`. Its frozen trial is the common control for v2.1 and v2.2. Only the variational SCF layer is optimized. The EqV3 backbone, bridge, flow, screening network, EPC energy head, POTCAR reference and analytical PAW decoder stay fixed. The QR-orthogonalized basis has eight shells and zero trainable decoder parameters. The force model is unchanged.

## Data and held-out sets

- Six periodic high-pressure reference cells come from `hydride_vasp_v1`. CaH₆ contributes 150, 185 and 215 GPa. LaH₁₀ contributes 165, 195 and 225 GPa. For each reference, modes 01 and 02 and charge rattles 01 and 02 form the training pairs. Modes 03 and charge rattles 03 give 12 validation pairs. The reference frames are shared between training and validation. These six materials/pressure combinations use their original POTCARs, including hard H.
- Ambient replay uses 512 single structures drawn without replacement from the original DFT-1616 training set with NumPy seed 2202. Each draws 512 uniform training voxels per epoch. Model selection uses a fixed 96-cell subset of the replay set and its original validation voxels. The replay split tests unseen voxels within training structures. It does not measure material transfer.
- The training script checks DFT-1616 IDs against the locked 578 and 100 IDs and excludes Mg–B and H–S binaries from replay. It reads only CaH₆ and LaH₁₀ CHGCARs from the hydride manifest. The 10-family ambient strain suite was excluded because those material IDs overlap the locked benchmark. No new DFT calculations are used for training.
- The canonical bench500 set has 578 materials with two frames each. The 100 perturbed structures in pert100 are a subset. Both use the unmodified v2.1 full-grid evaluator and its SCF retry protocol. These scores play no role in checkpoint selection.

## Objective and selection

At each step the two endpoints of one hydride pair use identical 1,024 uniformly sampled grid indices. The label is the VASP total density minus the PAW superposition of atomic densities, with the mesh mean removed. The loss compares the two **deformation** fields at their own atomic positions. Thus a known change in the superposition cancels analytically between the total-density prediction error and total-density label error. Both endpoints are evaluated at the current SCF weights with a separate neutrality constraint per cell.

Let `E_a` be the mean absolute error on eight replay structures and `E_h` that on the two hydride frames. Let `E_Δ` be the mean absolute difference of the two hydride density errors, and `u` the RMS minimum-image displacement per site in Å. All density errors are scaled by `100 × volume / N_e`. The training loss is

```
E_a + 0.06 E_h + 0.5 (0.05 Å / u) E_Δ + 0.01 L_SADL
```

PxD-SADL uses the converged polar channels, Cartesian dipoles and screened fields together with the frozen polar features. Its endpoints are the displacement and VASP force difference. The force difference is a detached target for the susceptibility regularizer. The frozen trial has zero auxiliary loss. The independent full-grid validation includes a numerical comparison of packed polar features with the per-cell Hartree calculation and measures the SCF gradient of the SADL penalty.

One L40 runs 32 epochs of 64 AdamW steps, starting at 0.00025 with cosine decay to 0.000001. The selected epoch minimizes the fixed sampled validation objective among epochs 1–32. Epoch 0 records the parent. The total of 93,278 optimizer parameters includes six unused legacy moment slots. The independent verifier checks that those tensors are identical to the parent. No SCF tolerances or iteration caps are relaxed.

## Reproduction

Use the retained v2.1 compute directory, including the original `probes.npz`, `probes_manifest.json`, source and frozen backbone dependencies. The launchers assume the same hpc-cluster directory layout. Use a fresh run directory for any rerun and adjust the two absolute launcher paths to that location. Upload `train_pxd_world_v22_paired.py`, `eval_pxd_world_v22_hydrides.py`, `run_pxd_world_v22_paired.sh` and `submit_pxd_world_v22_eval.sh`. In a login shell from that run directory, submit the following job.

```bash
mkdir -p logs
jsub -q gpu -n 8 -gpgpu 1 -R 'span[hosts=1]' -J pxd_v22_pair \
  -o "$PWD/logs/train.%J.out" -e "$PWD/logs/train.%J.err" \
  bash "$PWD/run_pxd_world_v22_paired.sh" train </dev/null
```

Once the checkpoint reload succeeds, run `bash submit_pxd_world_v22_eval.sh 5` in the login shell. Shard 0 also performs the separate hydride audit. Copy `training.json`, `PxD-World-v22-Paired-SADL.pt`, `density/bench500.json`, `density/pert100.json` and `hydride_validation.json` to the benchmark folder. Run `python scripts/verify_pxd_world_v22_paired.py` from the local repository root to independently verify file identities, model selection, frozen weights, SCF convergence and full-grid aggregates.

For concurrent evaluation, the launcher also accepts one host per shard after the shard count. Distinct available hosts reduce GPU memory contention. During this run, the scheduler placed all five shards on one GPU. Shard 1 (328526) encountered a CUDA out-of-memory exception. Job 328585 resumed the missing cases on a separate L40 using the same checkpoint and evaluator.
