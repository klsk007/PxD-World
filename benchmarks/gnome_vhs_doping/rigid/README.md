# Frozen-band sweep

The original parent `cartesian.npz` files contain complex Cartesian Gram matrices integrated over electronic states at three *neutral* Gaussian chemical potentials. The two electronic state labels have already been summed out. Shifting the Fermi level requires changing both factors in that sum. Each parent job therefore regenerated the complex vertices once from the existing full-mesh equilibrium QE wavefunctions and frozen v2.2 model, with the original structure, phonons, operator, nonlocal correction and checkpoint. No new DFT was used.

For each smearing σ, solve

\[
  N_0+x=\frac{1}{N_k}\sum_{kn}\mathrm{erfc}[(\epsilon_{kn}-\mu)/\sigma].
\]

This counts both spins. The corresponding single-spin delta is \(D_{kn}=\exp[-((\epsilon_{kn}-\mu)/\sigma)^2]/(\sqrt{\pi}\sigma)\). The reported total DOS is \(2\sum D_{kn}/N_k\) per parent formula unit. The EPC denominator uses the single-spin DOS. The shifts use the neutral chemical potential at the same σ. The target array also records the charge at the fixed QE reference plus 0.48 eV. All bands enter the charge and DOS. For the vertices, the state window spans five Gaussian widths beyond the union of chemical potentials across all fillings and widths. All state pairs inside that window enter. The regenerated neutral Grams and observables are compared with the original screen in each result's validation fields.

## Files per parent

* `result.json` holds the 33 sampled rows, best grid points, refined maxima, stationary points, boundaries, charge diagnostics, timings and hashes. `curves.json` evaluates the same kernels every 0.01 e/f.u. for plotting.
* `grams.npz` holds complex Gram matrices indexed by filling, width, q, and two Cartesian coordinates. `spectra.npz` contains corresponding α²F stick weights in meV, including the q weight, indexed by filling, width, q and mode. The Gaussian smearing belongs to the electronic deltas.
* `moments.npz` contains the three real pair kernels for λ, λ ln ωlog and λ ω₂² with ω in meV. A row/column indexes the flattened electronic states selected by `use`. For any in-range chemical potential, contract each kernel with \(D\) on both sides and divide by the single-spin DOS. Each electronic pair determines a unique q on these full matched meshes. The kernels include this q's phonon projection and k and q weights. The model potential, phonons and eigenvalues remain fixed throughout.
* `gamma.npz` is the raw complex q = 0 vertex sample with zero-based electronic labels. `parent_cartesian.npz` is a checksum-verified original reference. The full set of raw unweighted vertices is mirrored under `rigid/<id>/vertices/` and the potential is in `raw_cache/rigid/<id>/`. The remote copies remain at `/public/home/xin.chen/running/PxD_EPC/gnome_vhs_doping/rigid/<id>/` on hpclogin. The field `vertex_hashes_sha256` hashes the concatenated binary SHA-256 digests of `vertices/000.npz` through `vertices/215.npz` in order.

## Verification

From the benchmark directory, run the following offline with NumPy, SciPy, ASE, PyTorch and the repository dependencies installed.

```sh
python -B rigid_charge.py
python -B rigid_analyze.py 0f97a7734c 1681f14701
python -B rigid_verify.py
```

The first script checks the individual band archives and integrates the originally plotted total DOS as an independent diagnostic. The second checks all 66 mode projections and the separate pair kernels. Continuous extrema are found by bracketing changes of sign of the analytic temperature derivative on 256 chemical-potential intervals and refining each crossing, with both boundaries also tested. The third script verifies SHA-256 inputs, reconstructs Γ Grams directly, reintegrates α²F and independently checks the optimum by bounded scalar maximization on every adjacent pair of sampled chemical potentials. Numerical extrema apply within this window and discretization. They do not establish an optimum for chemical substitutions.

The cluster drivers are `bash gpu.sh submit vhLi rigid.py 0f97a7734c` and `bash gpu.sh submit vhNa rigid.py 1681f14701` in the remote benchmark directory, under a login shell. The frozen parent screen and its QE saves are required. Use fresh output directories when reproducing the jobs. After completion, `bash rigid_collect.sh` packages the compact archive.
