# Ambient-pressure audit of cubic AZrH₆Ru

Complete  ·  2026-12-17 18:05 UTC  ·  [Data](summary.json)  ·  [Files](SHA256SUMS)

**LiZrH6Ru · Caveat.** Lowest non-translational energies are 2.5598 meV on 12³ and 0.2383 meV on the FCC path. At 20 mRy, QE gives 30.69 K and PxD gives 31.70 K. QE at 15 / 20 / 25 mRy gives 34.79 / 30.69 / 27.08 K. At 12³ and 20 mRy the FM seed ends at |M| = 0.0000256 μB. At 32³ and 5 mRy the net moment is 0.2197 μB and the FM solution lies 0.0831 meV/f.u. below the zero-seed spin solution.

**NaZrH6Ru · Caveat.** Lowest non-translational energies are 3.1585 meV on 12³ and 0.3076 meV on the FCC path. At 20 mRy, QE gives 27.44 K and PxD gives 25.20 K. QE at 15 / 20 / 25 mRy gives 31.01 / 27.44 / 24.16 K. At 12³ and 20 mRy the FM seed ends at |M| = 0.0000309 μB. At 32³ and 5 mRy the net moment is 0.5406 μB and the FM solution lies 4.2906 meV/f.u. below the zero-seed spin solution.

**MgZrH6Ru · Fail.** Lowest non-translational energies are -16.0044 meV on 12³ and -16.0044 meV on the FCC path. An imaginary optical mode invalidates a harmonic superconducting temperature for this cubic structure. At 12³ and 20 mRy the FM seed ends at |M| = 0.0025582 μB. At 32³ and 5 mRy the net moment is 0.5566 μB and the FM solution lies 1.6735 meV/f.u. below the zero-seed spin solution.

![DFPT, spectral and spin audit](dfpt_validation_summary.png)

## Geometry and spin at 0 GPa

Pairs give OMat24 / PBE. The conventional lattice parameter is (4V)⅓. Ru–H is the mean of six minimum-image distances. Pressure and largest atomic force norm come from the final variable-cell SCF in the QE XML.

| Cell | a (Å) | Ru–H (Å) | ΔV (%) | P (kbar) | Fmax (Ry/bohr) | Group |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LiZrH6Ru | 6.58388 / 6.59385 | 1.72056 / 1.71902 | 0.4550 | -0.14737 | 0.00001341 | F-43m (216) |
| NaZrH6Ru | 6.77128 / 6.77671 | 1.72228 / 1.72254 | 0.2405 | -0.09817 | 0.00003612 | F-43m (216) |
| MgZrH6Ru | 6.69826 / 6.69981 | 1.73974 / 1.74386 | 0.0696 | -0.02937 | 0.00001244 | F-43m (216) |

All CIFs resolve to #216 at 0.002 Å. Li and Mg retain a small shear in the source. The production runs restore the Td site orbit and FCC metric at fixed initial volume, then relax all cell and ionic degrees of freedom with QE symmetry. Independent nosym runs start at the literal CIFs. The following differences subtract the cubic result from the unprojected run. Agreement tests sensitivity to the initial shear. A stationary structure can still be a saddle.

| Cell | Initial internal shift, max (Å) | Free run, 0.002 Å | Δa (Å) | ΔRu–H (Å) | ΔE (meV) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LiZrH6Ru | 0.0009771 | F-43m (216) | 0.00003375 | 0.00000731 | -0.000056 |
| NaZrH6Ru | 0.0000030 | F-43m (216) | -0.00000002 | -0.00000007 | -0.000003 |
| MgZrH6Ru | 0.0001246 | F-43m (216) | -0.00000276 | -0.00000144 | -0.001328 |

The first energy column compares smeared total energies with identical k points and width. The last compares two nspin = 2 runs, one with a 0.15 seed on Zr and Ru and one with zero seed. This separates the small energy offset between spin implementations from the magnetic energy gain. Each primitive cell has one formula unit.

| Cell | k | SCF mRy | M (μB) | Mabs (μB) | FM − NM (meV) | FM − zero seed (meV) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LiZrH6Ru | 12³ | 15 | -0.0000156 | 0.0000175 | 0.0480292 | — |
| LiZrH6Ru | 12³ | 20 | -0.0000230 | 0.0000256 | 0.0480351 | 0.0000011 |
| LiZrH6Ru | 12³ | 25 | -0.0000052 | 0.0000081 | 0.0480457 | — |
| LiZrH6Ru | 16³ | 5 | 0.1936979 | 0.2060213 | 0.0086577 | — |
| LiZrH6Ru | 16³ | 10 | 0.0000588 | 0.0000641 | 0.0480228 | — |
| LiZrH6Ru | 16³ | 15 | -0.0000159 | 0.0000177 | 0.0480281 | 0.0000002 |
| LiZrH6Ru | 16³ | 20 | -0.0000264 | 0.0000294 | 0.0480368 | — |
| LiZrH6Ru | 24³ | 5 | 0.2174847 | 0.2314244 | -0.0347558 | — |
| LiZrH6Ru | 24³ | 10 | 0.0000131 | 0.0000145 | 0.0480223 | — |
| LiZrH6Ru | 24³ | 15 | -0.0000146 | 0.0000163 | 0.0480281 | -0.0000009 |
| LiZrH6Ru | 24³ | 20 | -0.0000248 | 0.0000276 | 0.0480359 | — |
| LiZrH6Ru | 32³ | 5 | 0.2197272 | 0.2337966 | -0.0350493 | -0.0830673 |
| NaZrH6Ru | 12³ | 15 | 0.3560808 | 0.3868476 | -0.7077229 | — |
| NaZrH6Ru | 12³ | 20 | -0.0000284 | 0.0000309 | 0.0583465 | 0.0000015 |
| NaZrH6Ru | 12³ | 25 | -0.0000425 | 0.0000472 | 0.0583546 | — |
| NaZrH6Ru | 16³ | 5 | 0.5379451 | 0.5785685 | -4.3298982 | — |
| NaZrH6Ru | 16³ | 10 | 0.4696168 | 0.5081081 | -2.5010563 | — |
| NaZrH6Ru | 16³ | 15 | 0.3557293 | 0.3864630 | -0.7026325 | -0.7609701 |
| NaZrH6Ru | 16³ | 20 | 0.0003146 | 0.0003424 | 0.0583462 | — |
| NaZrH6Ru | 24³ | 5 | 0.5403352 | 0.5805566 | -4.2352352 | — |
| NaZrH6Ru | 24³ | 10 | 0.4696580 | 0.5081262 | -2.4943251 | — |
| NaZrH6Ru | 24³ | 15 | 0.3557551 | 0.3864895 | -0.7028086 | -0.7611470 |
| NaZrH6Ru | 24³ | 20 | 0.0001252 | 0.0001365 | 0.0583462 | — |
| NaZrH6Ru | 32³ | 5 | 0.5406309 | 0.5808522 | -4.2323193 | -4.2906451 |
| MgZrH6Ru | 12³ | 15 | 0.3512379 | 0.3680492 | -0.1765495 | — |
| MgZrH6Ru | 12³ | 20 | 0.0024585 | 0.0025582 | 0.0574378 | 0.0000050 |
| MgZrH6Ru | 12³ | 25 | 0.0001126 | 0.0001177 | 0.0574415 | — |
| MgZrH6Ru | 16³ | 5 | 0.5258892 | 0.5610539 | -1.3604141 | — |
| MgZrH6Ru | 16³ | 10 | 0.4815458 | 0.5094167 | -0.7875165 | — |
| MgZrH6Ru | 16³ | 15 | 0.3567285 | 0.3737338 | -0.1915464 | -0.2489718 |
| MgZrH6Ru | 16³ | 20 | 0.0027158 | 0.0028258 | 0.0574378 | — |
| MgZrH6Ru | 24³ | 5 | 0.5591400 | 0.5955692 | -1.6486901 | — |
| MgZrH6Ru | 24³ | 10 | 0.4834283 | 0.5113782 | -0.8079703 | — |
| MgZrH6Ru | 24³ | 15 | 0.3565839 | 0.3735846 | -0.1913476 | -0.2487736 |
| MgZrH6Ru | 24³ | 20 | 0.0012958 | 0.0013491 | 0.0574344 | — |
| MgZrH6Ru | 32³ | 5 | 0.5566235 | 0.5928711 | -1.6160726 | -1.6734934 |

At 5 mRy Li is marginal. Its FM − NM energy changes sign between 16³ and 24³ and reaches only −0.0350 meV on 32³. The 24³ and 32³ moments agree within 0.003 μB. This very small energy scale precludes a definitive magnetic ground-state claim.

Na and Mg show lower-energy FM solutions at 15 mRy. At 16³ the reported site moments on Zr / Ru are 0.1652 / 0.0136 μB for Na and 0.1537 / 0.0089 μB for Mg. These projections do not include all interstitial spin. The solutions indicate an itinerant magnetic tendency. A Stoner parameter and the zero-smearing ground state have not been established. The 20 mRy nonmagnetic phonons and the linewidth broadening ladder do not sample this change of electronic state. A collinear FM seed cannot exclude antiferromagnetism, noncollinearity or another ordering vector.

![Spin and frozen-mode cross-checks](magnetism_and_soft_mode.png)

## Harmonic stability


| Cell | OMat 12³ meV | QE 12³ meV | QE path meV | Γ optical min cm⁻¹ | 12³ negative modes | Path negative modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LiZrH6Ru | 2.00648 | 2.55981 | 0.23835 | 159.98671 | 0 | 0 |
| NaZrH6Ru | 2.15225 | 3.15851 | 0.30764 | 115.89661 | 0 | 0 |
| MgZrH6Ru | 1.46752 | -16.00435 | -16.00435 | -129.08377 | 225 | 182 |

Negative frequencies denote imaginary modes. Translation exclusion uses mass-weighted eigenvector overlap at Γ, including the case where optical modes sort below translations. Raw ph.x frequencies, crystal-ASR interpolation, all soft q coordinates and species weights are in summary.json. The 12³ mesh samples the Brillouin zone and does not bound unsampled points.

LiZrH6Ru direct minimum is 59.49335 cm⁻¹ at (0.00000, 0.00000, 0.25000), branch 1, H mass weight 2.67%.

LiZrH6Ru grid minimum is 20.64624 cm⁻¹ at (0.00000, 0.08333, 0.08333), branch 1, H mass weight 2.85%.

LiZrH6Ru path minimum is 1.92241 cm⁻¹ at (0.00551, 0.00551, 0.01103), branch 1, H mass weight 2.95%.

NaZrH6Ru direct minimum is 63.21222 cm⁻¹ at (0.00000, 0.25000, 0.25000), branch 1, H mass weight 1.54%.

NaZrH6Ru grid minimum is 25.47509 cm⁻¹ at (0.00000, 0.08333, 0.08333), branch 1, H mass weight 2.55%.

NaZrH6Ru path minimum is 2.48125 cm⁻¹ at (0.00551, 0.00551, 0.01103), branch 1, H mass weight 2.73%.

MgZrH6Ru direct minimum is -129.08377 cm⁻¹ at (0.00000, 0.00000, 0.00000), branch 1, H mass weight 100.00%.

MgZrH6Ru grid minimum is -129.08379 cm⁻¹ at (0.00000, 0.00000, 0.00000), branch 1, H mass weight 100.00%.

MgZrH6Ru path minimum is -129.08379 cm⁻¹ at (0.00000, 0.00000, 0.00000), branch 1, H mass weight 100.00%.

### Hydrogen instability in MgZrH₆Ru

The raw Γ triplet T₁ at 129.083767i cm⁻¹ is entirely hydrogen motion. The translations are modes 4–6. The soft subspace contains a nearly rigid rotation of the RuH₆ octahedron with a small alternating axial component. The OMat24 Γ triplet with matching polarization is positive at 30.18–30.30 meV. This is a sign error in the harmonic curvature at Γ, where the OMat24 supercell samples the mode directly.

Of 1,728 interpolated q points, 189 have negative modes. H carries at least half the mass weight in 81 of 225 negative modes. The other 144 have stronger metal participation. Only Γ has a negative eigenvalue among the eight directly sampled q points. The extent of the interpolated soft region needs a finer direct mesh. [Every negative mode](imaginary_modes.csv) is listed by reciprocal coordinates, signed energy and eigenvector weights.

Independent 12³ k-point DFPT gives -127.603191 cm⁻¹ at Γ, with H mass weight 100.00%.

Independent 16³ k-point DFPT gives -127.595874 cm⁻¹ at Γ, with H mass weight 100.00%.

The squared overlap of the OMat24 and QE soft-mode subspaces averages 98.194%. For the same distortion, the archived OMat24 Hessian gives +0.977569 eV/Å². The DFT energy and force differences below test the curvature directly at both the relaxed and projected starting structures.

| Geometry | k | Max H shift (Å) | Mean ΔE (meV) | E curvature (eV/Å²) | Force curvature (eV/Å²) | From forces (cm⁻¹) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DFT | 8 | 0.02 | -0.058634 | -0.293171 | -0.287523 | -139.254 |
| DFT | 8 | 0.04 | -0.220998 | -0.276247 | -0.253696 | -130.806 |
| DFT | 12 | 0.02 | -0.057520 | -0.287601 | -0.282002 | -137.910 |
| DFT | 12 | 0.04 | -0.216655 | -0.270819 | -0.248458 | -129.448 |
| OMat24_projected | 12 | 0.02 | -0.072124 | -0.360621 | -0.354962 | -154.725 |

At 8³, extrapolating the two curvatures to zero amplitude gives -141.961 cm⁻¹ from energies and -141.958 cm⁻¹ from forces.

At 12³, extrapolating the two curvatures to zero amplitude gives -140.620 cm⁻¹ from energies and -140.618 cm⁻¹ from forces.

Starting 0.04 Å along this mode and relaxing without imposed symmetry gives I-4 (82) at 0.002 Å tolerance, 1.38784 meV/f.u. below cubic, P = -0.0035 kbar and Fmax = 0.0000278 Ry/bohr. Its own phonons and superconductivity are untested.

[DFT-relaxed CIFs](dft_cifs/) include the [distorted Mg cell](dft_cifs/MgZrH6Ru_I-4.cif). Each file lists all nine sites explicitly.

The 8³ frozen energy curvature differs from direct DFPT by about 10% in frequency magnitude. The near-identical 12³ and 16³ direct results rule out a sign reversal from k sampling at the target smearing. The residual magnitude discrepancy remains unresolved. The electronic and vibrational checks use the same static PBE approximation.


## Quantitative EPC comparison

Entries give PxD / QE and signed 100 × (PxD / QE − 1) in percent. N(EF) is for both spins in states/eV per formula unit. Frequencies are in kelvin. Dashes indicate missing or undefined quantities. For unstable cells, λ and frequencies are diagnostics over the positive spectrum only. No physical Tc or relative Tc error is defined.

| Cell | mRy | N(EF) | λ | ωlog | ω₂ (rms) | Tc (K) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LiZrH6Ru | 15 | 3.776 / 3.749 (+0.7%) | 1.2678 / 1.1928 (+6.3%) | 345.83 / 353.77 (-2.2%) | 753.36 / 738.43 (+2.0%) | 36.95 / 34.79 (+6.2%) |
| LiZrH6Ru | 20 | 3.438 / 3.506 (-1.9%) | 1.1416 / 1.0959 (+4.2%) | 343.28 / 353.05 (-2.8%) | 753.63 / 739.91 (+1.9%) | 31.70 / 30.69 (+3.3%) |
| LiZrH6Ru | 25 | 3.232 / 3.301 (-2.1%) | 1.0608 / 1.0132 (+4.7%) | 340.94 / 352.37 (-3.2%) | 753.29 / 740.63 (+1.7%) | 28.19 / 27.08 (+4.1%) |
| NaZrH6Ru | 15 | 4.010 / 4.171 (-3.9%) | 1.2518 / 1.2775 (-2.0%) | 263.17 / 287.34 (-8.4%) | 628.11 / 627.79 (+0.1%) | 27.63 / 31.01 (-10.9%) |
| NaZrH6Ru | 20 | 3.810 / 3.915 (-2.7%) | 1.1687 / 1.1652 (+0.3%) | 263.99 / 288.49 (-8.5%) | 631.80 / 629.08 (+0.4%) | 25.20 / 27.44 (-8.2%) |
| NaZrH6Ru | 25 | 3.617 / 3.673 (-1.5%) | 1.0916 / 1.0674 (+2.3%) | 264.28 / 289.42 (-8.7%) | 633.05 / 630.18 (+0.5%) | 22.82 / 24.16 (-5.5%) |
| MgZrH6Ru | 15 | 3.949 / 4.100 (-3.7%) | 2.1941 / 6.8394 (-67.9%) | 243.58 / 70.59 (+245.1%) | 577.41 / 311.55 (+85.3%) | 47.98 / — |
| MgZrH6Ru | 20 | 4.107 / 4.191 (-2.0%) | 2.2649 / 6.9503 (-67.4%) | 241.31 / 69.19 (+248.8%) | 575.01 / 314.13 (+83.0%) | 49.04 / — |
| MgZrH6Ru | 25 | 4.182 / 4.210 (-0.7%) | 2.2936 / 6.8806 (-66.7%) | 238.80 / 68.49 (+248.7%) | 575.10 / 317.51 (+81.1%) | 49.13 / — |

The 20 mRy Tc errors are +3.29% for Li and −8.16% for Na. For Li, higher predicted λ compensates for a lower ωlog. For Na, the predicted λ is within 0.3% of QE, while extra coupling below 30 meV reduces ωlog by about 8.5%. Thus agreement in integrated coupling can hide a shift in spectral weight.

Mg has no physical cubic harmonic λ, ωlog or Tc. Even with the imaginary modes discarded, modes below 5 meV contribute 3.183 to the formal λ at 20 mRy. This sensitivity to nearly zero frequencies makes the truncated moments unsuitable for ranking. The code records any formal Tc from that truncation only in explicitly marked diagnostic fields.


| 20 mRy λ / Tc (K) | Direct stars 4³ | Interpolated 12³ | Tetrahedron 12³ |
| --- | ---: | ---: | ---: |
| LiZrH6Ru | 1.0900 / 30.9169 | 1.0959 / 30.6915 | 1.0947 / 30.7074 |
| NaZrH6Ru | 1.1673 / 27.5649 | 1.1652 / 27.4422 | 1.1643 / 27.4395 |
| MgZrH6Ru | 5.7367 / — | 6.9503 / — | 7.6796 / — |


| Cell | mRy | N(EF) | λ | ωlog | ω₂ | Tc | Direct λ 4³ | Negative λ sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LiZrH6Ru | 5 | 4.1192 | 1.36524 | 348.26 | 735.48 | 40.93 | 1.3504 | -0.0000 |
| LiZrH6Ru | 10 | 4.0207 | 1.29853 | 353.84 | 736.52 | 39.02 | 1.2898 | 0.0000 |
| LiZrH6Ru | 15 | 3.7493 | 1.19278 | 353.77 | 738.43 | 34.79 | 1.1858 | 0.0000 |
| LiZrH6Ru | 20 | 3.5057 | 1.09594 | 353.05 | 739.91 | 30.69 | 1.0900 | 0.0000 |
| LiZrH6Ru | 25 | 3.3011 | 1.01325 | 352.37 | 740.63 | 27.08 | 1.0079 | 0.0000 |
| LiZrH6Ru | 30 | 3.1179 | 0.94115 | 351.91 | 740.73 | 23.85 | 0.9364 | 0.0000 |
| LiZrH6Ru | 35 | 2.9450 | 0.87682 | 351.75 | 740.50 | 20.93 | 0.8724 | 0.0000 |
| LiZrH6Ru | 40 | 2.7799 | 0.81898 | 351.92 | 740.19 | 18.28 | 0.8150 | 0.0000 |
| LiZrH6Ru | 45 | 2.6233 | 0.76704 | 352.38 | 739.95 | 15.90 | 0.7632 | 0.0000 |
| LiZrH6Ru | 50 | 2.4767 | 0.72052 | 353.09 | 739.86 | 13.77 | 0.7168 | 0.0000 |
| NaZrH6Ru | 5 | 4.5486 | 1.45981 | 280.67 | 629.19 | 35.79 | 1.4591 | 0.0000 |
| NaZrH6Ru | 10 | 4.4263 | 1.39469 | 285.61 | 627.18 | 34.47 | 1.3967 | 0.0000 |
| NaZrH6Ru | 15 | 4.1715 | 1.27748 | 287.34 | 627.79 | 31.01 | 1.2801 | 0.0000 |
| NaZrH6Ru | 20 | 3.9150 | 1.16523 | 288.49 | 629.08 | 27.44 | 1.1673 | 0.0000 |
| NaZrH6Ru | 25 | 3.6735 | 1.06740 | 289.42 | 630.18 | 24.16 | 1.0692 | 0.0000 |
| NaZrH6Ru | 30 | 3.4410 | 0.98158 | 290.31 | 630.91 | 21.16 | 0.9829 | 0.0000 |
| NaZrH6Ru | 35 | 3.2174 | 0.90587 | 291.27 | 631.41 | 18.42 | 0.9071 | 0.0000 |
| NaZrH6Ru | 40 | 3.0066 | 0.83926 | 292.32 | 631.84 | 15.96 | 0.8401 | 0.0000 |
| NaZrH6Ru | 45 | 2.8118 | 0.78089 | 293.46 | 632.30 | 13.77 | 0.7816 | 0.0000 |
| NaZrH6Ru | 50 | 2.6343 | 0.72983 | 294.67 | 632.83 | 11.85 | 0.7305 | 0.0000 |
| MgZrH6Ru | 5 | 4.1995 | 7.35796 | 70.04 | 310.23 | — | 5.8124 | 0.0000 |
| MgZrH6Ru | 10 | 4.0349 | 6.83418 | 71.06 | 309.23 | — | 5.5863 | 0.0000 |
| MgZrH6Ru | 15 | 4.0998 | 6.83943 | 70.59 | 311.55 | — | 5.6631 | 0.0000 |
| MgZrH6Ru | 20 | 4.1905 | 6.95026 | 69.19 | 314.13 | — | 5.7367 | 0.0000 |
| MgZrH6Ru | 25 | 4.2103 | 6.88065 | 68.49 | 317.51 | — | 5.6625 | 0.0000 |
| MgZrH6Ru | 30 | 4.1494 | 6.66267 | 68.31 | 320.87 | — | 5.4806 | 0.0000 |
| MgZrH6Ru | 35 | 4.0328 | 6.37611 | 68.37 | 323.80 | — | 5.2491 | 0.0000 |
| MgZrH6Ru | 40 | 3.8850 | 6.07113 | 68.50 | 326.21 | — | 5.0035 | 0.0000 |
| MgZrH6Ru | 45 | 3.7238 | 5.77251 | 68.66 | 328.16 | — | 4.7627 | 0.0000 |
| MgZrH6Ru | 50 | 3.5607 | 5.49087 | 68.81 | 329.72 | — | 4.5344 | 0.0000 |

Partial λ uses unsmoothed mode sums below 30 meV, from 30 to below 100 meV and at least 100 meV. Cosine similarity compares the two displayed α²F curves with identical 2 meV Gaussian smoothing. It measures shape separately from amplitude.

| Cell | mRy | PxD low / mid / high | QE low / mid / high | Cosine |
| --- | ---: | ---: | ---: | ---: |
| LiZrH6Ru | 15 | 0.731 / 0.463 / 0.073 | 0.631 / 0.502 / 0.060 | 0.8328 |
| LiZrH6Ru | 20 | 0.667 / 0.408 / 0.067 | 0.585 / 0.456 / 0.055 | 0.8317 |
| LiZrH6Ru | 25 | 0.627 / 0.371 / 0.063 | 0.545 / 0.417 / 0.051 | 0.8310 |
| NaZrH6Ru | 15 | 0.838 / 0.344 / 0.070 | 0.755 / 0.450 / 0.073 | 0.6676 |
| NaZrH6Ru | 20 | 0.783 / 0.320 / 0.066 | 0.688 / 0.411 / 0.066 | 0.6678 |
| NaZrH6Ru | 25 | 0.733 / 0.298 / 0.061 | 0.630 / 0.377 / 0.060 | 0.6680 |
| MgZrH6Ru | 15 | 1.334 / 0.785 / 0.075 | 6.050 / 0.726 / 0.064 | 0.6169 |
| MgZrH6Ru | 20 | 1.390 / 0.797 / 0.078 | 6.163 / 0.718 / 0.070 | 0.6340 |
| MgZrH6Ru | 25 | 1.424 / 0.788 / 0.081 | 6.108 / 0.699 / 0.073 | 0.6484 |

The original screen uses 6³ k and q and 2³ OMat24 force constants. The QE calculation uses the relaxed primitive cell and a 16³ fit, 8³ coarse SCF and 4³ DFPT mesh. Differences combine changes in geometry, integration, phonons and electronic vertices. The 12³ interpolation adds no independent DFPT samples. Signed negative linewidths are retained and quantified. Large mesh dependence or negative weight warrants a caveat.

All 173 perturbation groups per cell converged. MPI ranks reported IEEE underflow or denormal flags in ph.x. The retained eigenvalues, linewidths and primary sums were checked for finite values. The direct and 12³ λ values provide an independent quadrature check. The raw uncorrected Γ translations are nonzero, so the DOS and dispersion use the crystal acoustic sum rule.

A fixed-density check selects the 6³ submesh of the new 12³ bands. Differences from the original 6³ screen include geometric and self-consistency effects. The difference between the middle columns isolates sampling at unchanged density.

| N(EF), 20 mRy | Archive 6³ | Subset 6³ | Relaxed 12³ | Fit 16³ |
| --- | ---: | ---: | ---: | ---: |
| LiZrH6Ru | 3.4381 | 3.4643 | 3.5055 | 3.5057 |
| NaZrH6Ru | 3.8104 | 3.8233 | 3.9150 | 3.9150 |
| MgZrH6Ru | 4.1068 | 4.0960 | 4.1898 | 4.1905 |


## Reproduction

All files are relative to benchmarks/gnome_dfpt_validation. Use Python 3.12 with NumPy, SciPy, ASE, spglib and Matplotlib. The reference script reads the two original archives and validates their checksums. To refresh an existing calculation on the configured Windows host, run

~~~powershell
python -B reference.py
python -B collect.py
python -B soft.py collect
python -B report.py
python -B verify.py --remote
~~~

For an offline check from this directory run python -B verify.py. The verifier tests source and QE hashes, run completeness, DOS normalization, spectral moments and Allen–Dynes factors from the stored mode weights.

For a fresh calculation use an empty directory under the designated remote validation root. Run the following commands from the local validation directory. Replace the remote subdirectory name for a new run. The scheduler receives no wall-time limit.

~~~powershell
python -B generate.py prepare
python -B generate.py controls
$key = 'C:/Users/DELL/.ssh/hpclogin_sdiat_ed25519'
$hostNameQE = 'xin.chen@hpclogin.sdiat.cn'
$base = '/public/home/xin.chen/running/PxD_EPC/gnome_dfpt_validation/replay'
ssh -i $key $hostNameQE "mkdir $base && mkdir -p $base/runs/{Li,Na,Mg}ZrH6Ru"
scp -i $key generate.py run.sh post.sh controls.sh verify.sh pseudo.sha256 pseudo.json binaries.sha256 phonons.py epc.py "${hostNameQE}:$base/"
foreach ($f in 'LiZrH6Ru','NaZrH6Ru','MgZrH6Ru') {
    scp -i $key "runs/$f/initial.json" "runs/$f/relax.in" "runs/$f/raw.in" "${hostNameQE}:$base/runs/$f/"
}
ssh -i $key $hostNameQE "source /etc/profile; cd $base && bash run.sh submit LiZrH6Ru NaZrH6Ru MgZrH6Ru"
# Once the main jobs have finished, run independent geometry and spin controls
ssh -i $key $hostNameQE "source /etc/profile; cd $base && bash controls.sh submit LiZrH6Ru NaZrH6Ru MgZrH6Ru"
# After the controls
python -B narrow.py
foreach ($f in 'LiZrH6Ru','NaZrH6Ru','MgZrH6Ru') {
    ssh -i $key $hostNameQE "source /etc/profile; cd $base && mkdir runs/$f/dense && jsub -q normal -n 48 -R 'span[hosts=1]' -J ${f}_dense bash $base/controls.sh dense $f"
    ssh -i $key $hostNameQE "mkdir $base/runs/$f/narrow $base/runs/$f/fine"
    foreach ($kind in 'narrow','fine') {
        $inputs = (Get-ChildItem "runs/$f/$kind/*.in").FullName
        scp -i $key @inputs "${hostNameQE}:$base/runs/$f/$kind/"
    }
    ssh -i $key $hostNameQE "source /etc/profile; cd $base && bash verify.sh submit $f narrow fine"
}
ssh -i $key $hostNameQE "source /etc/profile; cd $base && mkdir -p runs/MgZrH6Ru/{soft,released}"
$inputs = (Get-ChildItem "runs/MgZrH6Ru/soft/*.in").FullName
scp -i $key @inputs runs/MgZrH6Ru/soft/manifest.json "${hostNameQE}:$base/runs/MgZrH6Ru/soft/"
scp -i $key runs/MgZrH6Ru/released/release.in "${hostNameQE}:$base/runs/MgZrH6Ru/released/"
ssh -i $key $hostNameQE "source /etc/profile; cd $base && bash verify.sh submit MgZrH6Ru gamma12 gamma16 soft released"
~~~

The commands above replay the archived frozen distortions. To regenerate them from the archived eigenvectors, run python -B soft.py prepare and python -B distort.py. The collector targets the original directory and the replay directory is separate. Only jsub jobs run QE. Large wavefunctions remain remote.

## Interpretation and provenance

All EPC results use nonmagnetic DFPT and μ* = 0.10 with both Allen–Dynes factors. The logarithmic and rms frequencies use partial λ as weights. See [QE phonon inputs](https://www.quantum-espresso.org/Doc/INPUT_PH.html) and [QE 7.6 source](https://github.com/QEF/q-e/tree/qe-7.6/PHonon/PH) for implementation details. No anharmonic, quantum nuclear, thermodynamic stability or experimental claim follows from this screen.

For these comparisons a sampled imaginary mode beyond the three translations fails the cubic harmonic test. A lower-energy FM solution at the target width also fails the nonmagnetic test if it gains more than 0.1 meV and retains more than 0.05 μB. Any moment exceeding 0.05 μB on a sensitivity test triggers a caveat. Other pass criteria chosen here include a converged structure, less than 20% error in both central Tc and λ, less than 15% Tc variation to either neighboring width, less than 20% direct-to-interpolated λ drift and less than 1% negative λ weight.

All six PseudoDojo UPFs matched the local reference archives and the remote staged hashes. Job 329339 handed off after completed Na relaxation on a slow node. The Mg controls wrapper 329342 returned 1 after saving all six individually converged PW outputs. Their completion records, hashes and XML were checked independently. Job 329344 used only Li Γ for file-format testing and supplies no physical data. The extra Mg Γ tests used a clean QE stop request on slow nodes after the SCF runs. Jobs 329367 and 329371 reuse those SCF files. No main DFPT run was stopped.

- LiZrH6Ru jobs 329338, 329341, 329364, 329378, 329394
- NaZrH6Ru jobs 329339, 329343, 329348, 329349, 329363, 329379, 329395
- MgZrH6Ru jobs 329340, 329342, 329346, 329354, 329355, 329356, 329358, 329367, 329371, 329380, 329396
