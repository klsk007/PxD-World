from itertools import product

from ase import Atoms
import numpy as np
from scipy.special import erf
import torch

from pxd_epc.realspace_potential import (
    BOHR_A, HARTREE_EV, HARTREE_COULOMB_EV_A, _pbe_grid, hartree_potential,
    ionic_and_core, pbe_potential, read_locpot,
)
from pxd_epc.vasp_io import write_chgcar


def test_periodic_gaussian_poisson():
    # Neutral spherical source. Its Coulomb potential is a difference of
    # erf functions so periodic images can be summed directly in real space.
    side, n = 16., 52
    x = np.arange(-n//2, n//2) * (side / n)
    rho = np.zeros((n,) * 3)
    v = np.zeros_like(rho)
    for shift in product((-side, 0., side), repeat=3):
        r = np.sqrt(sum(np.ix_(*[(x + s)**2 for s in shift])))
        for sigma, sign in ((.85, 1.), (1.25, -1.)):
            rho += sign * np.exp(-.5*(r/sigma)**2) / (np.sqrt(2*np.pi)*sigma)**3
            ratio = np.full_like(r, np.sqrt(2/np.pi)/sigma)
            np.divide(erf(r/(np.sqrt(2)*sigma)), r, out=ratio, where=r > 0)
            v += sign * HARTREE_COULOMB_EV_A * ratio
    result = hartree_potential(rho, np.eye(3) * side)
    assert np.max(np.abs(result - (v - v.mean()))) < 1.e-10


def test_skew_cell_poisson_removes_background():
    cell = np.array([[3., 1., 0.], [0., 3., 0.], [1., 1., 3.]])
    h = np.array([1, -2, 1])
    frac = np.indices((9, 9, 9))/9
    wave = np.cos(2*np.pi * (frac * h[:, None, None, None]).sum(axis=0))
    k = 2*np.pi * np.linalg.solve(cell, h)
    expected = 4*np.pi * HARTREE_COULOMB_EV_A * wave / (k @ k)
    np.testing.assert_allclose(hartree_potential(7 + wave, cell), expected, atol=1.e-12)


def test_pbe_functional_derivative_with_gradients():
    cell = np.array([[3., 1., 0.], [0., 3., 0.], [1., 1., 3.]])
    rng = np.random.default_rng(22)
    rho = rng.uniform(.1, .6, (7, 6, 5))
    pert = rng.standard_normal(rho.shape)

    def energy_density(t):
        n = torch.as_tensor((rho + t*pert) * BOHR_A**3)
        return _pbe_grid(n, cell).mean().item() * HARTREE_EV / BOHR_A**3

    with torch.inference_mode():
        calc = np.mean(pbe_potential(rho, cell) * pert)
    h = 1.e-5
    ref = (energy_density(h) - energy_density(-h))/(2*h)
    assert abs(calc - ref) < 1.e-8


def test_potcar_core_and_ionic_translation(tmp_path):
    # Synthetic short-range and partial core tables with known G=0.
    pot = tmp_path / "POTCAR"
    rows = ("1 1 1 1 1\n" * 200)
    pot.write_text("PAW_PBE H\n ZVAL = 1.0\n local part\n 50.0\n" + rows +
                   " core charge-density (partial)\n" + rows + "End of Dataset\n")
    a = Atoms("H", cell=np.eye(3) * 4, pbc=True)
    shape = (9, 9, 9)
    v, core = ionic_and_core(a, shape, pot)
    a.positions[0, 0] += 4/9
    shifted, sc = ionic_and_core(a, shape, pot)
    np.testing.assert_allclose(sc, np.roll(core, 1, axis=0), atol=1.e-12)
    np.testing.assert_allclose(shifted, np.roll(v, 1, axis=0), atol=1.e-12)
    assert abs(v.mean()) < 1.e-12
    assert abs(core.mean()*64 - 1) < 1.e-12
    assert abs(np.fft.fftn(v)[1, 0, 0] / v.size * 64 -
               (1 - 4*np.pi * HARTREE_COULOMB_EV_A / (np.pi/2)**2)) < 1.e-12


def test_locpot_removes_offset_without_volume_scaling(tmp_path):
    a = Atoms("H", cell=np.eye(3) * 4, pbc=True)
    raw = np.arange(60.).reshape(3, 4, 5)
    path = tmp_path / "LOCPOT"
    write_chgcar(path, a, raw/a.get_volume())
    np.testing.assert_allclose(read_locpot(path), raw - raw.mean())
