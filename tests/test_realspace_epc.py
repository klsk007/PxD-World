"""Independent unit regressions for the public Method 1 interface."""
import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.constants import electron_volt, Boltzmann

from pxd_epc.realspace_epc import (
    PAWCorrection, Wavecar, allen_dynes, deformation, fold_supercell,
    hartree_potential, transition_derivatives,
)
from pxd_epc.screening import HARTREE_COULOMB_EV_A


def test_periodic_gaussian_and_uniform_background():
    # Analytical Fourier series for a unit periodized Gaussian. Evaluate
    # V(0) and V(L/4,0,0) independently, without calling an FFT.
    length, sigma, n = 8., .7, 36
    x = length * np.arange(n) / n
    line = sum(np.exp(-.5*((x-i*length)/sigma)**2) for i in range(-2, 4))
    line /= np.sqrt(2*np.pi)*sigma
    rho = np.einsum("i,j,k->ijk", line, line, line) - length**-3
    v = hartree_potential(rho, np.eye(3)*length)
    h, k, ell = np.ogrid[-22:23, -22:23, -22:23]
    g2 = (h*h+k*k+ell*ell)*(2*np.pi/length)**2
    g2[22, 22, 22] = np.inf
    vk = 4*np.pi*HARTREE_COULOMB_EV_A/length**3 * np.exp(-.5*g2*sigma**2) / g2
    for i in (0, n//4):
        assert abs(v[i, 0, 0] - (vk*np.cos(2*np.pi*h*i/n)).sum()) < 1e-10


def test_gamma_hellmann_feynman():
    # A periodic one-band lattice Hamiltonian with nonconstant local field.
    n = 9
    x = 2*np.pi*np.arange(n)/n
    h = np.diag(np.cos(x) + .2*np.sin(2*x))
    hop = np.roll(np.eye(n), 1, axis=1)
    h -= hop + hop.T
    v = np.cos(x+.3) + .1*np.sin(3*x)
    _, states = np.linalg.eigh(h)
    wave = Wavecar.__new__(Wavecar)
    wave.kpoints = np.zeros((1, 3))
    wave.bloch = lambda ik, bands, shape: states[:, bands].T.reshape(-1, *shape)
    local, _ = transition_derivatives(wave, v[None, :, None, None], (1, 1, 1),
                                      wave.kpoints, 0, 0, 0, [1], [1])
    step = 2e-5
    fd = np.diff([np.linalg.eigvalsh(h + s*np.diag(v))[1] for s in (-step, step)])/(2*step)
    assert abs(fd.item() - local.item()) < 2.e-9


def test_paw_generalized_hellmann_feynman_and_hermiticity(monkeypatch):
    rng = np.random.default_rng(11)
    kg = np.arange(-2, 3)
    p = .15*(rng.normal(size=(5, 2)) + 1j*rng.normal(size=(5, 2)))
    d = np.array([[2., -.5], [-.5, 1.]])
    dd = np.array([[.6, -.2], [-.2, -.4]])
    q = np.diag([.2, .16])
    v = np.diag(kg**2+.1*kg)

    def solve(t):
        b = np.exp(-1j*kg*t)[:, None]*p
        return eigh(v+b@(d+t*dd)@b.conj().T, np.eye(5)+b@q@b.conj().T)

    energy, states = solve(0.)
    wave = Wavecar.__new__(Wavecar)
    wave.nk, wave.nb = 1, 5
    wave.kpoints = np.zeros((1, 3))
    wave.energies = energy[None]
    wave.cell = np.eye(3)*2*np.pi
    wave.gvectors = [np.outer(kg, [1, 0, 0])]
    wave.coefficients = lambda ik, bands: states[:, bands].T
    monkeypatch.setattr("pxd_epc.realspace_paw.projectors", lambda *args: [(p, q)])
    grad = np.zeros((3, 1, 2, 2))
    grad[0, 0] = dd
    corr = PAWCorrection(wave, ["A"], None, wave.kpoints, (1, 1, 1), [d], [grad])
    labels = np.array([[0, 0, i, j] for j in range(5) for i in range(5)]).T
    matrix = corr(0, labels)[:, 0].reshape(5, 5)
    np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-14)
    step = 1e-5
    fd = (solve(step)[0]-solve(-step)[0])/(2*step)
    np.testing.assert_allclose(matrix.diagonal(), fd, atol=2e-9, rtol=0)


def test_q_reversal_and_zero_mode():
    rng = np.random.default_rng(23)
    rho0 = rng.normal(size=(21, 4, 3))
    rho1 = rng.normal(size=rho0.shape)
    v, before = deformation(rho1, rho0, .01, 5.)
    assert abs(v.mean()) < 5e-15
    assert before == pytest.approx(250*(rho1-rho0).mean())
    q = np.array([1/3, 0, 0])
    ket, bra = rng.normal(size=(2, 7, 4, 3)) + 1j*rng.normal(size=(2, 7, 4, 3))
    g = np.vdot(bra, fold_supercell(v, (3, 1, 1), q)*ket)
    rev = np.vdot(ket, fold_supercell(v, (3, 1, 1), -q)*bra)
    assert abs(g-rev.conjugate()) < 1.e-11


def test_allen_dynes_strong_coupling():
    mev = Boltzmann/electron_volt*1000
    row = allen_dynes(1.5, 500*mev, 600*mev, .10)
    assert row["tc_mcmillan_K"] == pytest.approx(56.9969692178058, abs=1e-10)
    assert row["tc_allen_dynes_K"] == pytest.approx(63.978339820151575, abs=1e-10)
    assert allen_dynes(.05, 10, 10)["tc_allen_dynes_K"] == 0.

def _upf(tmp_path, kind="NC"):
    from pxd_epc.realspace_epc import NCUPF

    r = np.linspace(0, 8, 801)
    def field(tag, v, attr=""):
        return f"<{tag} {attr}>" + " ".join(map(str, v)) + f"</{tag}>\n"

    p = tmp_path/"test.upf"
    p.write_text(
        f'<UPF version="2.0.1"><PP_HEADER pseudo_type="{kind}" element="H" '
        f'number_of_proj="3" mesh_size="{len(r)}" z_valence="1"/>'
        + "<PP_MESH>" + field("PP_R", r) + field("PP_RAB", np.full_like(r, .01)) + "</PP_MESH>"
        + field("PP_LOCAL", -2/np.sqrt(r*r+.25))
        + field("PP_RHOATOM", 4/np.sqrt(np.pi)*r*r*np.exp(-r*r))
        + "<PP_NONLOCAL>"
        + field("PP_BETA.1", r*np.exp(-r*r), 'angular_momentum="0"')
        + field("PP_BETA.2", r*r*np.exp(-r*r), 'angular_momentum="1"')
        + field("PP_BETA.3", r*r*np.exp(-2*r*r), 'angular_momentum="1"')
        + field("PP_DIJ", [1, 0, 0, 0, -2, .3, 0, .3, 1.5]) + "</PP_NONLOCAL></UPF>")
    return NCUPF.read(p)


def test_nc_radial_normalization_and_reject_augmentation(tmp_path):
    from pxd_epc.realspace_potential import BOHR_A, HARTREE_EV

    pp = _upf(tmp_path)
    kg = np.array([[0, 0, 0], [1., 2., 3.]])/BOHR_A
    b, d = pp.projectors(kg, [0, 0, 0], BOHR_A**3)
    np.testing.assert_allclose(b[:, 0], np.pi/2*np.exp(-np.array([0, 14])/4), atol=1e-10)
    np.testing.assert_allclose(b[0, 1:], 0., atol=1e-13)
    np.testing.assert_allclose(d[1:4, 4:], .15*HARTREE_EV*np.eye(3))
    np.testing.assert_allclose(pp.form_factors(np.array([0., 1./BOHR_A]))[1],
                               [1., np.exp(-.25)], atol=1e-11)
    for k in ("US", "PAW"):
        with pytest.raises(ValueError, match="scalar NC"):
            _upf(tmp_path, k)


def test_nc_zero_probe_derivative_reciprocity_and_splitting(tmp_path):
    from pxd_epc.realspace_epc import KBCorrection

    pp = _upf(tmp_path)
    rng = np.random.default_rng(123)
    wave = Wavecar.__new__(Wavecar)
    wave.cell = np.array([[3., 0, 0], [1., 3., 0], [0, 0, 4.]])
    wave.nk, wave.nb = 2, 2
    wave.kpoints = np.array([[.25, .1, 0], [-.25, .1, 0]])
    wave.gvectors = [np.array(list(np.ndindex(3, 3, 3)))-1]*2
    coeff = [np.linalg.qr(rng.normal(size=(27, 2))+1j*rng.normal(size=(27, 2)))[0].T
             for _ in range(2)]
    wave.coefficients = lambda k, bands: coeff[k][bands]
    pos = np.array([1.4, .7, .1])
    kb = KBCorrection(wave, [pos], [pp])
    assert kb.displaced_dft_probes == 0
    q = np.array([[.5, 0, 0], [-.5, 0, 0], [0., 0, 0]])
    v = rng.normal(size=(3, 18, 9, 9))

    def block(iq, i, j):
        return transition_derivatives(wave, v, (2, 1, 1), q, iq, i, j, [0, 1], [0, 1], kb)

    local, full = block(0, 0, 1)
    np.testing.assert_allclose(full, block(1, 1, 0)[1].conj().transpose(0, 2, 1), atol=1e-11)

    def operator(i, j, shift):
        # Independent translation of both projectors at fixed equilibrium states.
        b = []
        for k in (i, j):
            kg = (wave.kpoints[k]+wave.gvectors[k]) @ (2*np.pi*np.linalg.inv(wave.cell).T)
            proj, d = pp.projectors(kg, pos+shift, np.linalg.det(wave.cell))
            b.append(coeff[k].conj() @ proj)
        return b[1] @ d @ b[0].conj().T

    h = 1e-5
    for axis, disp in enumerate(h*np.eye(3)):
        fd = (operator(0, 1, disp)-operator(0, 1, -disp))/(2*h)
        np.testing.assert_allclose(full[axis]-local[axis], fd, atol=1e-8)
    smooth, total = block(2, 0, 0)
    np.testing.assert_allclose(total, total.conj().transpose(0, 2, 1), atol=1e-11)
    # Cancel the equilibrium block to construct a degenerate doublet.
    eq = operator(0, 0, 0.)
    gaps = [np.ptp(np.linalg.eigvalsh(operator(0, 0, [0, x, 0])-eq+x*smooth[1]))
            for x in (h, -h)]
    assert np.mean(gaps)/h == pytest.approx(np.ptp(np.linalg.eigvalsh(total[1])), abs=1e-8)


def test_wigner_seitz_exact_on_commensurate_and_dense_skew_meshes():
    from pxd_epc.realspace_epc import WignerSeitz

    cell = np.array([[2., 0, 0], [1., 1.7, 0], [.8, .3, 1.1]])
    pos = np.array([[0, 0, 0], [.3, .6, .4]]) @ cell
    rep, grid = np.array([3, 3, 2]), np.array([3, 2, 2])
    v = np.random.default_rng(34).normal(size=(6, *(rep*grid)))
    ws = WignerSeitz(cell, pos, rep, v.shape[1:])
    for t in np.ndindex(*rep):
        q = t/rep
        np.testing.assert_allclose(ws.fold(v, q), fold_supercell(v, rep, q), atol=2e-13)
    q = np.array([1/6, 2/6, 1/4])
    f = ws.fold(v, q)
    np.testing.assert_allclose(ws.fold(v, -q), f.conj(), atol=1e-13)
    np.testing.assert_allclose(ws.fold(v, q+[1, 0, -1]), f, atol=1e-13)
    # Brute-force Cartesian minimum images at a noncommensurate q.
    images = (np.array(list(np.ndindex(7, 7, 7)))-3)*rep
    for a in range(2):
        for x in np.ndindex(*grid):
            expected = 0j
            for t in np.ndindex(*rep):
                trans = t+images
                distance = np.linalg.norm((trans+x/grid) @ cell-pos[a], axis=1)
                ties = trans[distance <= distance.min()+1e-9]
                expected += v[(3*a, *tuple(t*grid+x))]*np.exp(-2j*np.pi*(ties @ q)).mean()
            assert f[(3*a, *x)] == pytest.approx(expected, abs=1e-12)


def test_ws_face_edge_and_corner_weights():
    from pxd_epc.realspace_epc import WignerSeitz

    v = np.ones((3, 2, 2, 2))
    ws = WignerSeitz(np.eye(3), [[0, 0, 0]], [2]*3, v.shape[1:])
    for t in np.ndindex(6, 6, 6):
        q = np.array(t)/6
        np.testing.assert_allclose(ws.fold(v, q), np.prod(1+np.cos(2*np.pi*q)), atol=2e-14)


def test_qe_xml_hdf5_wave_and_density_units(tmp_path):
    from pxd_epc.realspace_epc import QEWave
    from pxd_epc.realspace_potential import BOHR_A, HARTREE_EV

    h5py = pytest.importorskip("h5py")
    (tmp_path/"data-file-schema.xml").write_text("""
        <espresso><output>
        <convergence_info><scf_conv><convergence_achieved>true</convergence_achieved>
        </scf_conv></convergence_info>
        <atomic_structure alat="4"><atomic_positions><atom name="H">1 0 0</atom></atomic_positions>
        <cell><a1>4 0 0</a1><a2>0 4 0</a2><a3>0 0 4</a3></cell></atomic_structure>
        <basis_set><ecutrho>20</ecutrho><fft_grid nr1="5" nr2="5" nr3="5"/></basis_set>
        <band_structure><fermi_energy>0.2</fermi_energy><nelec>1</nelec>
        <ks_energies><k_point weight="2">0.25 0 0</k_point><npw>2</npw>
        <eigenvalues>0.1</eigenvalues></ks_energies></band_structure>
        </output></espresso>""")
    with h5py.File(tmp_path/"wfc1.hdf5", "w") as h:
        h.attrs.update(ik=1, npol=1, gamma_only=np.bytes_(".FALSE."), scale_factor=1.,
                       xk=[np.pi/8, 0, 0])
        h["MillerIndices"] = [[0, 0, 0], [-1, 0, 0]]
        h["evc"] = np.array([[1., 0., 0., 1.]])/np.sqrt(2)
    with h5py.File(tmp_path/"charge-density.hdf5", "w") as h:
        h.attrs.update(nspin=1, gamma_only=np.bytes_(".FALSE."))
        h["MillerIndices"] = [[0, 0, 0], [1, 0, 0], [-1, 0, 0]]
        h["rhotot_g"] = np.array([1., 0., .25, 0, .25, 0])/64
    wave = QEWave(tmp_path)
    np.testing.assert_allclose(wave.kpoints, [[.25, 0, 0]])
    np.testing.assert_allclose(wave.energies, [[.1*HARTREE_EV]])
    np.testing.assert_allclose(wave.positions, [[BOHR_A, 0, 0]])
    x = 2*np.pi*np.arange(5)/5
    psi = (1+1j*np.exp(-1j*x))*np.exp(.25j*x)/np.sqrt(250)
    np.testing.assert_allclose(wave.bloch(0, [0], wave.shape)[0, :, 0, 0], psi)
    np.testing.assert_allclose(wave.density()[:, 0, 0], (1+.5*np.cos(x))/(4*BOHR_A)**3)


def test_nc_local_ionic_hartree_nlcc_linear_response(tmp_path):
    from pxd_epc.realspace_epc import nc_local_derivatives, pbe_potential
    from pxd_epc.realspace_potential import BOHR_A
    pp = _upf(tmp_path)
    pp.core = np.exp(-pp.r**2)/10
    cell = 4*np.eye(3)
    shape = (13,)*3
    origin = np.array([1.4, 2.1, .9])
    rho0 = np.ones(shape)*.3
    limit = 12
    dv = nc_local_derivatives(cell, [origin], [pp], [1]*3, rho0, np.zeros((3, *shape)),
                              ecutrho_Ry=limit, xc_step_A=1e-5)
    freq = np.fft.fftfreq(13)*13*2*np.pi/4
    g = np.stack(np.meshgrid(freq, freq, freq, indexing="ij"), axis=-1)
    norm = np.linalg.norm(g, axis=-1)
    mask = (norm*BOHR_A)**2 <= limit
    factors = pp.form_factors(norm)

    def shifted(dx):
        phase = np.exp(-1j*(g @ (origin+[dx, 0, 0])))*mask/64
        return [np.fft.ifftn(f*phase, norm="forward").real for f in factors]

    ref = shifted(0)[1]
    def potential(dx):
        ion, val, core = shifted(dx)
        n = rho0+val-ref
        xc = pbe_potential(n+core, cell)
        out = ion+hartree_potential(n, cell)+np.fft.ifftn(mask*np.fft.fftn(xc)).real
        return out-out.mean()
    step = 1e-5
    fd = (potential(step)-potential(-step))/(2*step)
    np.testing.assert_allclose(dv[0], fd, atol=2e-7, rtol=1e-7)


def test_dense_cartesian_projection_matches_direct_bloch_sum(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from v22_dense import gram_matrix, project
    from pxd_epc.realspace_epc import KBCorrection, WignerSeitz, spectrum

    pp = _upf(tmp_path)
    wave = Wavecar.__new__(Wavecar)
    wave.cell = np.eye(3)*3
    wave.nk, wave.nb = 6, 1
    wave.nelec = 1.
    wave.kpoints = np.outer(np.arange(6)/6, [1, 0, 0])
    wave.weights = np.ones(6)/6
    wave.energies = np.cos(2*np.pi*wave.kpoints[:, :1])*.1
    wave.fermi = 0.
    wave.gvectors = [np.array([[0, 0, 0], [-1, 0, 0]])]*6
    wave.coefficients = lambda ik, bands: np.array([[.8, .6j]])
    pos = np.array([[.6, 1., 1.]])
    kb = KBCorrection(wave, pos, [pp])
    v = np.random.default_rng(10).normal(size=(3, 14, 7, 7))
    ws = WignerSeitz(wave.cell, pos, [2, 1, 1], v.shape[1:])
    freq = np.tile([30., 50., 70.], (6, 1))
    freq[0] = 0
    modes = dict(qpoints=wave.kpoints, energies_meV=freq, masses=np.array([9.]),
                 eigenvectors=np.tile(np.diag([1j, 1, -1j]), (6, 1, 1)))
    widths = np.array([.1, .2])
    direct = spectrum(wave, v, ws.repeats, modes, widths, correction=kb, interpolation=ws)
    t = gram_matrix(wave, ws, [v], wave.kpoints, kb, device="cpu", widths=widths)
    dense = project(t["gram"][0], t["joint"], modes, t["dos"], widths)
    for a, b in zip(direct["results"], dense["results"]):
        for key in ("lambda_qnu", "lambda_epc", "omega_log_K", "tc_allen_dynes_K"):
            np.testing.assert_allclose(a[key], b[key], atol=1e-11)


def test_two_mesh_double_delta_matches_explicit_periodic_interpolation(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from scipy.special import erfc
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from v22_dense import integration_weights, gaussian_fermi

    rng = np.random.default_rng(71)
    points = np.array(list(np.ndindex(3, 3, 3)))
    rng.shuffle(points)
    energies = rng.normal(size=(6, 6, 6, 2))
    widths = np.array([.3, .5])
    wave = SimpleNamespace(energies=energies[tuple((2*points).T)], kpoints=points/3, nelec=1.5,
                           nk=len(points), nb=2)
    levels, dos, active, dd = integration_weights(wave, widths, energies)
    ef, delta, ref_dos = gaussian_fermi(energies, wave.nelec, widths)
    np.testing.assert_allclose(ef, levels[:2])
    np.testing.assert_allclose(dos[:2], ref_dos)
    np.testing.assert_allclose(erfc((energies[..., None]-ef)/widths).sum(axis=(0,1,2,3))/216, 1.5)
    assert active.all()
    q = np.array([1/3, -1/3, 0.])
    i = np.arange(wave.nk)
    j = [np.argmin(np.linalg.norm(points-(p+[1, -1, 0]) % 3, axis=1)) for p in points]
    weight = dd(q, i, j, np.zeros_like(i), np.ones_like(i))
    g2 = rng.uniform(size=(3, 3, 3))
    dense = g2
    for axis in range(3):
        odd = .5*(dense+np.roll(dense, -1, axis=axis))
        dense = np.stack([dense, odd], axis=axis+1)
        dense = dense.reshape(*dense.shape[:axis], 6, *dense.shape[axis+2:])
    expected = (dense[..., None]*delta[..., 0, :]*
                np.roll(delta[..., 1, :], [-2, 2, 0], axis=(0,1,2))).mean(axis=(0,1,2))
    np.testing.assert_allclose(g2[tuple(points.T)] @ weight[:, :2]/wave.nk, expected, atol=1e-14)

