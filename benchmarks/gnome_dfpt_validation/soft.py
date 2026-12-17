"""Frozen-mode test of MgZrH6Ru Γ. Run prepare locally, then collect after SCFs."""
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import spglib
from ase.io import read
from ase import Atoms
from ase.neighborlist import neighbor_list
from scipy.constants import physical_constants, atomic_mass, elementary_charge, c
from phonons import modes, read_structure, CM_TO_MEV

CASE = Path(__file__).resolve().parent / "runs" / "MgZrH6Ru"
DIR = CASE / "soft"
JOBS = "d8p02 d8m02 d12p02 d12m02 o12zero o12p02 o12m02 d8p04 d8m04 d12p04 d12m04".split()
BOHR = physical_constants["Bohr radius"][0] * 1.e10
HA = physical_constants["Hartree energy in eV"][0]
OMAT = "1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b"
RADIUS, MAX_NBR = 6., 300


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    if path.exists() and path.read_bytes() != data.encode():
        raise FileExistsError(path)
    path.write_bytes(data.encode())


def geometry(atoms):
    return atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers


def pattern(atoms):
    """Select the member of the degenerate triplet closest to RuH6 rotation about z."""
    at, symbols, mass = read_structure(CASE / "scf.in")
    q, freq, u = modes(CASE / "dyn1", 1, at)
    assert np.linalg.norm(q) < 1e-7 and (freq[0, :3] < 0).all()
    assert np.ptp(freq[0, :3]) < 1e-5 and np.max(abs(u[0, :3].imag)) < 1e-6
    assert np.max(abs(u[0, :3, symbols != "H"])) < 1e-6
    r = atoms.get_distances(8, range(len(atoms)), mic=True, vector=True)
    r[symbols != "H"] = 0.
    axes = np.rint(r / np.linalg.norm(r, axis=1).max())
    assert np.allclose(r, axes * np.linalg.norm(r, axis=1).max())
    tangent = np.cross([0., 0., 1.], axes)
    v = u[0, :3].real.reshape(3, -1).T
    coeff = np.linalg.lstsq(v, tangent.ravel(), rcond=None)[0]
    projected = (v @ coeff).reshape(-1, 3)
    # The I-4 subgroup admits alternating z motion on the four equatorial H.
    # Average over equivalent H to remove the six-digit printing noise.
    z = np.zeros_like(tangent)
    z[:, 2] = axes[:, 0]**2 - axes[:, 1]**2
    sym = (tangent * np.sum(tangent*projected) + z * np.sum(z*projected)) / 4
    rot_overlap = float(np.sum(projected**2) / np.sum(tangent**2))
    residual = float(np.linalg.norm(projected-sym)/np.linalg.norm(projected))
    assert residual < 5e-6 and rot_overlap > .95
    b = sym / np.linalg.norm(sym, axis=1).max()
    return dict(dyn1_sha256=sha(CASE / "dyn1"), modes_1based=[1,2,3],
                frequency_cm1=freq[0,:3].tolist(), rotation_axis=[0,0,1],
                rotation_subspace_overlap_squared=rot_overlap,
                symmetrization_relative_residual=residual, coefficients=coeff.tolist(),
                direction_xyz=b.tolist(), mass_eff_amu=float(np.sum(mass[:,None]*b**2)))


def prepare():
    DIR.mkdir(exist_ok=True)
    a = read(CASE/"scf.in", format="espresso-in")
    orig = read(CASE/"relax.in", format="espresso-in")
    assert a.get_chemical_symbols() == orig.get_chemical_symbols()
    mode = pattern(a)
    jobs = {}
    for name in JOBS:
        k = 8 if name.startswith("d8") else 12
        amp = 0. if name.endswith("zero") else int(name[-2:]) * (.01 if "p" in name else -.01)
        b = (a if name.startswith("d") else orig).copy()
        b.positions += amp * np.array(mode["direction_xyz"])
        sg = spglib.get_spacegroup(geometry(b), symprec=1e-6)
        assert sg == ("I-4 (82)" if amp else "F-43m (216)"), sg
        ir, _ = spglib.get_ir_reciprocal_mesh([k]*3, geometry(b), symprec=1e-6)
        template = (CASE/("scf.in" if k==8 else "nm.in")).read_text()
        head = re.sub(r"outdir='[^']+'", f"outdir='./out_{name}'", template.split("CELL_PARAMETERS")[0])
        row = lambda xyz: " ".join(f"{v:.14f}" for v in xyz) + "\n"
        text = head + "CELL_PARAMETERS angstrom\n" + "".join(map(row, b.cell.array))
        text += "ATOMIC_POSITIONS crystal\n"
        text += "".join(f"{s} "+row(p) for s,p in zip(b.get_chemical_symbols(),b.get_scaled_positions()))
        text += f"K_POINTS automatic\n{k} {k} {k} 0 0 0\n"
        dest = DIR / (name + ".in")
        write(dest, text)
        jobs[name] = dict(k=k, amplitude_A=amp, spacegroup=sg, n_ir=len(set(ir)),
                          center=("scf" if k==8 else "nm") if name.startswith("d") else "o12zero",
                          geometry="DFT" if name.startswith("d") else "OMat24_projected",
                          input_sha256=sha(dest))
    write(DIR/"manifest.json", json.dumps(dict(mode=mode,jobs=jobs),indent=2) + "\n")
    print(mode)
    print([(name,j["n_ir"]) for name,j in jobs.items()])


def measurement(name, job, direction):
    root = CASE if name in ("scf","nm") else DIR
    inp = root / (name + ".in")
    log = root / (name + ".out")
    tmp = root / ("out" if name == "scf" else "out_"+name)
    xml = tmp / "audit.save/data-file-schema.xml"
    if not log.is_file() or not xml.is_file():
        return None
    out = log.read_text(errors="replace")
    if "JOB DONE" not in out:
        return None
    assert "convergence NOT achieved" not in out and "Error in routine" not in out
    if "input_sha256" in job:
        assert sha(inp) == job["input_sha256"]
    tree = ET.parse(xml)
    assert tree.find("general_info/creator").get("VERSION") == "7.6"
    data = tree.find("output")
    assert data.findtext("convergence_info/scf_conv/convergence_achieved") == "true"
    assert data.findtext("band_structure/lsda") == "false"
    smear = data.find("band_structure/smearing")
    assert smear.text == "gaussian" and float(smear.get("degauss")) == .010
    grid = tree.find("input/k_points_IBZ/monkhorst_pack")
    assert [int(grid.get(k+str(i))) for k in ["nk","k"] for i in [1,2,3]] == [job["k"]]*3+[0]*3
    assert float(tree.findtext("input/electron_control/conv_thr")) == 5.e-13
    assert float(tree.findtext("input/basis/ecutwfc")) == 48.
    assert float(tree.findtext("input/basis/ecutrho")) == 192.
    nks = int(data.findtext("band_structure/nks"))
    assert nks == job["n_ir"], (name, nks, job["n_ir"])
    actual = data.find("atomic_structure")
    atoms = read(inp, format="espresso-in")
    pos = actual.find("atomic_positions")
    assert [a.get("name") for a in pos] == atoms.get_chemical_symbols()
    xyz = lambda seq: np.array([a.text.split() for a in seq],float)*BOHR
    assert np.allclose(xyz(actual.find("cell")),atoms.cell.array,atol=1.e-6,rtol=0)
    frac = (xyz(pos)-atoms.positions) @ np.linalg.inv(atoms.cell.array)
    assert np.max(abs(frac-np.rint(frac))) < 1.e-6
    energy = float(data.findtext("total_energy/etot"))
    assert abs(float(re.findall(r"!\s+total energy\s+=\s*(\S+)",out)[-1])-2*energy) < 1.e-7
    forces = np.fromstring(data.findtext("forces"),sep=" ").reshape(9,3)*HA/BOHR
    return dict(input_sha256=sha(inp), xml_sha256=sha(xml), output_sha256=sha(log),
                energy_Ha=energy, forces_eV_A=forces.tolist(), projected_force_eV_A=float(np.sum(forces*direction)),
                n_ir=nks, scf_error_Ha=float(data.findtext("convergence_info/scf_conv/scf_error")),
                symmetry_ops=int(data.findtext("symmetries/nsym")))


def frequency(curvature, mass):
    """Convert d²E/dA² (eV/Å², A is max H displacement) to signed wavenumber."""
    w2 = curvature * elementary_charge * 1.e20 / (mass * atomic_mass)
    return float(np.sign(w2)*np.sqrt(abs(w2))/(2*np.pi*c*100))


def checkpoint():
    """Optional read-only metadata verification on hpclogin. No tensor loading."""
    import pickletools
    import zipfile
    p = Path.home()/"running/eqv3_nep_v1/omat24_gradient.pt"
    assert sha(p) == OMAT
    with zipfile.ZipFile(p) as z:
        key, = [k for k in z.namelist() if k.endswith("data.pkl")]
        fields = [(op.name,val) for op,val,_ in pickletools.genops(z.read(key))]
    for name,expected in [("max_radius",RADIUS),("max_neighbors",MAX_NBR)]:
        i, = [i for i,(_,key) in enumerate(fields) if key == name]
        assert fields[i+2][1] == expected
        print(name, expected)


def omat_comparison(mode):
    """Compare mass-weighted subspaces in the same Cartesian frame at Gamma."""
    folder = CASE.parents[2] / "gnome_vhs_doping/gpu/MgZrH6Ru"
    archived = json.loads((folder/"result.json").read_text())
    file = folder/"modes.npz"
    digest = sha(file)
    assert archived["files_sha256"]["modes.npz"] == digest and archived["backbone_sha256"] == OMAT
    at, symbols, mass = read_structure(CASE/"scf.in")
    _, _, u = modes(CASE/"dyn1", 1, at)
    initial = read(CASE/"relax.in", format="espresso-in")
    with np.load(file) as f:
        assert np.array_equal(symbols, f["symbols"]) and np.allclose(mass, f["masses"])
        assert np.linalg.norm(f["qpoints"][0]) < 1e-10 and np.all(f["mesh"] == 2)
        # Discard the small strain, keep the proper polar rotation only.
        left, stretches, right = np.linalg.svd(np.linalg.solve(f["cell"], initial.cell.array))
        rotation = left @ right
        assert np.linalg.det(rotation) > 0 and max(abs(stretches-1)) < .001
        a = Atoms(list(f["symbols"]), positions=f["positions"], cell=f["cell"], pbc=True)
        shift = a.get_scaled_positions()-initial.get_scaled_positions()
        assert abs(shift-np.rint(shift)).max() < .001
        e = (f["eigenvectors"][0] @ rotation).reshape(27,27)
        np.testing.assert_allclose(e@e.T, np.eye(27), atol=1e-9)
        root_m = np.sqrt(mass[:,None])
        basis = np.linalg.qr((u[0,:3].real*root_m).reshape(3,27).T)[0]
        direction = np.array(mode["direction_xyz"])
        z = (direction*root_m).ravel()
        weights = (e @ (z/np.linalg.norm(z)))**2
        subspace = np.sum((e@basis)**2,axis=1)
        matched = np.sort(np.argsort(subspace)[-3:])
        energies = f["energies_meV"][0]
        assert np.all(energies[3:]>0) and np.all(subspace[matched]>.95)
        h_frac = np.sum(e.reshape(27,9,3)[:,symbols=="H"]**2,axis=(1,2))
        # Independently contract the archived IFC and replay the original
        # central differences of forces. At Gamma there is no interpolation.
        v = (direction@rotation.T)[f["site"]].ravel()
        K = float(v @ f["phi"] @ v / np.prod(f["mesh"]))
        x = f["displacements"]
        assert len(x)==54 and np.array_equal(x[::2,0],x[1::2,0])
        assert np.allclose(x[::2,1:],-x[1::2,1:]) and np.allclose(np.linalg.norm(x[:,1:],axis=1),.01)
        fp = f["forces"].reshape(len(x),-1) @ v
        sites = x[::2,0].astype(int)
        delta, diff = x[::2,1:]-x[1::2,1:], fp[::2]-fp[1::2]
        replay = 0.
        for i in np.unique(sites):
            ix = sites==i
            replay -= v.reshape(-1,3)[i] @ np.linalg.solve(delta[ix],diff[ix])
        cm1 = frequency(K,mode["mass_eff_amu"])
        np.testing.assert_allclose(K, replay, atol=1e-9)
        np.testing.assert_allclose(cm1, np.sqrt(weights @ energies**2)/CM_TO_MEV, atol=1e-5)
        i, dist = neighbor_list("id",a,RADIUS+.2)
        neighbors = np.bincount(i[dist<RADIUS])
        gap = float(min(abs(dist-RADIUS)))
        assert gap>.02 and max(neighbors)<MAX_NBR
    return dict(modes_sha256=digest, checkpoint_sha256=OMAT, supercell=[2,2,2],
            step_A=archived["displacement_A"],screen_threshold_meV=archived["threshold_meV"],
            max_radius_A=RADIUS, max_neighbors=MAX_NBR, neighbors_by_site=neighbors.tolist(),
            min_cutoff_gap_A=gap, rotation_to_pw=rotation.tolist(), stretches=stretches.tolist(),
            matched_modes_1based=(matched+1).tolist(), matched_meV=energies[matched].tolist(),
            matched_cm1=(energies[matched]/CM_TO_MEV).tolist(),
            mean_squared_subspace_overlap=float(subspace[matched].mean()),
            matched_direction_weight=float(sum(weights[matched])),
            gamma_meV=energies.tolist(), gamma_H_fraction=h_frac.tolist(),
            gamma_overlap_with_triplet=subspace.tolist(), gamma_direction_weight=weights.tolist(),
            K_eV_A2=K, replay_K_from_forces_eV_A2=float(replay), direction_cm1=cm1)


def collect():
    meta = json.loads((DIR/"manifest.json").read_text())
    mode = meta["mode"]
    assert sha(CASE/"dyn1") == mode["dyn1_sha256"]
    direction = np.array(mode["direction_xyz"])
    mass = mode["mass_eff_amu"]
    tasks = dict(scf=dict(k=8,n_ir=29),nm=dict(k=12,n_ir=72),**meta["jobs"])
    vals = {n:measurement(n,job,direction) for n,job in tasks.items()}
    missing = [n for n,d in vals.items() if d is None]
    pairs, zero = {}, {}
    for prefix in ["d8","d12","o12"]:
        for delta in ["02","04"]:
            p,m = [prefix+s+delta for s in ["p","m"]]
            if p not in vals:
                continue
            job = tasks[p]
            center = job["center"]
            if any(x in missing for x in [p,m,center]):
                continue
            h = job["amplitude_A"]
            dp,dm = [(vals[x]["energy_Ha"]-vals[center]["energy_Ha"])*HA for x in [p,m]]
            fp,fm = [vals[x]["projected_force_eV_A"] for x in [p,m]]
            ke, kf = (dp+dm)/h**2, -(fp-fm)/(2*h)
            pairs[prefix+"_"+delta] = dict(geometry=job["geometry"],k=job["k"],amplitude_A=h,
                delta_E_plus_meV=1000*dp,delta_E_minus_meV=1000*dm,
                average_delta_E_meV=500*(dp+dm),pair_asymmetry_meV=1000*(dp-dm),
                force_plus_eV_A=fp,force_minus_eV_A=fm,force_pair_sum_eV_A=fp+fm,
                K_energy_eV_A2=ke,K_force_eV_A2=kf,
                energy_cm1=frequency(ke,mass),force_cm1=frequency(kf,mass))
        if all(prefix+suffix in pairs for suffix in ("_02","_04")):
            zero[prefix] = {}
            for label in ["energy","force"]:
                key = "K_"+label+"_eV_A2"
                k0 = (4*pairs[prefix+"_02"][key]-pairs[prefix+"_04"][key])/3
                zero[prefix][key] = k0
                zero[prefix][label+"_cm1"] = frequency(k0,mass)
    result = dict(**meta,omat_gamma=omat_comparison(mode),measurements=vals,missing=missing,pairs=pairs,extrapolated=zero,
        notes=["NM Gaussian 20 mRy, fixed ions and cell, same linear mode at each geometry.",
               "H displacement is signed maximum magnitude in angstrom. Projected force is -dE/dA.",
               "Each OMat24 result uses QE energies and forces at the symmetry-projected starting geometry.",
               "Negative cm1 denotes an imaginary harmonic estimate along this direction.",
               "Extrapolated curvatures use (4 K(0.02) - K(0.04))/3 before conversion to cm^-1."])
    (DIR/"soft.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps(dict(missing=missing,pairs=pairs,extrapolated=zero),indent=2))
    return result


if __name__ == "__main__":
    {"prepare":prepare, "collect":collect, "checkpoint":checkpoint}[sys.argv[1]]()
