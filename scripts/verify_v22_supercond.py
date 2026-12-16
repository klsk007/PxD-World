"""Recompute both phonon arms from saved Cartesian tensors, then assemble summary.json."""
from pathlib import Path
import json

import numpy as np
from scipy.constants import atomic_mass, electron_volt, hbar

from v22_dense import digest, gaussian_fermi, project, WIDTHS, MODES
from verify_pxd_world_v22_paired import verify_weights, verify_density, verify_hydrides

ROOT = Path(__file__).resolve().parents[1]/"benchmarks/pxd_world_v22_supercond"
ARMS = ("ml", "dfpt")


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def reduced(row):
    return {key: row[key] for key in ("lambda_epc", "omega_log_K", "omega_2_meV",
            "tc_allen_dynes_K", "tc_mcmillan_K", "dos_per_spin_eV", "gamma_contribution",
            "nested_lambda")}


def spectral_weights(material, freq, coupling):
    """Sum complete degeneracies on the reference grid and exclude Γ translations."""
    energy = freq.ravel()[3:]
    values = np.asarray(coupling).ravel()[3:]/len(freq)
    target = 73.212642 if material == "mgb2" else 18.921776
    modes = abs(energy-target) < 1e-4
    assert modes.sum() == (2 if material == "mgb2" else 12)
    return dict(selected_energy_meV=target, selected_lambda=float(values[modes].sum()),
                lambda_below_40_meV=float(values[energy < 40].sum()))


def verify_case(material, version):
    meta = read(f"controls/{version}_{material}.json")
    full = read(f"{material}_dense_epc.json") if version == "v22" else None
    ref = read(f"phonons/{material}.json")
    cart = ROOT/f"{version}_{material}_cartesian.npz"
    assert meta["cartesian_sha256"] == digest(cart)
    assert meta["equilibrium_dft_runs"] == 1 and meta["displaced_dft_probes"] == 0
    assert meta["checkpoint_sha256"] == meta["density"]["checkpoint_sha256"]
    assert meta["density"]["decoder_parameters"] == 0
    assert meta["qmesh"] == ref["qe_direct_mesh"]
    assert meta["vertex_kmesh"] == [12]*3 and meta["kmesh"] == [24]*3
    assert meta["fold_max_error_eV_A"] < 1e-8 and meta["reciprocity_max_error_A_minus2"] < 1e-8
    optical = meta["optical"]
    assert optical["norm_max_error"] < 1e-7
    bands = ROOT/f"qe/{material}_bands24.npz"
    assert meta["bands24_sha256"] == digest(bands)
    with np.load(bands) as data:
        levels, _, dos = gaussian_fermi(data["energies_eV"], data["nelec"], WIDTHS)
    with np.load(cart) as matrices:
        tensor = dict(matrices)
    q = tensor["qpoints"]
    np.testing.assert_allclose(tensor["widths"], WIDTHS)
    np.testing.assert_allclose(tensor["levels"][:5], levels, atol=1e-9)
    np.testing.assert_allclose(tensor["dos"][:5], dos, atol=1e-9)
    np.testing.assert_allclose(q, np.array(list(np.ndindex(*meta["qmesh"])))/meta["qmesh"])
    reverse = np.ravel_multi_index(np.rint(-q*meta["qmesh"]).astype(int).T, meta["qmesh"], mode="wrap")
    assert np.max(abs(tensor["gram"][:, :, reverse]-tensor["gram"].conj())) < 1e-8
    assert np.linalg.eigvalsh(tensor["gram"]).min() > -1e-8
    if full is not None:
        for k in meta.keys()-{"optical", "density", "validation"}:
            assert full[k] == meta[k]
        np.testing.assert_allclose(q, full["qpoints"])
    qeref = read("qe/validation.json")[material]
    report = dict(supercell=meta["supercell"], checkpoint_sha256=meta["checkpoint_sha256"],
                  reciprocity_max_error_A_minus2=meta["reciprocity_max_error_A_minus2"],
                  fold_max_error_eV_A=meta["fold_max_error_eV_A"])
    for mode, gram in zip(MODES, tensor["gram"]):
        gap = optical[mode]["total_gap_meV"]
        ref_gap = qeref["mean_gap_meV"]
        report[mode] = data = dict(gap_meV=gap, signed_gap_error_percent=100*(gap/ref_gap-1),
                                   local_gap_meV=optical[mode]["local_gap_meV"])
        if "validation" in meta:
            data["vasp"] = meta["validation"][mode]
            qc = read("qe/response_v21_v22.json")[material]["models"][version][mode]
            np.testing.assert_allclose(qc["total_gap_meV"], gap, rtol=0, atol=1e-4)
            data["qe_valence_drho_relative_L2"] = qc["valence_drho_relative_L2"]
            data["qe_deformation_drho_relative_L2"] = qc["deformation_drho_relative_L2"]
        for arm in ARMS:
            phonons = ROOT/f"phonons/{material}_{arm}.npz"
            assert digest(phonons) == meta["phonon_sha256"][arm]
            with np.load(phonons) as archive:
                modes = dict(archive)
            np.testing.assert_allclose(q, modes["qpoints"])
            result = project(gram[:5], tensor["joint"][:5], modes, dos)
            direct = project(gram[5:], tensor["joint"][5:], modes, tensor["dos"][5:])
            assert result["omitted_nontranslations"] == 0
            row = result["results"][3]
            # Independent SI conversion and polarization contraction for 20 mRy.
            freq = modes["energies_meV"]
            u = modes["eigenvectors"].reshape(*freq.shape, freq.shape[1])
            u = u/np.sqrt(modes["masses"].repeat(3))
            raw = np.einsum("qni,qij,qnj->qn", u.conj(), gram[3], u).real
            modes_lambda = raw*hbar**2*1e26/(atomic_mass*electron_volt*dos[3])
            modes_lambda[0, :3] = 0.
            modes_lambda.ravel()[3:] /= freq.ravel()[3:]**2
            np.testing.assert_allclose(modes_lambda, row["lambda_qnu"], atol=1e-10, rtol=1e-9)
            if full is not None:
                stored = full[mode][arm]
                np.testing.assert_allclose(stored["frequencies_meV"], freq)
                assert stored["included_qnu"] == result["included_qnu"]
                for i, check in enumerate(result["results"]):
                    for k, val in check.items():
                        if k != "nested_lambda":
                            np.testing.assert_allclose(stored["results"][i][k], val, atol=1e-10)
                    for k in ("lambda_epc", "omega_log_K", "tc_allen_dynes_K"):
                        np.testing.assert_allclose(stored["direct_12"][i][k], direct["results"][i][k])
            data[arm] = reduced(row)
            data[arm]["direct_k12"] = reduced(direct["results"][3])
            data[arm]["lambda_below_40_meV"] = float(modes_lambda[freq < 40].sum()/len(q))
            if arm == "dfpt":
                data[arm].update(spectral_weights(material, freq, modes_lambda))
            data[arm]["lambda_vs_reference_percent"] = 100*(row["lambda_epc"]/ref["reference"]["lambda"]-1)
            data[arm]["tc_minus_reference_K"] = row["tc_allen_dynes_K"]-ref["reference"]["Tc_ad_K"]
        print(material, version, mode, *(round(data[k]["lambda_epc"], 6) for k in ARMS))
    return report


def main():
    train, checks = verify_weights(ROOT)
    for suite in ("bench500", "pert100"):
        checks[suite] = verify_density(ROOT, train, suite)
        records = read(suite+".json")["cases"]
        key = "erho_pct" if suite == "bench500" else "pert100_erho_pct"
        values = np.array([[row["pert"][m][key] for m in MODES] for row in records])
        checks[suite]["scf_density_wins"] = int(np.sum(values[:, 0] < values[:, 1]))
        checks[suite]["n_materials"] = len(records)
        checks[suite]["mean_scf_below_045_percent"] = bool(values[:, 0].mean() < .45)
        if suite == "bench500":
            redist = np.array([[row[m]["redistribution_Ne_pct"] for m in MODES] for row in records])
            checks[suite]["scf_redistribution_wins"] = int(np.sum(redist[:, 0] < redist[:, 1]))
    checks["hydride_validation"] = verify_hydrides(ROOT, train)
    checks.update(decoder_parameters=train["decoder_parameters"], trainable_scf=train["trainable_scf"],
                  n_training_pairs=train["n_train_pairs"], trial_weight=train["trial_weight"],
                  n_epochs=train["epochs"], elapsed_seconds=train["elapsed_seconds"])
    results = dict(training=checks, mu_star=.1, sigma_mRy=20, tc="Allen-Dynes f1 f2",
                   primary_supercell=[2]*3, vertex_kmesh=[12]*3, integration_kmesh=[24]*3,
                   electronic_basis="Scalar PseudoDojo PBE NC, one equilibrium pw.x SCF per material",
                   displaced_dft_probes_per_material=0, independent_displaced_qe_validation_runs_per_material=2,
                   ml_forces="Frozen OMat24", reference="Route A PAW DFPT direct_full")
    for material in ("mgb2", "h3s"):
        ref = read(f"phonons/{material}.json")
        results[material] = info = {k: ref[k] for k in (
            "qe_direct_mesh", "qe_matdyn_mesh", "matdyn_nq_irreducible", "matdyn_imaginary_modes",
            "matdyn_min_cm1", "raw_gamma_meV", "direct_min_excluding_translations_meV", "largest_direct_mode")}
        info["ml"] = ref["ml"]
        info["dfpt_reference"] = ref["reference"]
        with np.load(ROOT/f"phonons/{material}_reference.npz") as direct, \
                np.load(ROOT/f"phonons/{material}_dfpt.npz") as modes:
            assert abs(direct["sigma_Ry"][3]-.020) < 1e-12
            printed = direct["lambda_qnu"][3]
            np.testing.assert_allclose(printed.ravel()[3:].sum()/len(printed), ref["reference"]["lambda"])
            info["dfpt_reference"].update(spectral_weights(material, modes["energies_meV"], printed))
        info["pressure_GPa"] = dict(qe_paw=ref["pressure_GPa"], qe_nc=read(
            "qe/validation.json")[material]["frames"]["eq"]["pressure_GPa"])
        if material == "h3s":
            info.update(cubic_a_A=2.98, pressure_label="201–205 GPa")
            info["pressure_GPa"]["vasp"] = 201.23
        info["qe_reference_gap_meV"] = read("qe/validation.json")[material]["mean_gap_meV"]
        for version in ("v21", "v21_large", "v22", "v22_large"):
            info[version] = row = verify_case(material, version)
            assert row["checkpoint_sha256"] == train[
                "checkpoint_sha256" if version.startswith("v22") else "base_sha256"]
        for mode in MODES:
            for arm in ARMS:
                small = info["v22"][mode][arm]["lambda_epc"]
                large = info["v22_large"][mode][arm]["lambda_epc"]
                info["v22"][mode][arm]["larger_supercell_shift_percent"] = 100*(large/small-1)
        scf, trial = (info["v22"][m] for m in MODES)
        info["checks"] = dict(
            gap_below_3_percent=abs(scf["signed_gap_error_percent"]) < 3,
            scf_smaller_gap_error=abs(scf["signed_gap_error_percent"]) < abs(trial["signed_gap_error_percent"]),
            scf_smaller_qe_drho_error=scf["qe_valence_drho_relative_L2"] < trial["qe_valence_drho_relative_L2"],
            scf_smaller_vasp_drho_error=scf["vasp"]["optical_drho_relative_L2"] <
            trial["vasp"]["optical_drho_relative_L2"])
    (ROOT/"summary.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Verified checkpoint, blind metrics, optical controls and both dense phonon projections.")


if __name__ == "__main__":
    main()

