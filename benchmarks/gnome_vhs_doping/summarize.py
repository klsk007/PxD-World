"""Aggregate the original JSON records and stop on missing data or inconsistent gates."""
from pathlib import Path
import json, re
from shutil import copyfile
import numpy as np
import spglib
from ase.io import read
from make_inputs import digest, parents
from qe_verify import verify

ROOT=Path(__file__).resolve().parent
REMOTE="/public/home/xin.chen/running/PxD_EPC/gnome_vhs_doping"
TC="tc_allen_dynes_K"
WIDTHS=[15,20,25]

def load(p):
    return Path(p).read_text(encoding="utf8")

def get(p):
    return json.loads(load(p))

def export(p,data):
    Path(p).write_bytes((json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())

def jobs(stage):
    raw=load(f"submissions_{stage}.log")
    return dict(re.findall(r"^(?:Submit run )?([a-zA-Z][a-zA-Z0-9]*)\s*\nJob <([0-9]+)>", raw, re.M))

def record(base,tag):
    p=Path(base)/tag/"result.json"
    return dict(**get(p),log=p.as_posix(),log_sha256=digest(p))

def geometry(name,item):
    p=Path("gpu")/name
    out=record("gpu",name)
    assert out["script_sha256"]==digest(Path("screen.py"))
    assert out["input_sha256"]==item["input_sha256"]==digest(Path("cifs")/(name+".cif"))
    assert out["converged"] and out["fmax_eV_A"]<.008 and out["filter_fmax_eV_A"]<.008
    assert out["target_pressure_GPa"]==0 and out["dft_calls"]==0
    for key,h in out["files_sha256"].items():
        assert digest(p/key)==h
    a=read(p/"relaxed.traj")
    assert len(a)==9*item["formula_units"] and a.get_chemical_symbols()==read(Path("cifs")/(name+".cif")).get_chemical_symbols()
    if len(a)==18:
        assert min(out["supercell_lengths_A"])>=9
    else:
        assert out["repeats"]==[2,2,2]
    out["relaxed_spacegroup_0p01A"]=spglib.get_spacegroup((a.cell,a.get_scaled_positions(),a.numbers),symprec=.01)
    out["job_id"]=jobs("A")[name]
    out["cell_A"]=a.cell.array.tolist()
    out["relative_positions"]=a.get_scaled_positions().tolist()
    out["symbols"]=a.get_chemical_symbols()
    return out

def check_fine(name,path,folder):
    row=get(path)["candidates"][name]
    assert get(path)["script_sha256"]==digest(Path("check_q.py"))
    assert row["signs_verified"] and row["stability_max_error_meV"]<1e-5
    for f,h in row["files_sha256"].items():
        assert digest(Path(folder)/name/f)==h
    return row

def rigid_records():
    results={}
    for base,tag in parents.items():
        name=base+"ZrH6Ru"
        orig=record("parents",tag)
        tgt=get("parents/reference.json")[name]
        assert tgt["parent_result_sha256"]==orig["log_sha256"]
        assert orig["spectra_sha256"]==digest(Path("parents")/tag/"spectra.json")
        orig["spectra_file"]=f"parents/{tag}/spectra.json"
        rigid=record("rigid",tag)
        for f in ("curves.json","grams.npz","moments.npz","spectra.npz"):
            assert rigid[Path(f).stem+"_sha256"]==digest(Path("rigid")/tag/f)
        assert rigid["status"]=="complete" and rigid["new_dft_runs"]==0
        assert len(rigid["rows"])==33
        for j,w in enumerate(WIDTHS):
            selected=[r for r in rigid["rows"] if r["sigma_mRy"]==w]
            np.testing.assert_allclose([r["delta_ne"] for r in selected],np.arange(11)/10)
            assert np.diff([r["gaussian_fermi_eV"] for r in selected]).min()>0
            np.testing.assert_allclose(tgt["gaussian_charge"][j]["delta_ne_0p48_from_own_neutral"],
                                       rigid["target_0p48"][j]["delta_ne"],atol=1e-10)
            peak=rigid["optimum_continuous"][j]
            assert peak[TC]+1e-7>=max(r[TC] for r in selected)
            assert abs(selected[0][TC]-orig["results"][j][TC])<.005
        logs=list(Path("rigid/logs").glob(f"vh{base}.*.out"))
        assert len(logs)==1
        rigid["job_id"]=logs[0].name.split(".")[1]
        rigid["independent_check"]=get("rigid/verification.json")[tag]
        rigid["vertex_audit"]=get("rigid/transition_audit.json")[tag]
        rigid["vertices_directory"]=get("rigid/vertices.json")[tag]["directory"]
        assert get("rigid/vertices.json")[tag]["aggregate_sha256"]==rigid["vertex_hashes_sha256"]
        rigid["curves_file"]=f"rigid/{tag}/curves.json"
        rigid["spectra_file"]=f"rigid/{tag}/spectra.npz"
        assert rigid["independent_check"]["result_sha256"]==rigid["log_sha256"]
        results[name]=dict(parent=orig,reference_DOS=tgt,rigid=rigid)
    return results

def analyze(name,item,spin,refs):
    a=geometry(name,item)
    qa=check_fine(name,"q_check.json","gpu")
    alternate=qb=None
    if item["formula_units"]==2:
        alternate=record("ifc_222",name)
        alternate["job_id"]=jobs("F")[name]
        assert alternate["structure_sha256"]==a["files_sha256"]["relaxed.traj"]
        assert alternate["script_sha256"] in [digest(Path(f)) for f in ("longer_ifc.py","longer_ifc_parallel.py")]
        assert alternate["screen_sha256"]==a["script_sha256"]
        qb=check_fine(name,"q_check_222.json","ifc_222")
    worst=qb if qb is not None else qa
    low=worst["meshes"]["12x12x12"]
    stable=low["dynamically_stable"]
    cif=None
    if stable:
        dest=Path("doped_cifs")/(name+".cif")
        copyfile(Path("gpu")/name/"relaxed.cif",dest)
        assert digest(dest)==a["files_sha256"]["relaxed.cif"]
        cif=dest.as_posix()
    b=c=compare=None
    reasons=[]
    if not stable:
        reasons.append("phonons")
    if (Path("qe")/name/"result.json").is_file():
        verify(ROOT,name)
        b=record("qe",name)
        assert b["converged"] and b["spin"]["converged"] and b["input"]["structure_sha256"]==a["files_sha256"]["relaxed.traj"]
        assert b["input"]["script_sha256"] in [digest(Path(f)) for f in ("qe_scf.py","qe_scf_initial.py")]
        assert b["fu_per_cell"]==item["formula_units"]
        b["spin_resolved"]=spin[name]
        assert b["spin"]["xml_sha256"]==spin[name]["xml_sha256"]
        if not b["metallic"]:
            reasons.append("not metallic")
        if b["spin"]["classification"] not in ("nonmagnetic","weak"):
            reasons.append("magnetism")
        b["bands_file"]=f"qe/{name}/bands.npz"
        assert b["job_id"]==jobs("B")[name]
    else:
        assert not stable and not a["dynamically_stable"]
    if not reasons:
        c=record("dense",name)
        c["job_id"]=jobs("C")[name]
        c["spectra_file"]=f"dense/{name}/spectra.json"
        for key in ("spectra","density","cartesian"):
            ext=".npz" if key=="cartesian" else ".json"
            assert digest(Path("dense")/name/(key+ext))==c[key+"_sha256"]
        selected=record("selected",name) if qb is not None else a
        assert c["qe_audit_sha256"]==b["log_sha256"] and c["phonon_audit_sha256"]==selected["log_sha256"]
        assert c["modes_sha256"]==selected["files_sha256"]["dense_modes.npz"]
        assert c["script_sha256"]==digest(Path("dense_epc.py"))
        assert c["checkpoint_sha256"]==a["checkpoint_sha256"]
        assert c["displaced_dft_probes"]==c["dfpt_runs"]==c["wannier90_runs"]==0
        compare={}
        for parent,entry in refs.items():
            compare[parent]=[u[TC]-v[TC] for u,v in zip(c["results"],entry["parent"]["results"],strict=True)]
        compare["matched_rigid"]=[u[TC]-v[TC] for u,v in zip(c["results"],[r for r in refs[item["parent"]]["rigid"]["rows"] if r["delta_ne"]==item["nominal_e_per_fu"]],strict=True)]
    return dict(**item,relaxation_and_phonons=a,sampling_check=qa,larger_ifc=alternate,larger_ifc_check=qb,
                limiting_mesh=low,limiting_repeats=alternate["repetitions"] if worst is qb else a["repeats"],
                dynamically_stable=stable,relaxed_cif=cif,
                primary_phonon_screen="12x12x12 q, 2x2x2 force constants",
                short_cell_sign_change=bool(qb and qa["meshes"]["12x12x12"]["dynamically_stable"]!=stable),
                initial_vs_final_classification_differs=bool(a["dynamically_stable"]!=stable),qe=b,epc_exclusions=reasons,dense_epc=c,delta_Tc_K=compare)


def qe_archive(spin):
    path=Path("qe_save.sha256")
    h=digest(path)
    log,=Path("logs").glob("vhsha.*.out")
    assert h+"  qe_save.sha256" in load(log)
    files={line.split("  ")[1]:line.split("  ")[0] for line in load(path).splitlines()}
    count=0
    for name in spin:
        b=get(f"qe/{name}/result.json")
        root=f"qe/{name}/out/"
        save=root+"eq.save/"
        for f in ("data-file-schema.xml","atomic_proj.xml","charge-density.hdf5"):
            assert files[save+f]==b["sha256"][f]
        assert files[root+"fm.save/data-file-schema.xml"]==b["spin"]["xml_sha256"]
        for el,meta in b["input"]["pseudo"].items():
            assert files[save+el+".upf"]==meta["sha256"]==digest(Path("pseudo")/(el+".upf"))
        n=int(np.prod(b["input"]["k_mesh"]))
        assert all(save+f"wfc{i}.hdf5" in files for i in range(1,n+1))
        count+=n
    return dict(manifest=path.name,sha256=h,save_files=len(files),nm_wavefunction_files=count,job_id=log.name.split(".")[1])

def main():
    refs=rigid_records()
    manifest=get("manifest.json")
    spin=get("spin_analysis.json")
    Path("doped_cifs").mkdir(exist_ok=True)
    rows={name:analyze(name,item,spin,refs) for name,item in manifest.items()}
    assert len(rows)==8
    passed=[name for name,r in rows.items() if r["dense_epc"]]
    stable=[name for name,r in rows.items() if r["dynamically_stable"]]
    assert set(stable)=={p.stem for p in Path("doped_cifs").glob("*.cif")}
    budgets=dict(relaxation_dft=0,phonon_dft=0,rigid_new_dft=0,nonmagnetic_pw_scf=len(spin),
                 spin_pw_scf=len(spin),projwfc=len(spin),nscf=0,dfpt=0,wannier90=0,displaced_pw=0)
    counts=dict(ordered=len(rows),stable=len(stable),audited=len(spin),epc=len(passed),
                stable_magnetic=sum(r["dynamically_stable"] and "magnetism" in r["epc_exclusions"] for r in rows.values()))
    best=[]
    for j,w in enumerate(WIDTHS):
        rigid_best=max(refs,key=lambda n:refs[n]["rigid"]["optimum_continuous"][j][TC])
        lead=max(passed,key=lambda n:rows[n]["dense_epc"]["results"][j][TC]) if passed else None
        best.append(dict(sigma_mRy=w,rigid_parent=rigid_best,rigid=refs[rigid_best]["rigid"]["optimum_continuous"][j],
                         ordered=lead, ordered_Tc_K=rows[lead]["dense_epc"]["results"][j][TC] if lead else None,
                         delta_ordered_vs_Li_K=rows[lead]["delta_Tc_K"]["LiZrH6Ru"][j] if lead else None))
    data=dict(title="Electron doping of LiZrH6Ru and NaZrH6Ru at 0 GPa",remote_root=REMOTE,
              method=dict(checkpoint="checkpoints/PxD-World-v22-Paired-SADL.pt",
                  checkpoint_sha256=digest(Path("../../checkpoints/PxD-World-v22-Paired-SADL.pt")),
                  engine="src/pxd_epc/realspace_epc.py",widths_mRy=WIDTHS,reference_mRy=20,mu_star=.10,
                  target_pressure_GPa=0,threshold_meV=-.5,
                  stability="Use 2x2x2 IFCs for all cells and 12x12x12 interpolation, with the 6x6x6 and smaller-cell checks retained.",
                  spin="Absolute moment <0.01 nonmagnetic, <0.10 weak, otherwise excluded (mu_B/f.u.). Compare energy signs separately.",
                  units="Energies in eV unless indicated, spin-summed DOS per eV per 9-atom f.u. for N_EF, EPC dos_per_spin_eV per simulation cell.",
                  dose="Nominal added electrons per 9-site parent f.u., no imposed background charge in ordered cells.",
                  uncertainty="Finite k/q sampling and widths are sensitivity tests. No experimental or thermodynamic stability claim."),
              raw_data=get("raw_archive.json"),qe_archive=qe_archive(spin),dos_features=get("dos_features.json"),ifc_sensitivity=get("ifc_sensitivity.json"),spectral_checks=get("spectral_checks.json"),counts=counts,calculations=budgets,leaders=best,parents=refs,ordered=rows,
              artifacts_sha256={p.as_posix():digest(p) for p in sorted(Path(".").rglob("*"))
                  if p.is_file() and p.suffix in (".json",".npz",".cif",".traj",".upf",".py",".sh",".xml",".in",".out",".log")
                  and p.name!="summary.json" and not set(p.parts) & {"__pycache__","raw_cache","vertices"}})
    export("summary.json",data)
    print(counts,[(r["sigma_mRy"],r["ordered"],r["ordered_Tc_K"]) for r in best])

if __name__=="__main__":
    main()
