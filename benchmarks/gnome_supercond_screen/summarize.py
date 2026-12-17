"""Rebuild summary and CSV strictly from verified files in the benchmark root."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from rank import rank


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def records(folder):
    return {p.parent.name:load(p) for p in sorted(Path(folder).glob("*/result.json"))}


def timing(rows, kind):
    if not rows:
        return {}
    start = [datetime.fromisoformat(r["started_utc" if kind=="dense" else "start_utc"]) for r in rows]
    duration = [r["timings_s"]["total"] if kind=="dense" else
                r["elapsed_s"] if kind=="gpu" else r["mpi_wall_s"] for r in rows]
    end = [t+timedelta(seconds=d) for t,d in zip(start,duration)]
    return dict(first_start_utc=min(start).isoformat(), last_finish_utc=max(end).isoformat(),
                span_s=(max(end)-min(start)).total_seconds(), summed_material_s=sum(duration))


def correlations(rows, qe, dense):
    data = {}
    for s in (15,20,25):
        samples = []
        for row in rows:
            uid = row["id"]
            if uid not in dense:
                continue
            calc, = [e for e in dense[uid]["results"] if e["sigma_mRy"]==s]
            dos, = [e for e in qe[uid]["dos"] if e["sigma_mRy"]==s]
            n = dos["dos_both_spins_eV"]
            np.testing.assert_allclose(n, 2*calc["dos_per_spin_eV"], rtol=1e-6)
            samples.append(dict(id=uid, formula=row["formula"], dos=n,
                                fast_x_DOS=row["fast_score"]*n, raw_x_DOS=row["raw_score"]*n,
                                ratio_x_DOS=row["softening_optical"]*n, fast=row["fast_score"],
                                lambda_epc=calc["lambda_epc"], tc_K=calc["tc_allen_dynes_K"]))
        stats = {}
        for key in ("fast_x_DOS","raw_x_DOS","ratio_x_DOS","fast"):
            stats[key]={}
            for target in ("lambda_epc","tc_K"):
                x,y = ([pt[k] for pt in samples] for k in (key,target))
                stats[key][target]=float(spearmanr(x,y).statistic) if len(x)>=3 and np.ptp(x) and np.ptp(y) else None
        loo={}
        for target in ("lambda_epc","tc_K"):
            rho=[]
            for removed in samples:
                subset=[pt for pt in samples if pt is not removed]
                x,y=([pt[k] for pt in subset] for k in ("fast_x_DOS",target))
                if len(x)>=3 and np.ptp(x) and np.ptp(y):
                    rho.append(float(spearmanr(x,y).statistic))
            loo[target]=[min(rho),max(rho)] if rho else None
        data[str(s)]=dict(n=len(samples), spearman=stats, leave_one_out_range=loo, samples=samples)
    return data


def main():
    m = load("manifest.json")
    meta = {r["id"]:r for r in m["selected"]}
    g, q, d = (records(f) for f in ("gpu","qe","dense"))
    assert set(g)==set(meta) and set(r["status"] for r in g.values()) <= {"stable","unstable","unconverged"}
    assert all(r["dft_calls"]==r["decoder_parameters"]==0 for r in g.values())
    rows = rank(m,g)
    assert rows==load("ranking.json")
    ids = [r["id"] for r in rows[:12]]
    assert set(ids)==set(q)=={p.parent.name for p in Path('qe').glob("*/scf.out")}
    assert all(r["converged"] and r["equilibrium_scf_runs"]==1 for r in q.values())
    metals = [i for i in ids if q[i]["metallic"]]
    assert set(d)==set(metals[:8])
    Path("top_cifs").mkdir(exist_ok=True)
    for i,r in d.items():
        assert r["displaced_dft_probes"]==r["wannier90_runs"]==r["dfpt_runs"]==r["decoder_parameters"]==0
        assert r["qe_xml_sha256"]==q[i]["sha256"]["data-file-schema.xml"]
        assert r["checkpoint_sha256"]==g[i]["checkpoint_sha256"]
        assert [x["sigma_mRy"] for x in r["results"]]==[15,20,25]
        assert r["mu_star"]==.10 and r["status"]=="complete"
        assert r["upf_sha256"]=={s:v["sha256"] for s,v in q[i]["input"]["pseudo"].items()}
        name = f"top_cifs/{meta[i]['formula']}_{i}.cif"
        shutil.copyfile(f"gpu/{i}/relaxed.cif",name)
        assert digest(name)==g[i]["files_sha256"]["relaxed.cif"]
        r.update(relaxed_cif=name, spectra_file=f"dense/{i}/spectra.json")
    grouped = Counter(r["status"] for r in g.values())
    counts = dict(m["counts"], gpu_screened=len(g), relaxed=sum(r["converged"] for r in g.values()),
                  unconverged=grouped["unconverged"], commensurate_stable=sum(r.get("commensurate_stable",False) for r in g.values()),
                  unstable=grouped["unstable"], dynamically_stable=len(rows), fast_ranked=len(rows),
                  equilibrium_scf=len(q), scf_converged=sum(r["converged"] for r in q.values()),
                  gapped=sum(r["band_gap_eV"]>0 for r in q.values()),
                  unresolved=sum(r["classification"]=="no_resolved_crossing" for r in q.values()),
                  metallic=len(metals), dense_evaluated=len(d))
    counts.update(commensurate_unstable=counts["relaxed"]-counts["commensurate_stable"],
                  additional_interpolation_rejections=counts["commensurate_stable"]-len(rows),
                  model_force_displacements=sum(r["n_displacements"] for r in g.values()),
                  dense_model_evaluations=sum(r["model_evaluations"] for r in d.values()))
    assert counts["relaxed"] == counts["dynamically_stable"]+counts["unstable"]
    for threshold in (10,30):
        counts[f"tc_gt_{threshold}K_20mRy"] = sum(r["results"][1]["tc_allen_dynes_K"]>threshold for r in d.values())
        counts[f"tc_gt_{threshold}K_all_widths"] = sum(min(z["tc_allen_dynes_K"] for z in r["results"])>threshold for r in d.values())
    stats=correlations(rows,q,d)
    flat=[]
    for row in rows:
        i=row["id"]
        c = dict(rank=row["rank"], id=i, formula=row["formula"])
        for k in ("nsites","sg","symbol","system","decomp_eV_atom","all_hull_eV_atom","light_fraction"):
            c[k]=meta[i][k]
        c.update(row)
        for k in ("fmax_eV_A","pressure_GPa","min_nontranslation_meV","commensurate_min_meV","elapsed_s"):
            c[k]=g[i][k]
        c.update(qe_status=q[i]["classification"] if i in q else "not_evaluated",
                 dense_evaluated=i in d)
        for k in ("band_gap_eV","N_EF_states_eV_cell","pressure_GPa","fmax_eV_A"):
            c["qe_"+k]=q.get(i,{}).get(k)
        for j,s in enumerate((15,20,25)):
            c[f"N_EF_both_spins_{s}mRy"]=q[i]["dos"][j]["dos_both_spins_eV"] if i in q else None
            for k in ("lambda_epc","omega_log_K","tc_allen_dynes_K"):
                c[f"{k}_{s}mRy"]=d[i]["results"][j][k] if i in d else None
        flat.append(c)
    with open("candidates_ranked.csv","w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    # Material spans exclude queue and process startup overhead.
    clocks = {k:timing(list(t.values()),k) for k,t in zip(("gpu","qe","dense"),(g,q,d))}
    jobs = {}
    completed_gpu={}
    for log in [*Path("logs").glob("*.out"),*Path("qe").glob("*/3*.out")]:
        body = log.read_text(errors="replace")
        for uid,duration in re.findall(r"^done (\w+) \w+ \S+ (\S+)",body,re.M):
            completed_gpu[uid,float(duration)]=log.stem.split(".")[-1]
        st = re.search(r"Started at ([-\d]+ [:\d]+)",body)
        en = re.search(r"Results reported at ([-\d]+ [:\d]+)",body)
        if st and en:
            jobs[log.stem.split(".")[-1]]=dict(file=log.as_posix(),started_cst=st[1],reported_cst=en[1],
                elapsed_s=(datetime.fromisoformat(en[1])-datetime.fromisoformat(st[1])).total_seconds(),
                success="Successfully completed." in body)
    for uid,r in g.items():
        r["job_id_from_log"]=completed_gpu.pop((uid,r["elapsed_s"]))
    repeats=[]
    for p in Path("balance").glob("*/*/result.json"):
        r=load(p)
        uid=r["id"]
        primary=g[uid]
        assert primary["input_sha256"]==r["input_sha256"] and primary["status"]==r["status"]
        repeats.append(dict(id=uid,result=p.as_posix(),sha256=digest(p),
                            job_id=completed_gpu.pop((uid,r["elapsed_s"])),elapsed_s=r["elapsed_s"],
                            score=r["score"],score_relative_change=r["score"]/primary["score"]-1,
                            threshold_class_agrees=r["status"]==primary["status"]))
    assert not completed_gpu
    clocks["extra_gpu_material_s"]=sum(r["elapsed_s"] for r in repeats)
    checks = {p.as_posix():digest(p) for p in [*Path(".").glob("*.py"),*Path(".").glob("*.sh"),
              Path("qe_save.sha256"),Path("downloads.json"),Path("qe_archive.json"),
              Path("manifest.json"),Path("pseudo.json"),Path("ranking.json"),Path("candidates_ranked.csv"),
              *Path("gpu").glob("*/result.json"),*Path("qe").glob("*/result.json"),*Path("dense").glob("*/result.json")]}
    audit = dict(max_relaxed_force_eV_A=max(r["fmax_eV_A"] for r in g.values()),
                 max_abs_relaxed_pressure_GPa=max(abs(r["pressure_GPa"]) for r in g.values()),
                 min_accepted_nontranslation_meV=min(r["min_nontranslation_meV"] for r in g.values() if r["dynamically_stable"]),
                 max_abs_metal_QE_pressure_GPa=max(abs(q[i]["pressure_GPa"]) for i in metals),
                 max_metal_QE_force_eV_A=max(q[i]["fmax_eV_A"] for i in metals),
                 commensurate_max_defect_meV=max(r["commensurate_max_error_meV"] for r in g.values()),
                 max_pcg_relative_residual=max(r["softening_diagnostics"]["max_pcg_relative_residual"] for r in g.values() if r["status"]=="stable"),
                 max_fold_error_eV_A=max(r["fold_max_error_eV_A"] for r in d.values()),
                 max_reciprocity_error_A_minus2=max(r["reciprocity_max_error_A_minus2"] for r in d.values()),
                 upper_band_window=[i for i,r in d.items() if r["highest_band_in_window"]],
                 omitted_nontranslations=sum(r["omitted_nontranslations"] for r in d.values()),
                 species_files=len(load("pseudo.json")),system_counts=Counter(r["system"] for r in meta.values()),
                 catalog_gaps_missing=sum(r["catalog_gap_eV"] is None for r in meta.values()),
                 decomp_positive_selected=sum(r["decomp_eV_atom"]>0 for r in meta.values()),
                 max_all_hull_eV_atom=max(r["all_hull_eV_atom"] for r in meta.values()),
                 metal_gap_penalties=sum(row["gap_weight"]<1 for row in rows if row["id"] in metals))
    archive=load("qe_archive.json")
    assert archive["sha256"]==digest("qe_save.sha256") and set(archive["verified"])==set(q)
    for i in q:
        assert q[i]["sha256"]["data-file-schema.xml"] == digest(f"qe/{i}/out/eq.save/data-file-schema.xml")
    clocks["pipeline_span_s"]=(datetime.fromisoformat(clocks["dense"]["last_finish_utc"])-
                               datetime.fromisoformat(clocks["gpu"]["first_start_utc"])).total_seconds()
    data = dict(counts=counts,audit=audit,extra_gpu_evaluations=repeats,qe_archive=archive,download=load("downloads.json"),
                target_pressure_GPa=0, fast_score="positive Gamma optical mean ratio * geometric mean energy (meV) * gap_weight",
                gap_weight="1 for absent or <=0.2 eV GNoME gap, else (0.2 eV / gap)^2",
                dos_units="states/eV/simulated cell, both spins for N(EF); Gaussian charge neutrality at each width",
                main_sigma_mRy=20, budget=dict(equilibrium_pw_scf=len(q),displaced_dft_probes=0,
                nscf=0,dfpt=0,wannier90=0,stage2_dft=0),source=m["sources"],
                metadata=meta,upfs=load("pseudo.json"),gpu=g,ranked=rows,qe=q,dense=d,
                metallic_rank_order=metals,correlations_by_mRy=stats,
                timings=dict(prepare_s=m["preparation_seconds"],material_spans=clocks,scheduler_jobs=jobs),
                sha256=checks)
    Path("summary.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(counts))
    print(json.dumps(clocks))
    print(json.dumps(stats["20"]["spearman"]))


if __name__=="__main__":
    main()
