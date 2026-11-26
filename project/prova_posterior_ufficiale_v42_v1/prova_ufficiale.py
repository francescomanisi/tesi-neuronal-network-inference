#!/usr/bin/env python3
"""Target Sara con v4.2 -> posterior ufficiale -> simulatore ufficiale -> tracce."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import signal
import sys
import time
import traceback

import numpy as np
import cohort_task
import feature_contract as fc
import json_safe
import observation
import run_lock
import task_pool

HERE = Path(__file__).resolve().parent


class TrialError(RuntimeError):
    pass


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for data in iter(lambda:handle.read(1024*1024),b""): digest.update(data)
    return digest.hexdigest()


def check(path, expected=None):
    path = Path(path).resolve(strict=True)
    observed = sha(path)
    if expected and observed != expected:
        raise TrialError("SHA256 diverso: "+str(path))
    return {"path":str(path), "sha256":observed, "bytes":path.stat().st_size}


def utc():
    return datetime.now(timezone.utc).isoformat()


def preflight(output, spec):
    checks = {}
    for name, value in spec["inputs"].items():
        checks[name] = check(value["path"], value["sha256"])
    for name, expected in spec["frozen_copied_sha256"].items():
        checks["frozen/"+name] = check(HERE/name, expected)
    for name, value in spec["raw_input_files"].items():
        checks[name] = check(value["path"], value["sha256"])
    # Non modificare automaticamente librerie o checkpoint per far passare il job.
    for name, expected in spec["author_module_sha256"].items():
        module = importlib.import_module(name)
        checks[name] = check(module.__file__, expected)
    import simulator_contract
    checks["native_clustered_contract"] = simulator_contract.check_installed()
    checks["versions"] = {name:importlib.metadata.version(name)
        for name in ("numpy","scipy","pandas","torch","sbi","brian2","matplotlib")}
    json_safe.write_json(Path(output)/"input_checks.json", checks)
    return checks


def prepare_target(output, spec):
    import mk1_backend
    folder = Path(output)/"target"
    folder.mkdir(exist_ok=True)
    t = spec["target"]
    trains, fs, duration, meta, info = observation.load_recording(Path(t["path"]))
    if t["start_s"]+t["duration_s"] > duration:
        raise TrialError("Registrazione piu corta della finestra congelata")
    backend = mk1_backend.Backend(spec["inputs"]["mk1_options"]["path"])
    segment = observation.segment_channels(trains, t["start_s"], t["duration_s"])
    record, trace = backend.extract(segment,fs,t["duration_s"])
    json_safe.write_json(folder/"target.json",record)
    np.savez_compressed(folder/"rate_trace.npz",**trace)
    # Spike della sola finestra per raster scientifici e verifica futura.
    np.savez_compressed(folder/"spikes_window.npz",**{
        "channel_%03d"%i:np.asarray(x,dtype=float) for i,x in enumerate(segment)})
    json_safe.write_json(folder/"source.json",{"target":t,"fs_hz":fs,
        "recording_duration_s":duration,"spike_import":info,"n_channels":len(trains)})
    problems=[]
    if record["state"] != "measured" or record["burst"]["anchored"] != t["reference_anchors"]:
        problems.append("stato o numero di ancore diverso dal riferimento")
    for name in spec["feature_order"]:
        value=(record.get("features") or {}).get(name)
        if value is None or not np.isfinite(float(value)) or not np.isclose(
                value,t["reference_features"][name],**spec["raw_stats_tolerance"]):
            problems.append("feature diversa: "+name)
    json_safe.write_json(folder/"reproduction.json",{"ok":not problems,"problems":problems})
    if problems:
        raise TrialError("Target originale non riprodotto: "+str(problems))


def native_analysis(folder):
    """Analisi installata degli autori sul raw nativo, senza proxyMEA o nuove soglie."""
    folder=Path(folder)
    spikes,duration,params,excluded=observation.parse_simulation_raw(folder/"simulation_raw.pickle")
    if excluded:
        json_safe.write_json(folder/"native_analysis.json",{"state":excluded,
            "reason":"raw escluso prima delle misure native","duration_s":duration})
        return
    from automind.utils import analysis_utils
    np.random.seed(20261013)
    frame, rates, burst = analysis_utils.compute_spike_burst_features(deepcopy(spikes),deepcopy(params))
    rate=np.asarray(rates["avgpop_rate"],dtype=float)
    t=np.asarray(rates["t_ds"],dtype=float)
    if t.shape!=rate.shape or not np.isfinite(rate).all():
        raise TrialError("Rate nativo non valido")
    anchors=np.asarray(burst["burst_times"],dtype=float)
    heights=np.asarray(burst["burst_heights"],dtype=float)
    np.savez_compressed(folder/"native_rate_trace.npz",t=t,rate=rate,
                        burst_times=anchors,burst_heights=heights)
    frame.to_csv(folder/"native_all_features.csv",index=False)
    features={name:(float(frame.iloc[0][name]) if len(frame) and name in frame
                   and np.isfinite(float(frame.iloc[0][name])) else None) for name in fc.FEATURES_4}
    json_safe.write_json(folder/"native_analysis.json",{"state":"computed",
        "analysis":"automind.utils.analysis_utils.compute_spike_burst_features (installed, unchanged)",
        "observation":"popolazione nativa MK1, nessun raggruppamentoMEA60",
        "feature_order":list(fc.FEATURES_4),"features":features,"detected":len(anchors),
        "frequency_per_min":len(anchors)*60/duration,"negative_rate_samples":int((rate<0).sum()),
        "duration_s":duration,"measurement_seed":20261013})


def worker(output, task):
    output=Path(output);spec=read(output/"code/PROTOCOLLO.json",read(HERE/"PROTOCOLLO.json"))
    plan=read(output/"plan.json",[])
    if task not in {x["task"] for x in plan}: raise TrialError("Task non pianificato")
    folder=output/"tasks"/task;identity=read(folder/"identity.json")
    params=spec["inputs"]["mk1_options"]["path"]
    prior_info=spec["inputs"]["prior"]
    state=cohort_task.run_task(folder,params,params,prior_info["path"],prior_info["sha256"],
        "new",None,folder/"cython_cache",keep_raw=True)
    if state not in cohort_task.DEFINITIVE_OUTCOMES:
        return cohort_task.exit_code_for_state(state)
    try:
        from automind.utils import data_utils
        import prior_guard
        prior,_,_=prior_guard.load_prior(prior_info["path"],prior_info["sha256"])
        expected=cohort_task.build_params(identity,pickle.loads(Path(params).read_bytes()),prior,data_utils)
        _,_,raw_params,_=observation.parse_simulation_raw(folder/"simulation_raw.pickle")
        saved=pickle.loads((folder/"params_input.pickle").read_bytes())
        report=cohort_task.identity_report(expected,saved,raw_params)
        json_safe.write_json(folder/"identity_report.json",report)
        if not report["ok"]:
            cohort_task.update_status(folder,state="reuse_mismatch",reason="Identita raw non verificata")
            return 3
        native_analysis(folder)
        json_safe.write_json(folder/"raw_provenance.json",{
            "raw":check(folder/"simulation_raw.pickle"),"input":check(folder/"params_input.pickle")})
        return 0
    except Exception:
        json_safe.write_json(folder/"native_error.json",{"traceback":traceback.format_exc()})
        cohort_task.update_status(folder,state="native_analysis_error",reason=traceback.format_exc())
        return 3


def plan_tasks(spec, frame=None):
    tasks=[]
    for draw in range(spec["sampling"]["simulated_rows"]):
        for replicate,pair in enumerate(spec["simulation_seed_pairs"]):
            item={"task":"circuito%02d_seme%d"%(draw+1,replicate+1),"sample_row":draw,
                "replicate":replicate,"random_seed":int(pair[0])+draw*100,
                "batch_seed":int(pair[1])+draw*100}
            if frame is not None:
                item["identity"]={"row_id":draw,"theta":frame.loc[draw,fc.THETA_NAMES].to_numpy(dtype=float).tolist(),
                    "random_seed":item["random_seed"],"batch_seed":item["batch_seed"],
                    "mode":"new","split":"exploratory_official_PPC"}
            tasks.append(item)
    if len(tasks)!=spec["n_simulations"]:raise TrialError("Piano diverso da8simulazioni")
    return tasks


def run_sampling(output,spec,deadline,stopped):
    folder=Path(output)/"sampling";folder.mkdir(exist_ok=True)
    result=task_pool.run_pool([("sampling",{})],lambda *a:[sys.executable,"-B","-u",
        HERE/"prova_ufficiale.py","--output",output,"--sample"],Path(output)/"pool_logs",
        workers=1,per_task_timeout=spec["sampling_timeout_s"],deadline=deadline,stop=stopped)
    json_safe.write_json(folder/"pool_result.json",result[0])
    if result[0]["state"]!="ok" or not (folder/"sampling_report.json").is_file():
        raise TrialError("Inferenza ufficiale non completata: vedere sampling/pool_result e log")


def execute(output,spec,deadline,stopped):
    preflight(output,spec)
    prepare_target(output,spec)
    if stopped():raise TrialError("Stop dopo la misura del target")
    run_sampling(output,spec,deadline,stopped)
    import pandas as pd
    frame=pd.read_csv(Path(output)/"sampling/samples_physical.csv")
    if len(frame)!=spec["sampling"]["num_samples"]:raise TrialError("Numero di campioni diverso da20")
    plan=plan_tasks(spec,frame)
    for item in plan:
        folder=Path(output)/"tasks"/item["task"];folder.mkdir(parents=True,exist_ok=True)
        json_safe.write_json(folder/"identity.json",item["identity"])
    json_safe.write_json(Path(output)/"plan.json",plan)
    def event(task,result):
        folder=Path(output)/"tasks"/task
        json_safe.write_json(folder/"pool_result.json",result)
        status=read(folder/"status.json",{})
        if result["state"]!="ok" or status.get("state") not in cohort_task.DEFINITIVE_OUTCOMES:
            if status.get("state") not in cohort_task.TECHNICAL_FAILURES+("native_analysis_error",):
                state={"timeout":"timeout_review_required","failed":"crash_review_required"}.get(
                    result["state"],"interrupted")
                cohort_task.update_status(folder,state=state,reason=result)
        print(task+": "+result["state"],flush=True)
    task_pool.run_pool([(x["task"],x) for x in plan],lambda name,item:[sys.executable,"-B","-u",
        HERE/"prova_ufficiale.py","--output",output,"--worker",name],Path(output)/"pool_logs",
        workers=min(spec["workers"],int(os.environ.get("SLURM_CPUS_PER_TASK",spec["workers"]))),
        per_task_timeout=spec["per_task_timeout_s"],deadline=deadline,stop=stopped,on_event=event)
    changed=[]
    for name,value in read(Path(output)/"input_checks.json").items():
        if isinstance(value,dict) and "path" in value and "sha256" in value:
            try:check(value["path"],value["sha256"])
            except Exception as exc:changed.append({"name":name,"error":str(exc)})
    json_safe.write_json(Path(output)/"inputs_unchanged.json",{"ok":not changed,"changed":changed})
    if changed:raise TrialError("Sorgenti o checkpoint modificati durante il job")
    states=[read(Path(output)/"tasks"/x["task"]/"status.json",{}).get("state") for x in plan]
    if any(state not in cohort_task.DEFINITIVE_OUTCOMES for state in states):
        raise TrialError("Simulazioni incomplete o guasti tecnici: nessuna esclusione dal censimento")
    return 0


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--sample",action="store_true")
    p.add_argument("--worker")
    args=p.parse_args(argv)
    spec=read(HERE/"PROTOCOLLO.json")
    if args.sample:
        import classic_inference
        classic_inference.run(args.output,spec)
        return 0
    if args.worker:
        if Path(args.worker).name!=args.worker:p.error("Task non valido")
        return worker(args.output,args.worker)
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    try:lock=run_lock.acquire(output,spec["name"])
    except run_lock.LockBusyError as exc:
        print(str(exc),file=sys.stderr);return 75
    started=time.time();rc=2;reason=None;stop={"requested":False,"signal":None}
    def handler(signum,frame):stop.update(requested=True,signal=signum)
    for s in {signal.SIGINT,signal.SIGTERM,getattr(signal,"SIGUSR1",signal.SIGTERM)}:
        signal.signal(s,handler)
    try:
        json_safe.write_json(output/"plan.json",plan_tasks(spec))
        json_safe.write_json(output/"run_status.json",{"state":"running","started_utc":utc()})
        deadline=started+spec["soft_walltime_s"]-spec["report_reserve_s"]
        if os.environ.get("SLURM_JOB_END_TIME"):
            deadline=min(deadline,float(os.environ["SLURM_JOB_END_TIME"])-spec["report_reserve_s"])
        rc=execute(output,spec,deadline,lambda:stop["requested"])
    except Exception:
        reason=traceback.format_exc();print(reason,file=sys.stderr,flush=True)
        rc=130 if stop["requested"] else 2
    finally:
        status={"state":"complete" if rc==0 else "failed_or_partial","exit_code":rc,
            "reason":reason,"stop":stop,"wall_seconds":time.time()-started,"finished_utc":utc(),
            "slurm_job_id":os.environ.get("SLURM_JOB_ID"),"retraining":False,
            "measurement_shift_validated":False}
        json_safe.write_json(output/"run_status.json",status)
        try:
            import report_ufficiale
            report_ufficiale.generate(output,spec)
            rc=int(read(output/"run_status.json",status).get("exit_code",rc))
        except Exception:
            rc=rc or 2;status.update(state="failed_or_partial",exit_code=rc,report_error=traceback.format_exc())
            json_safe.write_json(output/"run_status.json",status)
        try:
            import report_ufficiale
            report_ufficiale.archive(output)
        finally:run_lock.release(output,lock["token"])
    return rc


if __name__=="__main__":raise SystemExit(main())
