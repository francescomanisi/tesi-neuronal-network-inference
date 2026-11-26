#!/usr/bin/env python3
"""Due raw originali e sei repliche: nessun fitting, nessuna selezione aggiuntiva."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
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


class ContractError(ValueError):
    pass


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def checked(path, expected=None):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ContractError("File assente: " + str(path))
    observed = sha(path)
    if expected and observed != expected:
        raise ContractError("SHA256 diverso: " + str(path))
    return {"path": str(path), "sha256": observed, "bytes": path.stat().st_size}


def compare_reference(analysis, identity, circuit, spec):
    problems = []
    if not identity.get("ok"):
        problems.append("identita fisica/semi non verificata")
    if analysis.get("state") != "analyzed":
        problems.append("stato originale diverso da analyzed")
    if analysis.get("feature_order") != spec["feature_order"]:
        problems.append("ordine delle quattro feature diverso")
    if (analysis.get("burst") or {}).get("anchored") != circuit["reference_anchors"]:
        problems.append("conteggio delle ancore diverso")
    observed = analysis.get("features") or {}
    differences = {}
    for name in spec["feature_order"]:
        reference = circuit["reference_features"][name]
        value = observed.get(name)
        valid = value is not None and np.isfinite(float(value))
        if not valid or not np.isclose(float(value), reference,
                rtol=spec["raw_reanalysis_tolerance"]["rtol"],
                atol=spec["raw_reanalysis_tolerance"]["atol"]):
            problems.append("feature originale diversa: " + name)
        differences[name] = {"expected": reference, "observed": value,
                             "delta": float(value)-reference if valid else None}
    return {"ok": not problems, "problems": problems, "features": differences}


def make_plan(spec, identities):
    tasks = []
    fresh = [tuple(map(int, pair)) for pair in spec["fresh_seed_pairs"]]
    if len(fresh) != 3 or len(set(fresh)) != 3:
        raise ContractError("Servono esattamente tre coppie fresche distinte")
    old = {(c["original_random_seed"], c["original_batch_seed"])
           for c in spec["circuits"]}
    if any(pair in old for pair in fresh):
        raise ContractError("Un seme fresco ripete una coppia originale")
    for c in spec["circuits"]:
        original = identities[c["task"]]
        for index in range(4):
            identity = deepcopy(original)
            if index == 0:
                identity.update(mode="reuse", raw_path=c["resolved_raw"],
                                params_path=c["resolved_params"])
            else:
                identity.update(mode="new", random_seed=fresh[index-1][0],
                                batch_seed=fresh[index-1][1])
                for key in ("raw_path", "params_path", "b_run"):
                    identity.pop(key, None)
            tasks.append({"task": c["task"] + ("_originale" if index == 0 else
                          "_seme%d" % index), "source_task": c["task"],
                          "target": c["target"]["label"],
                          "condition": c["target"]["condition_provisional"],
                          "replica": index, "identity": identity})
    if len(tasks) != 8:
        raise ContractError("Il protocollo richiede otto task")
    return tasks


def prepare(output, spec, verify_science=True):
    """Legge solo sorgenti nominati; non cerca latest e non scrive nel run padre."""
    source = Path(spec["source_run"]).resolve(strict=True)
    output = Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ContractError("Sorgente e destinazione devono essere disgiunti")
    inputs = {}
    for relative, expected in spec["pinned_source_metadata"].items():
        inputs[relative] = checked(source/relative, expected)
    for name, expected in spec["source_frozen_sha256"].items():
        inputs["source_code/"+name] = checked(source/"code"/name, expected)
        checked(HERE/name, expected)
    for name, record in spec["source_inputs"].items():
        inputs[name] = checked(record["path"], record["sha256"])
    choices = {c["task"]: c for c in read(source/"cohort/selection.json")["chosen"]}
    with np.load(spec["source_inputs"]["staged/train.npz"]["path"],
                 allow_pickle=False) as staged:
        identities = {}
        for c in spec["circuits"]:
            folder = source/"cohort"/c["task"]
            identity = read(folder/"identity.json")
            inputs[c["task"]+"/identity"] = checked(folder/"identity.json")
            inputs[c["task"]+"/status"] = checked(folder/"status.json", c["source_status_sha256"])
            if (identity["row_id"] != c["row_id"] or identity["split"] != "train"
                    or identity["mode"] != c["source_mode"]):
                raise ContractError("Identita del circuito diversa: " + c["task"])
            indices = np.flatnonzero(np.asarray(staged["row_id"]) == c["row_id"])
            if len(indices) != 1:
                raise ContractError("Circuito non unico nel train NSF originale")
            index = int(indices[0])
            theta = np.asarray(identity["theta"], dtype=float)
            if theta.shape != (28,) or not np.isfinite(theta).all() or not np.array_equal(
                    theta, np.asarray(staged["theta"][index], dtype=float)):
                raise ContractError("Theta diversa dalla piscina sorgente")
            for key in ("random_seed", "batch_seed"):
                expected = c["original_"+key]
                if not (identity[key] == choices[c["task"]][key] ==
                        float(staged[key][index]) == expected):
                    raise ContractError("Seme originale diverso: " + key)
            if identity["mode"] == "reuse":
                for key in ("raw_path", "params_path"):
                    if Path(identity[key]).resolve() != Path(c[key]).resolve():
                        raise ContractError("Puntatore originale diverso: " + key)
                raw, params = Path(identity["raw_path"]), Path(identity["params_path"])
            else:
                raw, params = folder/"simulation_raw.pickle", folder/"params_input.pickle"
            for key, path in (("raw", raw), ("params", params)):
                inputs[c["task"]+"/"+key] = checked(path, c.get(key+"_sha256"))
                c["resolved_"+key] = str(path.resolve())
            # Non si usa selection.features_csv: contiene il vecchio detector.
            old = read(folder/"analysis.json")
            old_identity = read(folder/"identity_report.json")
            comparison = compare_reference(old, old_identity, c, spec)
            if not comparison["ok"]:
                raise ContractError("Riferimento pilota incoerente: " + str(comparison))
            inputs[c["task"]+"/analysis"] = checked(folder/"analysis.json")
            label = c["target"]["label"]
            real_folder = source/"real"/label
            inputs[label+"/block04"] = checked(real_folder/"block04.json", c["real_block_sha256"])
            real = read(real_folder/"block04.json")
            if real["record"]["features"] != c["target"]["features"]:
                raise ContractError("Statistiche del target reale diverse")
            dest = output/"real"/label
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("block04.json", "block04_rate_trace.npz"):
                inputs[label+"/"+name] = checked(real_folder/name)
                shutil.copyfile(real_folder/name, dest/name)
            identities[c["task"]] = identity
    if verify_science:
        import mk1_backend
        import simulator_contract
        backend = mk1_backend.Backend(spec["source_inputs"]["mk1_options"]["path"])
        inputs["installed_simulator_contract"] = simulator_contract.check_installed()
        inputs["backend"] = backend.provenance
    plan = make_plan(spec, identities)
    for item in plan:
        folder = output/"tasks"/item["task"]
        folder.mkdir(parents=True, exist_ok=True)
        json_safe.write_json(folder/"identity.json", item["identity"])
    json_safe.write_json(output/"plan.json", plan)
    json_safe.write_json(output/"input_checks.json", inputs)
    json_safe.write_json(output/"protocol_resolved.json", spec)
    return plan


def worker(output, task):
    """Worker originale byte-per-byte, piu verifica identita anche su early-stop."""
    output = Path(output)
    spec = read(output/"protocol_resolved.json")
    folder = output/"tasks"/task
    identity = read(folder/"identity.json")
    params_file = spec["source_inputs"]["mk1_options"]["path"]
    prior_file = spec["source_inputs"]["prior"]["path"]
    prior_sha = spec["source_inputs"]["prior"]["sha256"]
    state = cohort_task.run_task(folder, params_file, params_file, prior_file,
                                prior_sha, identity["mode"], identity.get("raw_path"),
                                folder/"cython_cache", keep_raw=True)
    raw = Path(identity["raw_path"]) if identity["mode"] == "reuse" else folder/"simulation_raw.pickle"
    saved = Path(identity["params_path"]) if identity["mode"] == "reuse" else folder/"params_input.pickle"
    if state in cohort_task.DEFINITIVE_OUTCOMES:
        import prior_guard
        from automind.utils import data_utils
        prior, _, _ = prior_guard.load_prior(prior_file, prior_sha)
        expected = cohort_task.build_params(identity, pickle.loads(Path(params_file).read_bytes()),
                                            prior, data_utils)
        _, _, raw_params, _ = observation.parse_simulation_raw(raw)
        report = cohort_task.identity_report(expected, pickle.loads(saved.read_bytes()), raw_params)
        json_safe.write_json(folder/"identity_report.json", report)
        if not report["ok"]:
            state = "reuse_mismatch"
            cohort_task.update_status(folder, state=state, reason="Identita post-task non verificata")
    json_safe.write_json(folder/"raw_provenance.json", {
        "actual_source": str(raw), "historical_worker_label_is_not_source": True,
        "raw": checked(raw) if raw.is_file() else None,
        "params": checked(saved) if saved.is_file() else None})
    return cohort_task.exit_code_for_state(state)


def run_group(output, plan, spec, deadline, stopped):
    pairs = [(x["task"], x) for x in plan]
    def command(task, item):
        return [sys.executable, "-B", "-u", HERE/"verifica_vicini.py",
                "--output", output, "--worker", task]
    def on_event(task, result):
        folder = Path(output)/"tasks"/task
        json_safe.write_json(folder/"pool_result.json", result)
        current = read(folder/"status.json") if (folder/"status.json").is_file() else {}
        if result["state"] != "ok" or current.get("state") not in cohort_task.DEFINITIVE_OUTCOMES:
            if current.get("state") not in cohort_task.TECHNICAL_FAILURES:
                state = {"timeout": "timeout_review_required", "failed": "crash_review_required"}.get(
                    result["state"], "interrupted")
                cohort_task.update_status(folder, state=state, reason=result)
        print(task + ": " + result["state"], flush=True)
    return task_pool.run_pool(pairs, command, Path(output)/"pool_logs",
        workers=min(3, int(os.environ.get("SLURM_CPUS_PER_TASK", "3"))),
        per_task_timeout=spec["per_task_walltime_s"], deadline=deadline,
        stop=stopped, on_event=on_event)


def execute(output, spec, deadline, stopped):
    plan = prepare(output, spec)
    original = [x for x in plan if x["replica"] == 0]
    run_group(output, original, spec, deadline, stopped)
    comparisons = {}
    for item in original:
        folder = Path(output)/"tasks"/item["task"]
        circuit = next(c for c in spec["circuits"] if c["task"] == item["source_task"])
        a = read(folder/"analysis.json") if (folder/"analysis.json").is_file() else {}
        identity = read(folder/"identity_report.json") if (folder/"identity_report.json").is_file() else {}
        comparison = compare_reference(a, identity, circuit, spec)
        status = read(folder/"status.json") if (folder/"status.json").is_file() else {}
        if status.get("state") != "analyzed":
            comparison["ok"] = False
            comparison["problems"].append("worker non completato o verifica post-task fallita")
        comparisons[item["task"]] = comparison
    json_safe.write_json(Path(output)/"original_reproduction.json", comparisons)
    if not all(c["ok"] for c in comparisons.values()):
        raise ContractError("Rianalisi originale non riprodotta: nessuna replica avviata")
    if stopped() or time.time() >= deadline:
        raise ContractError("Stop/scadenza prima delle repliche")
    run_group(output, [x for x in plan if x["replica"] != 0], spec, deadline, stopped)
    # Verifica che nessun input letto sia stato modificato durante il job.
    changed = []
    for key, record in read(Path(output)/"input_checks.json").items():
        if isinstance(record, dict) and "path" in record and "sha256" in record:
            try:
                checked(record["path"], record["sha256"])
            except (OSError, ValueError) as exc:
                changed.append({"input": key, "error": str(exc)})
    json_safe.write_json(Path(output)/"source_unchanged.json", {"ok": not changed, "changed": changed})
    if changed:
        raise ContractError("Input sorgenti cambiati durante il job")
    states = [read(Path(output)/"tasks"/x["task"]/"status.json").get("state") for x in plan]
    if any(state not in cohort_task.DEFINITIVE_OUTCOMES for state in states):
        raise ContractError("Task tecnici falliti o incompleti: consultare il censimento")
    return 0


def fallback_plan(spec):
    return [{"task": c["task"]+("_originale" if i == 0 else "_seme%d" % i),
             "source_task": c["task"], "target": c["target"]["label"],
             "condition": c["target"]["condition_provisional"], "replica": i}
            for c in spec["circuits"] for i in range(4)]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker")
    args = parser.parse_args(argv)
    if args.worker:
        if Path(args.worker).name != args.worker:
            parser.error("Nome task non valido")
        return worker(args.output, args.worker)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        lock = run_lock.acquire(output, "verifica_vicini_pilota_v1")
    except run_lock.LockBusyError as exc:
        print(str(exc), file=sys.stderr)
        return 75
    started = time.time()
    rc, reason, spec = 2, None, None
    stop = {"requested": False, "signal": None}
    def on_signal(signum, frame):
        stop.update(requested=True, signal=signum)
    for sig in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGUSR1", signal.SIGTERM)):
        signal.signal(sig, on_signal)
    try:
        spec = read(HERE/"PROTOCOLLO.json")
        json_safe.write_json(output/"plan.json", fallback_plan(spec))
        json_safe.write_json(output/"run_status.json", {"state": "running", "started_utc": utc()})
        deadline = started + spec["soft_walltime_s"] - spec["report_reserve_s"]
        rc = execute(output, deepcopy(spec), deadline, lambda: stop["requested"])
    except Exception:
        reason = traceback.format_exc()
        print(reason, file=sys.stderr, flush=True)
        rc = 130 if stop["requested"] else 2
    finally:
        # Operazioni conclusive limitate, senza avvio di nuovi processi scientifici.
        if spec is None:
            spec = {"circuits": [], "feature_order": list(fc.FEATURES_4)}
        status = {"state": "complete" if rc == 0 else "failed_or_partial",
                  "exit_code": rc, "reason": reason, "stop": stop,
                  "wall_seconds": time.time()-started, "finished_utc": utc(),
                  "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        json_safe.write_json(output/"run_status.json", status)
        try:
            import report_vicini
            report_vicini.generate(output, spec)
        except Exception:
            rc = rc or 2
            status.update(state="failed_or_partial", exit_code=rc,
                          report_error=traceback.format_exc())
            json_safe.write_json(output/"run_status.json", status)
        try:
            import report_vicini
            report_vicini.archive(output)
        finally:
            run_lock.release(output, lock["token"])
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
