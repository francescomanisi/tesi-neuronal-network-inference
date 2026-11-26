#!/usr/bin/env python3
"""Dodici circuiti del training, tre semi nuovi ciascuno: il CV dopo 20 s si ripete?

Ordine fisso: (1) verifiche di hash, theta e semi; (2) rimisura dei 12 raw
originali e dei 2 dati reali con la misura nativa del job 147140; (3) solo se
tutte le 14 rimisure riproducono i riferimenti, 36 nuove simulazioni di 200.1 s.
Nessun fitting, nessuna nuova soglia del rilevatore.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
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
import misure_dopo20 as md
import observation
import run_lock
import task_pool

HERE = Path(__file__).resolve().parent
NAME = "vicini_cv_dopo20_v1"
DEFINITIVE = cohort_task.DEFINITIVE_OUTCOMES
HEIGHT = "burst_peak_fr_mean"


class ContractError(ValueError):
    pass


def read(path, default=None):
    path = Path(path)
    if not path.is_file():
        if default is not None:
            return default
        raise ContractError("File assente: " + str(path))
    return json.loads(path.read_text(encoding="utf-8"))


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


def optional_pin(path, expected):
    """File di provenienza facoltativo: se esiste deve coincidere."""
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "present": False}
    record = checked(path, expected)
    record["present"] = True
    return record


# ----------------------------------------------------------------------- piano
def make_plan(spec):
    fresh = [tuple(int(x) for x in pair) for pair in spec["fresh_seed_pairs"]]
    if len(fresh) != 3 or len(set(fresh)) != 3:
        raise ContractError("Servono esattamente tre coppie di semi fresche e distinte")
    tasks_seen = [c["task"] for c in spec["circuits"]]
    if len(set(tasks_seen)) != len(tasks_seen):
        raise ContractError("Circuiti duplicati nel protocollo")
    old = {(c["original_random_seed"], c["original_batch_seed"]) for c in spec["circuits"]}
    if any(pair in old for pair in fresh):
        raise ContractError("Un seme fresco ripete una coppia originale")
    plan = [{"task": "reale_" + tid, "kind": "real", "target": tid, "replica": None,
             "source_task": None} for tid in sorted(spec["targets"])]
    for c in spec["circuits"]:
        if len(c["theta"]) != fc.THETA_DIM or not np.isfinite(c["theta"]).all():
            raise ContractError("Theta non valida: " + c["task"])
        base = {"row_id": c["row_id"], "theta": c["theta"], "split": c["split"]}
        plan.append({"task": c["task"] + "_originale", "kind": "original",
                     "source_task": c["task"], "target": c["target"], "role": c["role"],
                     "replica": 0,
                     "identity": dict(base, mode="reuse", random_seed=c["original_random_seed"],
                                      batch_seed=c["original_batch_seed"],
                                      raw_path=c["raw"]["path"], params_path=c["params"]["path"])})
        for index, pair in enumerate(fresh, 1):
            plan.append({"task": c["task"] + "_seme%d" % index, "kind": "fresh",
                         "source_task": c["task"], "target": c["target"], "role": c["role"],
                         "replica": index,
                         "identity": dict(base, mode="new", random_seed=pair[0], batch_seed=pair[1])})
    expected = spec["n_tasks"]["real"] + 4 * len(spec["circuits"])
    if len(plan) != expected:
        raise ContractError("Numero di task diverso dal protocollo")
    return plan


def fallback_plan(spec):
    try:
        return make_plan(spec)
    except Exception:
        return []


# ------------------------------------------------------------------ preflight
def installed_authors(spec):
    out = {}
    for name, expected in spec["author_module_sha256"].items():
        found = importlib.util.find_spec(name)
        if found is None or not found.origin:
            raise ContractError("Modulo AutoMIND non installato: " + name)
        out[name] = checked(found.origin, expected)
    return out


def prepare(output, spec, verify_science=True):
    """Solo sorgenti nominati con SHA256; nessuna ricerca di cartelle latest."""
    output = Path(output).resolve()
    inputs = {}
    for name, expected in spec["frozen_sha256"].items():
        inputs["code/" + name] = checked(HERE / name, expected)
    for name in ("prior", "mk1_options"):
        inputs[name] = checked(spec["inputs"][name]["path"], spec["inputs"][name]["sha256"])
    pool = {}
    staged = Path(spec["inputs"]["staged"]["dir"])
    for split_file, expected in spec["inputs"]["staged"]["pins"].items():
        inputs["staged/" + split_file] = checked(staged / split_file, expected)
        # Ogni array e' decompresso UNA volta e ogni riga e' copiata: z["theta"][i] nel ciclo
        # decomprimeva l'array intero a ogni riga e la vista ne teneva vivo l'intero buffer
        # (job 147741: OUT_OF_MEMORY a 32 GB durante questa preparazione).
        with np.load(staged / split_file, allow_pickle=False) as z:
            row_ids, thetas = np.asarray(z["row_id"]), np.asarray(z["theta"], dtype=float)
            seeds, batches = np.asarray(z["random_seed"]), np.asarray(z["batch_seed"])
        for i, rid in enumerate(row_ids):
            pool[int(rid)] = {"theta": thetas[i].copy(),
                              "split": Path(split_file).stem,
                              "random_seed": int(seeds[i]),
                              "batch_seed": int(batches[i])}
        del row_ids, thetas, seeds, batches
    for c in spec["circuits"]:
        row = pool.get(int(c["row_id"]))
        if row is None:
            raise ContractError("Circuito assente dallo staging: " + c["task"])
        theta = np.asarray(c["theta"], dtype=float)
        if theta.shape != (fc.THETA_DIM,) or not np.array_equal(theta, row["theta"]):
            raise ContractError("Theta diversa dallo staging: " + c["task"])
        if (row["split"] != c["split"] or row["random_seed"] != c["original_random_seed"]
                or row["batch_seed"] != c["original_batch_seed"]):
            raise ContractError("Split o semi diversi dallo staging: " + c["task"])
        if c["task"] != "riga_%07d" % int(c["row_id"]):
            raise ContractError("Nome task inatteso: " + c["task"])
        for key in ("raw", "params", "source_identity"):
            inputs[c["task"] + "/" + key] = checked(c[key]["path"], c[key]["sha256"])
        source_identity = read(c["source_identity"]["path"])
        if (int(source_identity["row_id"]) != int(c["row_id"])
                or not np.array_equal(np.asarray(source_identity["theta"], float), theta)):
            raise ContractError("identity.json sorgente diversa: " + c["task"])
    source = spec["source_147140"]
    inputs["147140/raw_plan.json"] = optional_pin(Path(source["run"]) / "raw_plan.json",
                                                  source["raw_plan_sha256"])
    for task, expected in source["remeasured_result_sha256"].items():
        inputs["147140/" + task] = optional_pin(
            Path(source["run"]) / "remeasured" / task / "result.json", expected)
    for tid, target in spec["targets"].items():
        inputs["reale/" + tid] = checked(HERE / target["spikes_file"], target["spikes_sha256"])
        if target["spikes_sha256"] != spec["source_146611_real_pins"][tid]:
            raise ContractError("File reale incorporato diverso dal pin del job 146611")
        inputs["reale_hpc/" + tid] = optional_pin(target["hpc_spikes_path"], target["spikes_sha256"])
    if verify_science:
        import mk1_backend
        import simulator_contract
        inputs["installed_simulator_contract"] = simulator_contract.check_installed()
        inputs["installed_authors"] = installed_authors(spec)
        inputs["backend"] = mk1_backend.Backend(spec["inputs"]["mk1_options"]["path"]).provenance
    plan = make_plan(spec)
    for item in plan:
        folder = output / "tasks" / item["task"]
        folder.mkdir(parents=True, exist_ok=True)
        if "identity" in item:
            json_safe.write_json(folder / "identity.json", item["identity"])
    json_safe.write_json(output / "plan.json", plan)
    json_safe.write_json(output / "input_checks.json", inputs)
    json_safe.write_json(output / "protocol_resolved.json", spec)
    return plan


# --------------------------------------------------------------------- worker
def save_spikes(folder, trains):
    times = np.concatenate([np.asarray(t, float) for t in trains]) if trains else np.array([])
    units = np.concatenate([np.full(len(t), i, dtype=np.int32) for i, t in enumerate(trains)]) \
        if trains else np.array([], dtype=np.int32)
    np.savez_compressed(Path(folder) / "spikes_native.npz", times=times, units=units,
                        n_units=np.int32(len(trains)))


def _measure(folder, item, trains, spec, template, duration):
    result = md.measure_native(trains, spec["spike_fs_hz"], duration, template, folder,
                               spec["inputs"]["mk1_options"]["path"], spec["targets"])
    save_spikes(folder, trains)
    state = md.state_from(result["measurements"])
    result.update(task=item["task"], kind=item["kind"], state=state, identity_ok=True,
                  finished_utc=utc())
    json_safe.write_json(Path(folder) / "analysis.json", result)
    return state


def worker(output, task):
    output = Path(output)
    spec = read(output / "protocol_resolved.json")
    item = next((x for x in read(output / "plan.json") if x["task"] == task), None)
    if item is None:
        raise ContractError("Task non pianificato: " + task)
    folder = output / "tasks" / task
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    cohort_task.update_status(folder, state="starting", started_utc=utc(), worker_pid=os.getpid())
    try:
        options = spec["inputs"]["mk1_options"]
        checked(options["path"], options["sha256"])
        template = pickle.loads(Path(options["path"]).read_bytes())
        if item["kind"] == "real":
            target = spec["targets"][item["target"]]
            path = HERE / target["spikes_file"]
            checked(path, target["spikes_sha256"])
            with np.load(path, allow_pickle=False) as z:
                trains = [np.asarray(z[key], dtype=float) for key in z.files]
            cohort_task.update_status(folder, state="extracting_native")
            state = _measure(folder, item, trains, spec, template, target["duration_s"])
        else:
            import prior_guard
            from automind.utils import data_utils
            circuit = next(c for c in spec["circuits"] if c["task"] == item["source_task"])
            identity = cohort_task.read_identity(folder)
            if identity != item["identity"]:
                raise ContractError("identity.json diversa dal piano")
            prior_file = spec["inputs"]["prior"]
            prior, _, _ = prior_guard.load_prior(prior_file["path"], prior_file["sha256"])
            expected = cohort_task.build_params(identity, template, prior, data_utils)
            if item["kind"] == "original":
                for key in ("raw", "params"):
                    checked(circuit[key]["path"], circuit[key]["sha256"])
                raw = Path(circuit["raw"]["path"])
                saved = pickle.loads(Path(circuit["params"]["path"]).read_bytes())
            else:
                import brian2 as b2
                from automind.sim import b2_interface, runners
                with (folder / "params_input.pickle").open("wb") as handle:
                    pickle.dump(expected, handle, protocol=pickle.HIGHEST_PROTOCOL)
                cache = folder / "cython_cache"
                cache.mkdir(exist_ok=True)
                b2.start_scope()
                b2_interface.set_b2_cache(str(cache), True)
                cohort_task.update_status(folder, state="simulating")
                result = runners.run_simulator(deepcopy(expected))
                if not isinstance(result, (tuple, list)) or len(result) != 3:
                    raise ContractError("Formato restituito da run_simulator inatteso")
                with (folder / "simulation_raw.pickle.tmp").open("wb") as handle:
                    pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(folder / "simulation_raw.pickle.tmp", folder / "simulation_raw.pickle")
                raw = folder / "simulation_raw.pickle"
                saved = pickle.loads((folder / "params_input.pickle").read_bytes())
            spikes, duration, returned, excluded = observation.parse_simulation_raw(raw)
            report = cohort_task.identity_report(expected, saved, returned)
            json_safe.write_json(folder / "identity_report.json", report)
            json_safe.write_json(folder / "raw_provenance.json", {
                "raw": checked(raw),
                "params": checked(folder / "params_input.pickle") if item["kind"] == "fresh"
                else checked(circuit["params"]["path"])})
            if not report["ok"]:
                cohort_task.update_status(folder, state="reuse_mismatch",
                                          reason="identita fisica/semi non verificata",
                                          wall_seconds=time.monotonic() - started)
                return 3
            if excluded:
                if excluded not in DEFINITIVE:
                    raise ContractError("Raw escluso per motivo tecnico: " + excluded)
                state = excluded
                json_safe.write_json(folder / "analysis.json", {
                    "task": task, "kind": item["kind"], "state": state, "identity_ok": True})
            else:
                units = spikes.get("exc_spikes")
                if not isinstance(units, dict) or not units:
                    raise ContractError("Unita native exc assenti")
                cohort_task.update_status(folder, state="extracting_native")
                state = _measure(folder, item, list(units.values()), spec, template, duration)
        cohort_task.update_status(folder, state=state, reason=None, finished_utc=utc(),
                                  wall_seconds=time.monotonic() - started)
        return cohort_task.exit_code_for_state(state)
    except Exception:
        cohort_task.update_status(folder, state="crash_review_required",
                                  reason=traceback.format_exc(), finished_utc=utc(),
                                  wall_seconds=time.monotonic() - started)
        traceback.print_exc()
        return 3


# ------------------------------------------------------------------------ gate
def _close(observed, expected, tol):
    return (observed is not None and np.isfinite(float(observed))
            and np.isclose(float(observed), float(expected), rtol=tol["rtol"], atol=tol["atol"]))


def compare_reference(analysis, status, reference_v42, reference_original, tol, identity_ok=True):
    """Riproduzione esatta della misura del riferimento (ancore, tempi, statistiche)."""
    problems = []
    if status.get("state") not in DEFINITIVE:
        problems.append("task non completato: " + str(status.get("state")))
    if not identity_ok:
        problems.append("identita fisica/semi non verificata")
    m = analysis.get("measurements") or {}
    v42, orig = m.get("v42") or {}, m.get("originale") or {}
    details = {}
    for label, record, reference in (("v42", v42, reference_v42),
                                     ("originale", orig, reference_original)):
        features = record.get("features") or {}
        for name, expected in reference["features"].items():
            value = features.get(name)
            ok = _close(value, expected, tol)
            details[label + "/" + name] = {"expected": expected, "observed": value, "ok": bool(ok)}
            if not ok:
                problems.append(label + ": statistica diversa " + name)
    anchors = (v42.get("burst") or {}).get("anchored")
    if anchors != reference_v42["anchored"]:
        problems.append("v42: numero di ancore diverso (%s invece di %s)" % (anchors, reference_v42["anchored"]))
    times = (v42.get("burst") or {}).get("times_s") or []
    if len(times) != len(reference_v42["times_s"]) or not np.allclose(
            np.sort(times), np.sort(reference_v42["times_s"]), rtol=0, atol=tol["burst_times_atol_s"]):
        problems.append("v42: tempi dei burst diversi")
    expected_detected = reference_original.get("detected")
    if expected_detected is not None and orig.get("detected") != expected_detected:
        problems.append("originale: numero di picchi diverso")
    return {"ok": not problems, "problems": problems, "details": details}


def reproduction(output, spec, plan):
    tol = spec["reproduction_tolerance"]
    out = {}
    for item in plan:
        if item["kind"] not in ("real", "original"):
            continue
        folder = Path(output) / "tasks" / item["task"]
        analysis = read(folder / "analysis.json", {})
        status = read(folder / "status.json", {})
        if item["kind"] == "real":
            target = spec["targets"][item["target"]]
            out[item["task"]] = compare_reference(analysis, status, target["reference_v42"],
                                                  target["reference_originale"], tol)
        else:
            circuit = next(c for c in spec["circuits"] if c["task"] == item["source_task"])
            identity = read(folder / "identity_report.json", {})
            out[item["task"]] = compare_reference(analysis, status, circuit["reference_v42"],
                                                  circuit["reference_originale"], tol,
                                                  identity_ok=identity.get("ok") is True)
    return out


# --------------------------------------------------------------------- pool
def run_group(output, items, spec, deadline, stopped):
    output = Path(output)

    def command(task, item):
        return [sys.executable, "-B", "-u", HERE / "vicini_cv.py", "--output", output,
                "--worker", task]

    def on_event(task, result):
        folder = output / "tasks" / task
        json_safe.write_json(folder / "pool_result.json", task_pool.safe_event(result))
        current = read(folder / "status.json", {})
        if current.get("state") not in DEFINITIVE + cohort_task.TECHNICAL_FAILURES:
            state = {"timeout": "timeout_review_required", "failed": "crash_review_required"}.get(
                result["state"], "interrupted")
            cohort_task.update_status(folder, state=state, reason=task_pool.safe_event(result))
        print(task + ": " + result["state"], flush=True)

    workers = min(int(spec["resources"]["workers"]), task_pool.environment_workers(1))
    return task_pool.run_pool([(x["task"], x) for x in items], command, output / "pool_logs",
                              workers=workers, per_task_timeout=spec["per_task_walltime_s"],
                              deadline=deadline, stop=stopped, on_event=on_event)


def execute(output, spec, deadline, stopped):
    output = Path(output)
    plan = prepare(output, spec)
    first = [x for x in plan if x["kind"] in ("real", "original")]
    print("Rimisura di %d raw originali e %d dati reali" % (
        sum(x["kind"] == "original" for x in first), sum(x["kind"] == "real" for x in first)), flush=True)
    run_group(output, first, spec, deadline, stopped)
    comparisons = reproduction(output, spec, plan)
    json_safe.write_json(output / "original_reproduction.json", comparisons)
    if len(comparisons) != len(first) or not all(c["ok"] for c in comparisons.values()):
        raise ContractError("Rimisura dei riferimenti non riprodotta: nessuna nuova simulazione avviata")
    if stopped() or time.time() >= deadline:
        raise ContractError("Stop o scadenza prima delle nuove simulazioni")
    fresh = [x for x in plan if x["kind"] == "fresh"]
    print("Nuove simulazioni: %d" % len(fresh), flush=True)
    run_group(output, fresh, spec, deadline, stopped)
    changed = []
    for key, record in read(output / "input_checks.json").items():
        if isinstance(record, dict) and record.get("sha256") and record.get("path"):
            try:
                checked(record["path"], record["sha256"])
            except (OSError, ValueError) as exc:
                changed.append({"input": key, "error": str(exc)})
    json_safe.write_json(output / "source_unchanged.json", {"ok": not changed, "changed": changed})
    if changed:
        raise ContractError("Input sorgenti cambiati durante il job")
    states = [read(output / "tasks" / x["task"] / "status.json", {}).get("state") for x in plan]
    if any(state not in DEFINITIVE for state in states):
        raise ContractError("Task tecnici falliti o incompleti: consultare RISULTATI.csv")
    return 0


# ----------------------------------------------------------------------- main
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
        lock = run_lock.acquire(output, NAME)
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
        spec = read(HERE / "PROTOCOLLO.json")
        json_safe.write_json(output / "plan.json", fallback_plan(spec))
        json_safe.write_json(output / "run_status.json", {"state": "running", "started_utc": utc()})
        deadline = started + spec["soft_walltime_s"] - spec["report_reserve_s"]
        if os.environ.get("SLURM_JOB_END_TIME"):
            try:
                deadline = min(deadline, float(os.environ["SLURM_JOB_END_TIME"]) - spec["report_reserve_s"])
            except ValueError:
                pass
        rc = execute(output, deepcopy(spec), deadline, lambda: stop["requested"])
    except Exception:
        reason = traceback.format_exc()
        print(reason, file=sys.stderr, flush=True)
        rc = 130 if stop["requested"] else 2
    finally:
        status = {"state": "complete" if rc == 0 else "failed_or_partial", "exit_code": rc,
                  "reason": reason, "stop": stop, "wall_seconds": time.time() - started,
                  "finished_utc": utc(), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        json_safe.write_json(output / "run_status.json", status)
        try:
            import report_cv
            report_cv.generate(output, spec)
        except Exception:
            rc = rc or 2
            status.update(state="failed_or_partial", exit_code=rc, report_error=traceback.format_exc())
            json_safe.write_json(output / "run_status.json", status)
            (output / "APRI_QUI.html").write_text(
                "<!doctype html><meta charset=\"utf-8\"><h1>Report incompleto</h1>"
                "<p>Leggere run_status.json e i log.</p>\n", encoding="utf-8", newline="\n")
        try:
            import report_cv
            report_cv.archive(output, spec)
        except Exception:
            rc = rc or 2
            status.update(state="failed_or_partial", exit_code=rc, archive_error=traceback.format_exc())
            json_safe.write_json(output / "run_status.json", status)
        finally:
            run_lock.release(output, lock["token"])
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
