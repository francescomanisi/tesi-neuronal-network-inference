#!/usr/bin/env python3
"""Rimisura con v4.2 e v4.3 di tracce gia simulate. Nessuna simulazione, nessun addestramento.

Ordine fisso:
1. verifiche di hash (codice congelato, rilevatori nuovi, fixture, opzioni MK1, moduli AutoMIND);
2. FASE 1: le 50 tracce del job 147745 (12 circuiti x {originale, 3 semi} + 2 reali). Ogni task
   verifica lo SHA256 del raw, misura con v4.2 (misura identica al 147745) e con v4.3. Controllo di
   riproduzione: se un solo task non riproduce i riferimenti v4.2, i numeri v4.3 non vengono usati e la
   fase 2 non parte;
3. FASE 2 (a tempo): le 1024 righe del job 147140. Prima 20 righe di controllo misurate anche con v4.2,
   poi tutte le altre solo con v4.3 in ordine fisso; alla scadenza si ferma e il report lo dichiara.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import signal
import sys
import threading
import time
import traceback

import numpy as np

import cohort_task
import json_safe
import run_lock
import task_pool

HERE = Path(__file__).resolve().parent
NAME = "rimisura_v43_v1"
ANALYZED = "analyzed"
DEFINITIVE = cohort_task.DEFINITIVE_OUTCOMES
TECHNICAL = ("raw_sha_mismatch", "raw_missing", "seed_mismatch", "memory_limit_exceeded",
             "timeout_review_required", "crash_review_required", "interrupted") + cohort_task.TECHNICAL_FAILURES
NOT_RUN = ("not_run_deadline", "not_run_stop")
MISSING_ROW = "raw_mancante_147140"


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
    path = Path(path)
    if not path.is_file():
        raise ContractError("File assente: " + str(path))
    observed = sha(path)
    if expected and observed != expected:
        raise ContractError("SHA256 diverso: " + str(path))
    return {"path": str(path.resolve()), "sha256": observed, "bytes": path.stat().st_size}


def optional_pin(path, expected):
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "present": False}
    record = checked(path, expected)
    record["present"] = True
    return record


def task_folder(output, item):
    return Path(output) / ("fase%d" % int(item["phase"])) / item["task"]


# ----------------------------------------------------------------------- piano
def load_rows(spec):
    rows = read(HERE / spec["phase2"]["rows_file"])
    if len(rows) != spec["phase2"]["n_rows"] or len({r["task"] for r in rows}) != len(rows):
        raise ContractError("fase2_righe.json non coerente con il protocollo")
    return rows


def make_plan(spec, rows=None):
    p1 = []
    for t in spec["phase1"]["tasks"]:
        item = {"task": t["task"], "phase": 1, "kind": t["kind"], "circuit": t.get("circuit"),
                "role": t.get("role"), "target": t.get("target"), "replica": t.get("replica"),
                "measure_v42": True}
        if t["kind"] != "real":
            item.update(row_id=t["row_id"], random_seed=t["random_seed"], batch_seed=t["batch_seed"], raw=t["raw"])
        p1.append(item)
    if len(p1) != 50 or len({x["task"] for x in p1}) != 50:
        raise ContractError("La fase 1 deve avere 50 task distinti")
    rows = load_rows(spec) if rows is None else rows
    gate = list(spec["phase2"]["gate_rows"])
    missing = set(spec["phase2"]["missing_raws"])
    by_task = {r["task"]: r for r in rows}
    if len(gate) != 20 or any(g not in by_task or by_task[g]["missing"] for g in gate):
        raise ContractError("Righe di controllo della fase 2 non valide")
    if {r["task"] for r in rows if r["missing"]} != missing:
        raise ContractError("Righe mancanti diverse dal protocollo")
    measured = sorted((r for r in rows if not r["missing"]), key=lambda r: r["row_id"])
    expected_gate = [r["task"] for r in measured[:20]]
    if gate != expected_gate:
        raise ContractError("Le righe di controllo non sono le 20 con row_id minore")
    rest = [r["task"] for r in measured if r["task"] not in set(gate)]
    order = np.random.default_rng(int(spec["phase2"]["order_seed"])).permutation(len(rest))
    sequence = gate + [rest[i] for i in order] + sorted(missing)
    p2 = []
    for position, task in enumerate(sequence):
        r = by_task[task]
        p2.append({"task": task, "phase": 2, "kind": "training", "row_id": r["row_id"], "split": r["split"],
                   "random_seed": r["random_seed"], "batch_seed": r["batch_seed"], "raw": r["raw"],
                   "missing": bool(r["missing"]), "gate": task in gate, "measure_v42": task in gate,
                   "order": position})
    return p1 + p2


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


def check_code(spec):
    out = {}
    for name, expected in spec["frozen_sha256"].items():
        out["code/" + name] = checked(HERE / name, expected)
    for name, expected in spec["fixture_sha256"].items():
        out["code/" + name] = checked(HERE / name, expected)
    out["code/" + spec["phase2"]["rows_file"]] = checked(HERE / spec["phase2"]["rows_file"],
                                                          spec["phase2"]["rows_file_sha256"])
    return out


def prepare(output, spec, verify_science=True):
    """Solo sorgenti nominati con SHA256; nessuna ricerca di cartelle latest."""
    output = Path(output).resolve()
    inputs = check_code(spec)
    options = spec["inputs"]["mk1_options"]
    inputs["mk1_options"] = checked(options["path"], options["sha256"])
    for tid, target in spec["targets"].items():
        inputs["reale/" + tid] = checked(HERE / target["spikes_file"], target["spikes_sha256"])
        inputs["reale_hpc/" + tid] = optional_pin(target["hpc_spikes_path"], target["spikes_sha256"])
    for t in spec["phase1"]["tasks"]:
        inputs["147745/" + t["task"]] = optional_pin(t["hpc_analysis"]["path"], t["hpc_analysis"]["sha256"])
    rows = load_rows(spec)
    p2 = spec["phase2"]
    inputs["147140/raw_plan.json"] = optional_pin(p2["raw_plan"]["path"], p2["raw_plan"]["sha256"])
    present = 0
    for r in rows:
        if r["hpc_result"]:
            pin = optional_pin(r["hpc_result"]["path"], r["hpc_result"]["sha256"])
            present += bool(pin["present"])
    inputs["147140/remeasured_result_json"] = {"checked_present": present, "expected": len(rows) - len(p2["missing_raws"]),
                                              "rule": "se presente sull'HPC deve avere lo SHA256 del riferimento"}
    if verify_science:
        import misura_v43
        import mk1_backend
        inputs["installed_authors"] = installed_authors(spec)
        inputs["backend_v42"] = mk1_backend.Backend(options["path"]).provenance
        inputs["backend_v43"] = misura_v43.BackendV43(options["path"]).provenance
    plan = make_plan(spec, rows)
    for item in plan:
        folder = task_folder(output, item)
        folder.mkdir(parents=True, exist_ok=True)
        if item.get("missing"):
            cohort_task.update_status(folder, state=MISSING_ROW,
                                      reason="raw assente gia nel job 147140: riga tenuta come mancante")
    json_safe.write_json(output / "plan.json", plan)
    json_safe.write_json(output / "input_checks.json", inputs)
    json_safe.write_json(output / "protocol_resolved.json", spec)
    return plan


# --------------------------------------------------------------------- memoria
def rss_bytes():
    """RSS del processo da /proc (Linux); None altrove."""
    try:
        with open("/proc/self/statm", "rb") as handle:
            pages = int(handle.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError, IndexError):
        return None


def peak_rss_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # kB su Linux
    except Exception:
        return None


def rss_exceeded(limit_bytes, reader=rss_bytes):
    value = reader()
    return value is not None and limit_bytes > 0 and value > limit_bytes, value


def start_rss_guard(limit_bytes, folder, interval_s=1.0, reader=rss_bytes, on_exceed=None):
    """Limite di memoria per worker: oltre il limite il task diventa un guasto tecnico e il processo esce."""
    if limit_bytes <= 0 or reader() is None:
        return None

    def exceed(value):
        cohort_task.update_status(folder, state="memory_limit_exceeded", finished_utc=utc(),
                                  reason="RSS %.0f MB oltre il limite %.0f MB del worker" % (
                                      value / 2 ** 20, limit_bytes / 2 ** 20))
        os._exit(4)

    action = on_exceed or exceed

    def loop():
        while True:
            over, value = rss_exceeded(limit_bytes, reader)
            if over:
                action(value)
                return
            time.sleep(interval_s)
    thread = threading.Thread(target=loop, name="rss_guard", daemon=True)
    thread.start()
    return thread


# --------------------------------------------------------------------- worker
def load_trains(item, spec, folder):
    """Treni nativi exc (tutte le unita) o canali reali; None + stato se la traccia non e misurabile."""
    import observation
    if item["kind"] == "real":
        target = spec["targets"][item["target"]]
        path = HERE / target["spikes_file"]
        checked(path, target["spikes_sha256"])
        with np.load(path, allow_pickle=False) as z:
            trains = [np.asarray(z[key], dtype=float) for key in z.files]
        return trains, float(target["duration_s"]), None, {"source": target["spikes_file"]}
    raw = Path(item["raw"]["path"])
    if not raw.is_file():
        return None, None, "raw_missing", {"path": str(raw)}
    observed = sha(raw)
    provenance = {"path": str(raw), "sha256": observed, "expected_sha256": item["raw"]["sha256"],
                  "bytes": raw.stat().st_size}
    json_safe.write_json(folder / "raw_provenance.json", provenance)
    if observed != item["raw"]["sha256"]:
        return None, None, "raw_sha_mismatch", provenance
    spikes, duration, params, excluded = observation.parse_simulation_raw(raw)
    seeds = observation.seeds_from_params(params)
    del params
    provenance["seeds"] = {"random_seed": seeds.get("random_seed"), "batch_seed": seeds.get("batch_seed")}
    if (int(seeds.get("random_seed")) != int(item["random_seed"])
            or int(seeds.get("batch_seed")) != int(item["batch_seed"])):
        return None, None, "seed_mismatch", provenance
    if excluded:
        return None, duration, excluded, provenance
    units = spikes.get("exc_spikes")
    if not isinstance(units, dict) or not units:
        raise ContractError("Unita native exc assenti")
    # Stesso ordine del job 147745: valori del dizionario exc_spikes. Le altre popolazioni sono rilasciate.
    trains = list(units.values())
    del spikes, units
    gc.collect()
    return trains, duration, None, provenance


def _trace(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: np.asarray(z[key]) for key in z.files}


def reference_summary(reference, targets):
    """Statistiche v4.2 dal riferimento salvato (righe della fase 2 non rimisurate con v4.2)."""
    import misure_dopo20 as md
    v = reference["v42"]
    late = md.late_stats(v["times_s"])
    f = v.get("features") or {}
    return {"state": v.get("state"), "anchored": v.get("anchored"), "times_s": list(v["times_s"]),
            "heights": list(v.get("heights") or []), "features": f, "late": late,
            "per_burst": {"computed": False, "reason": "dal riferimento del job 147140"},
            "D_late": {tid: md.d_late(late["ibi_late"], late["cv_late"], f.get("burst_width_mean"),
                                      f.get("burst_offset_time_mean"), target) for tid, target in targets.items()},
            "source": "riferimento job 147140"}


def measure_task(item, trains, duration, spec, folder):
    import compare_extract
    import misura_v43
    import mk1_backend
    options = spec["inputs"]["mk1_options"]
    checked(options["path"], options["sha256"])
    fs = float(spec["spike_fs_hz"])
    targets = spec["targets"]
    measurements = {}
    if item["measure_v42"]:
        template = pickle.loads(Path(options["path"]).read_bytes())
        cohort_task.update_status(folder, state="extracting_v42")
        records = compare_extract.measure_both(trains, fs, duration, template, folder / "measurements",
                                               options["path"])
        measurements.update(records)
        trace = _trace(folder / "measurements" / "v42" / "rate_trace.npz")
    else:
        trace = None
    cohort_task.update_status(folder, state="extracting_v43")
    rec43, trace43 = misura_v43.measure_v43(trains, fs, duration, options["path"], folder / "measurements" / "v43",
                                            reference_trace=trace)
    measurements["v43"] = rec43
    t, rate = (trace["t"], trace["rate"]) if trace is not None else (trace43["t"], trace43["rate"])
    backend = mk1_backend.Backend(options["path"])
    detectors = {"v43": misura_v43.detector_summary(rec43, t, rate, backend, targets)}
    if item["measure_v42"]:
        detectors["v42"] = misura_v43.detector_summary(measurements["v42"], t, rate, backend, targets)
    else:
        row = next(r for r in read(HERE / spec["phase2"]["rows_file"]) if r["task"] == item["task"])
        detectors["v42"] = reference_summary(row["reference"], targets)
    match = spec["event_matching"]["tolerance_s"]
    comparison = misura_v43.compare_events(detectors["v42"]["times_s"], detectors["v42"]["heights"],
                                           detectors["v43"]["times_s"], detectors["v43"]["heights"],
                                           match, spec["small_height_fraction"])
    del trace, trace43, t, rate
    return {"measurements": measurements, "detectors": detectors, "events_comparison": comparison,
            "unit_count": len(trains), "spike_fs_hz": fs, "duration_s": float(duration)}


def worker(output, task):
    output = Path(output)
    spec = read(output / "protocol_resolved.json")
    item = next((x for x in read(output / "plan.json") if x["task"] == task), None)
    if item is None:
        raise ContractError("Task non pianificato: " + task)
    folder = task_folder(output, item)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    cohort_task.update_status(folder, state="starting", started_utc=utc(), worker_pid=os.getpid())
    start_rss_guard(float(spec.get("worker_rss_limit_gb", 0)) * 2 ** 30, folder)
    try:
        if item.get("missing"):
            raise ContractError("Riga mancante: non va eseguita")
        trains, duration, problem, provenance = load_trains(item, spec, folder)
        if problem:
            definitive = problem in DEFINITIVE
            json_safe.write_json(folder / "analysis.json", {"task": task, "phase": item["phase"], "state": problem,
                                                            "provenance": provenance})
            cohort_task.update_status(folder, state=problem, finished_utc=utc(),
                                      reason=None if definitive else "controllo del raw fallito",
                                      wall_seconds=time.monotonic() - started, peak_rss_mb=peak_rss_mb())
            return 0 if definitive else 3
        result = measure_task(item, trains, duration, spec, folder)
        result.update(task=task, phase=item["phase"], kind=item["kind"], state=ANALYZED,
                      raw_provenance=provenance, finished_utc=utc(),
                      measurement_path=("v4.2: compare_extract.measure_both (job 147140/147745); v4.3: "
                                        "misura_v43.BackendV43 (stesso backend, solo eventi v4.3)"),
                      peak_rss_mb=peak_rss_mb())
        json_safe.write_json(folder / "analysis.json", result)
        cohort_task.update_status(folder, state=ANALYZED, reason=None, finished_utc=utc(),
                                  wall_seconds=time.monotonic() - started, peak_rss_mb=peak_rss_mb())
        return 0
    except Exception:
        cohort_task.update_status(folder, state="crash_review_required", reason=traceback.format_exc(),
                                  finished_utc=utc(), wall_seconds=time.monotonic() - started,
                                  peak_rss_mb=peak_rss_mb())
        traceback.print_exc()
        return 3


# ------------------------------------------------------------------------ gate
def _close(observed, expected, tol):
    if expected is None or observed is None:
        return expected is None and observed is None
    return bool(np.isfinite(float(observed)) and np.isclose(float(observed), float(expected),
                                                           rtol=tol["rtol"], atol=tol["atol"]))


def compare_reference(analysis, status, reference, tol):
    """Riproduzione esatta della misura v4.2 e ufficiale del riferimento (stato, ancore, tempi, statistiche)."""
    problems, details = [], {}
    if status.get("state") != ANALYZED:
        problems.append("task non completato: " + str(status.get("state")))
    m = analysis.get("measurements") or {}
    for label in ("v42", "originale"):
        record, ref = m.get(label) or {}, reference[label]
        if record.get("state") != ref.get("state"):
            problems.append("%s: stato %s invece di %s" % (label, record.get("state"), ref.get("state")))
        ref_f, obs_f = ref.get("features") or {}, record.get("features") or {}
        for name in sorted(set(ref_f) | set(obs_f)):
            ok = _close(obs_f.get(name), ref_f.get(name), tol)
            details[label + "/" + name] = {"expected": ref_f.get(name), "observed": obs_f.get(name), "ok": ok}
            if not ok:
                problems.append(label + ": statistica diversa " + name)
    v42, ref = m.get("v42") or {}, reference["v42"]
    burst = v42.get("burst") or {}
    if burst.get("anchored") != ref.get("anchored"):
        problems.append("v42: numero di ancore diverso (%s invece di %s)" % (burst.get("anchored"), ref.get("anchored")))
    times = burst.get("times_s") or []
    if len(times) != len(ref["times_s"]) or not np.allclose(np.sort(times), np.sort(ref["times_s"]), rtol=0,
                                                            atol=tol["burst_times_atol_s"]):
        problems.append("v42: tempi dei burst diversi")
    heights = burst.get("heights") or []
    if len(heights) != len(ref.get("heights") or []) or not np.allclose(heights, ref.get("heights") or [],
                                                                       rtol=tol["rtol"], atol=tol["atol"]):
        problems.append("v42: altezze dei burst diverse")
    if (m.get("originale") or {}).get("detected") != reference["originale"].get("detected"):
        problems.append("originale: numero di picchi diverso")
    return {"ok": not problems, "problems": problems, "details": details}


def reproduction(output, spec, items):
    tol = spec["reproduction_tolerance"]
    refs = {t["task"]: t["reference"] for t in spec["phase1"]["tasks"]}
    if any(x["phase"] == 2 for x in items):
        refs.update({r["task"]: r["reference"] for r in load_rows(spec) if not r["missing"]})
    out = {}
    for item in items:
        folder = task_folder(output, item)
        out[item["task"]] = compare_reference(read(folder / "analysis.json", {}), read(folder / "status.json", {}),
                                              refs[item["task"]], tol)
    return out


# --------------------------------------------------------------------- pool
def run_group(output, items, spec, deadline, stopped):
    output = Path(output)
    by_task = {x["task"]: x for x in items}

    def command(task, item):
        return [sys.executable, "-B", "-u", HERE / "rimisura.py", "--output", output, "--worker", task]

    def on_event(task, result):
        folder = task_folder(output, by_task[task])
        json_safe.write_json(folder / "pool_result.json", task_pool.safe_event(result))
        current = read(folder / "status.json", {})
        if current.get("state") not in DEFINITIVE + TECHNICAL + (ANALYZED,):
            if result["state"] in NOT_RUN:
                state = result["state"]
            elif result["state"] == "timeout" and result.get("reason") == "limite globale del job":
                state = "interrupted"
            else:
                state = {"timeout": "timeout_review_required", "failed": "crash_review_required"}.get(
                    result["state"], "interrupted")
            cohort_task.update_status(folder, state=state, reason=task_pool.safe_event(result))
        print(task + ": " + result["state"], flush=True)

    workers = min(int(spec["resources"]["workers"]), task_pool.environment_workers(1))
    return task_pool.run_pool([(x["task"], x) for x in items], command, output / "pool_logs",
                              workers=workers, per_task_timeout=spec["per_task_walltime_s"],
                              deadline=deadline, stop=stopped, on_event=on_event)


def _interim_report(output, spec):
    try:
        import report_v43
        report_v43.generate(output, spec)
    except Exception:
        print("Report intermedio non riuscito:\n" + traceback.format_exc(), file=sys.stderr, flush=True)


def execute(output, spec, deadline, stopped):
    output = Path(output)
    plan = prepare(output, spec)
    phase2_state = {"state": "non_avviata", "reason": None}
    json_safe.write_json(output / "fase2_stato.json", phase2_state)
    first = [x for x in plan if x["phase"] == 1]
    print("FASE 1: %d tracce (v4.2 + v4.3)" % len(first), flush=True)
    run_group(output, first, spec, deadline, stopped)
    comparisons = reproduction(output, spec, first)
    json_safe.write_json(output / "fase1_riproduzione.json", comparisons)
    ok1 = len(comparisons) == len(first) and all(c["ok"] for c in comparisons.values())
    json_safe.write_json(output / "fase1_controllo.json", {"ok": ok1, "n": len(comparisons),
                                                           "riprodotti": sum(c["ok"] for c in comparisons.values())})
    if not ok1:
        phase2_state.update(state="non_avviata", reason="controllo della fase 1 fallito")
        json_safe.write_json(output / "fase2_stato.json", phase2_state)
        raise ContractError("Fase 1: misura v4.2 non riprodotta; numeri v4.3 non usati, fase 2 non avviata")
    _interim_report(output, spec)
    if stopped() or time.time() >= deadline:
        phase2_state.update(state="non_avviata", reason="stop o scadenza prima della fase 2")
        json_safe.write_json(output / "fase2_stato.json", phase2_state)
        return 0
    second = [x for x in plan if x["phase"] == 2 and not x["missing"]]
    gate = [x for x in second if x["gate"]]
    print("FASE 2: controllo su %d righe" % len(gate), flush=True)
    phase2_state.update(state="in_corso", started_utc=utc())
    json_safe.write_json(output / "fase2_stato.json", phase2_state)
    run_group(output, gate, spec, deadline, stopped)
    comparisons = reproduction(output, spec, gate)
    json_safe.write_json(output / "fase2_riproduzione.json", comparisons)
    if not all(c["ok"] for c in comparisons.values()) or len(comparisons) != len(gate):
        phase2_state.update(state="controllo_fallito", reason="le 20 righe di controllo non riproducono v4.2")
        json_safe.write_json(output / "fase2_stato.json", phase2_state)
        raise ContractError("Fase 2: controllo v4.2 sulle 20 righe fallito; fase 2 fermata")
    rest = [x for x in second if not x["gate"]]
    print("FASE 2: %d righe solo v4.3 (in ordine fisso, a tempo)" % len(rest), flush=True)
    run_group(output, rest, spec, deadline, stopped)
    states = {x["task"]: read(task_folder(output, x) / "status.json", {}).get("state") for x in second}
    done = sum(s == ANALYZED for s in states.values())
    not_run = sum(s in NOT_RUN + ("interrupted",) or s is None for s in states.values())
    failed = [t for t, s in states.items() if s in TECHNICAL and s != "interrupted"]
    phase2_state.update(n_planned=len(second), n_analyzed=done, n_not_run=not_run, technical_failures=failed,
                        finished_utc=utc(),
                        state="completa" if done == len(second) else (
                            "parziale_stop" if stopped() else "parziale_scadenza" if not_run else "parziale_guasti"))
    json_safe.write_json(output / "fase2_stato.json", phase2_state)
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
    if failed:
        raise ContractError("Fase 2: %d righe con guasti tecnici (vedere FASE2_RIGHE.csv)" % len(failed))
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
        if not (output / "plan.json").is_file():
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
        phase2 = read(output / "fase2_stato.json", {}) if (output / "fase2_stato.json").is_file() else {}
        state = "failed_or_partial"
        if rc == 0:
            state = "complete" if phase2.get("state") == "completa" else "complete_fase2_parziale"
        status = {"state": state, "exit_code": rc, "reason": reason, "stop": stop,
                  "fase2": phase2.get("state"), "wall_seconds": time.time() - started,
                  "finished_utc": utc(), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        json_safe.write_json(output / "run_status.json", status)
        try:
            import report_v43
            report_v43.generate(output, spec)
        except Exception:
            rc = rc or 2
            status.update(state="failed_or_partial", exit_code=rc, report_error=traceback.format_exc())
            json_safe.write_json(output / "run_status.json", status)
            (output / "APRI_QUI.html").write_text(
                "<!doctype html><meta charset=\"utf-8\"><h1>Report incompleto</h1>"
                "<p>Leggere run_status.json e i log.</p>\n", encoding="utf-8", newline="\n")
        try:
            import report_v43
            report_v43.archive(output, spec)
        except Exception:
            rc = rc or 2
            status.update(state="failed_or_partial", exit_code=rc, archive_error=traceback.format_exc())
            json_safe.write_json(output / "run_status.json", status)
        finally:
            run_lock.release(output, lock["token"])
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
