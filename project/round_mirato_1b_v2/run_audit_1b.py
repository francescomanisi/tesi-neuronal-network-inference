#!/usr/bin/env python3
"""Job 1B: audit delle tracce GIA' SALVATE dal round mirato (nessun training).

Flusso (tutto sotto una cartella di output NUOVA e disgiunta dagli input):

1. guardie: la cartella di output non coincide con il run mirato o con il
   riferimento e non ne e' antenata o discendente;
2. integrita': verifica SHA256/byte delle tracce elencate in
   `manifest_paths.json`, registrando file mancanti/corrotti/cambiati;
3. audit di riproduzione (solo JSON): feature originali del piano contro le
   feature osservate, con denominatore esplicito e verifica dei conteggi del Job 1;
4. audit streaming per task: background condiviso e stabilita' per evento, con
   risultato salvato subito (`tasks/<task>/audit.json`); i dettagli completi sono
   tenuti in memoria SOLO per i rappresentanti dichiarati;
5. compromessi forma/tempi: distanza e flag ESATTI del Job 1, fronte di Pareto,
   unione dei rappresentanti, discrepanza di background su asse separato;
6. figure, rapporto, stato finale e archivio condiviso.

Exit: 0 audit pulito, 3 audit parziale con motivo, 2 errore.
"""
import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import tarfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import audit_contract as ac
import event_stability
import feature_contract as fc
import joint_tradeoff as jt
import json_safe
import plots_audit
import reproduction_audit as ra
import report_audit
import round_protocol as rp
import run_state
import shape_features as sf
import trace_audit

STAGE_DIR = "stages"
LOCK_NAME = ".audit_1b.lock"
STATUS = "audit_status.json"

# Richiesta di stop durabile inoltrata da Slurm (USR1/TERM/INT/HUP). Non uccide
# il processo: l'audit chiude il task in corso, finalizza il parziale e archivia.
_STOP = {"requested": False, "signal": None}
STOP_SIGNALS = ("SIGUSR1", "SIGTERM", "SIGINT", "SIGHUP", "SIGBREAK")


def utc():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    print("[%s] %s" % (datetime.now(timezone.utc).strftime("%H:%M:%S"), message),
          flush=True)


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class AuditError(RuntimeError):
    """Guasto tecnico dell'audit (il run esce non zero)."""


class LockContention(AuditError):
    """Un altro audit possiede la cartella di output: nessuno stato toccato."""


def assert_output_disjoint(output, round_run, reference_run):
    """La cartella di output non puo' coincidere con gli input ne' contenerli."""
    output = Path(output).resolve()
    for label, other in (("run mirato", round_run), ("riferimento", reference_run)):
        other = Path(other).resolve()
        if output == other or output in other.parents or other in output.parents:
            raise AuditError(
                "cartella di output %s non disgiunta dal %s %s: nessuna scrittura"
                % (output, label, other))
    return output


def _process_alive(pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        return False  # il lock e' pensato per l'HPC Linux; su Windows resta fail-closed
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def acquire_lock(output, recover_stale=False):
    """Lock fail-closed: un lock esistente non viene toccato senza recupero esplicito."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / LOCK_NAME
    if path.exists():
        payload = read_json(path, {}) or {}
        same_host = payload.get("host") == socket.gethostname()
        alive = _process_alive(payload.get("pid"))
        if not recover_stale:
            raise LockContention(
                "lock presente (%s): nessuno stato scritto. Usa --recover-stale-lock "
                "solo se il processo dello stesso host e' morto." % json.dumps(
                    payload, default=str))
        if not same_host or alive:
            raise LockContention(
                "lock non recuperabile (host=%s pid=%s vivo=%s): fail closed"
                % (payload.get("host"), payload.get("pid"), alive))
        quarantine = output / ("stale_lock_%s.json" % datetime.now(
            timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        quarantine.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8",
                              newline="\n")
        path.unlink()
    token = uuid_token()
    path.write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid(),
                                "token": token, "utc": utc()}, indent=2) + "\n",
                    encoding="utf-8", newline="\n")
    return token


def uuid_token():
    import uuid
    return uuid.uuid4().hex


def release_lock(output, token):
    path = Path(output) / LOCK_NAME
    if not path.is_file():
        return False
    payload = read_json(path, {}) or {}
    if payload.get("token") != token:
        return False
    path.unlink()
    return True


def write_status(output, **fields):
    payload = read_json(Path(output) / STATUS, {}) or {}
    payload.update(fields)
    payload["updated_utc"] = utc()
    json_safe.write_json(Path(output) / STATUS, payload)
    return payload


def install_signal_handlers(output):
    """Primo segnale: chiedi lo stop e finalizza; secondo: comportamento di default."""
    import signal as signal_module

    def handler(signum, _frame):
        name = getattr(signal_module.Signals(signum), "name", str(signum))
        if _STOP["requested"]:
            try:
                signal_module.signal(signum, signal_module.SIG_DFL)
            except (ValueError, OSError):
                pass
            os.kill(os.getpid(), signum)
            return
        _STOP["requested"] = True
        _STOP["signal"] = name
        try:
            run_state.write_json(Path(output) / "signal" / ("signal_%s.json" % name),
                                 {"signal": name, "utc": utc(),
                                  "note": "stop richiesto: finalizzazione parziale"})
        except Exception:
            pass
        print("[segnale] %s: chiusura ordinata e finalizzazione parziale" % name,
              file=sys.stderr, flush=True)

    for name in STOP_SIGNALS:
        signum = getattr(signal_module, name, None)
        if signum is None:
            continue
        try:
            signal_module.signal(signum, handler)
        except (ValueError, OSError, AttributeError):
            continue
    return handler


def verify_inputs(round_run, reference_run, manifest, max_hash_files=None):
    """Verifica SHA256/byte delle tracce elencate; registra ogni anomalia."""
    round_run = Path(round_run)
    reference_run = Path(reference_run)
    report = {"round_run": str(round_run), "reference_run": str(reference_run),
              "entries": [], "counts": {}, "summary": None,
              "reference_files": {}}
    declared = (manifest or {}).get("entries") or []
    traces = [item for item in declared if str(item.get("kind")) == "rate_trace.npz"]
    if max_hash_files:
        traces = traces[:int(max_hash_files)]
    counts = {}
    for item in traces:
        path = Path(str(item.get("path")))
        entry = {"task": item.get("task"), "kind": item.get("kind"),
                 "path": str(path), "declared_sha256": item.get("sha256"),
                 "declared_bytes": item.get("bytes"), "status": None,
                 "observed_sha256": None, "observed_bytes": None}
        if not path.is_file():
            entry["status"] = "missing"
        else:
            size = path.stat().st_size
            entry["observed_bytes"] = size
            digest = sha256_file(path)
            entry["observed_sha256"] = digest
            if entry["declared_sha256"] and entry["declared_sha256"] != digest:
                # Un file illeggibile/corrotto resta corrotto anche se la dimensione
                # e' diversa: l'hash dichiarato e' la prova primaria.
                entry["status"] = "corrupt"
            elif entry["declared_bytes"] is not None and int(entry["declared_bytes"]) != size:
                entry["status"] = "changed"
            elif entry["declared_sha256"]:
                entry["status"] = "ok"
            else:
                entry["status"] = "unverified_no_hash"
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        report["entries"].append(entry)
    for name in ("plan.json", "reference_features.json", "round_mirato_summary.json",
                 "shape_ranking.csv", "run_status.json", "manifest_paths.json"):
        path = round_run / name
        report["reference_files"]["round:" + name] = (
            {"present": path.is_file(),
             "sha256": sha256_file(path) if path.is_file() else None})
    for name in ("target/target.json", "target/quality_summary.json",
                 "target/reference_trace.npz", "target/quality_profiles.npz"):
        path = reference_run / name
        report["reference_files"]["reference:" + name] = (
            {"present": path.is_file(),
             "sha256": sha256_file(path) if path.is_file() else None})
    report["counts"] = counts
    report["declared_traces"] = len(traces)
    report["summary"] = (
        "%d/%d tracce verificate OK; mancanti=%d, corrotte=%d, cambiate=%d, "
        "senza hash=%d" % (counts.get("ok", 0), len(traces),
                           counts.get("missing", 0), counts.get("corrupt", 0),
                           counts.get("changed", 0),
                           counts.get("unverified_no_hash", 0)))
    return report


def _json_view_event(summary):
    """Vista JSON-safe del riassunto per evento (nessun array)."""
    return summary


def reference_artifacts(reference_run):
    """Traccia, profilo mediano ricalcolato e background del riferimento."""
    t, rate, peaks, heights = trace_audit.reference_trace(reference_run)
    artifacts = {"trace": {"t": t, "rate": rate, "burst_times": peaks,
                           "burst_heights": heights,
                           "source": str(Path(reference_run) / "target" /
                                         "reference_trace.npz")}}
    background = trace_audit.background_metrics(t, rate, peaks, label="riferimento")
    artifacts["background"] = background
    summary, detail = event_stability.event_audit(
        t, rate, peaks, heights, "riferimento", reference_median=None)
    artifacts["event"] = summary
    artifacts["detail"] = detail
    return artifacts


def audit_round(round_run, reference_run, output, deadline_minutes=None,
                max_tasks=None, max_hash_files=None, synthetic_fixture=False,
                prior_summary=None):
    """Esegue l'audit completo e restituisce il riassunto (dizionario)."""
    started = time.monotonic()
    _STOP["requested"] = False
    _STOP["signal"] = None
    deadline_minutes = (ac.RESOURCES["soft_deadline_minutes"]
                        if deadline_minutes is None else float(deadline_minutes))
    round_run = Path(round_run)
    reference_run = Path(reference_run)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / STAGE_DIR).mkdir(exist_ok=True)
    plan = read_json(round_run / "plan.json")
    if not isinstance(plan, dict) or not plan.get("tasks"):
        raise AuditError("plan.json assente o senza task in " + str(round_run))
    version = read_json(round_run / "run_status.json", {}) or {}
    if synthetic_fixture:
        synthetic = True
    elif version.get("synthetic_fixture") is None:
        synthetic = None
    else:
        synthetic = bool(version.get("synthetic_fixture"))
    summary = {
        "audit": ac.AUDIT_NAME, "state": "started", "started_utc": utc(),
        "inputs": {"round_run": str(round_run), "reference_run": str(reference_run),
                   "output": str(output),
                   "synthetic_fixture": synthetic,
                   "round_run_state": version.get("state"),
                   "plan_tasks": len(plan["tasks"])},
        "partial": False, "partial_reasons": [], "counts": {},
    }
    if synthetic is None:
        summary["partial"] = True
        summary["partial_reasons"].append(
            "il run non dichiara se e' sintetico o reale: il rapporto lo dice "
            "esplicitamente invece di presentarlo come misura reale")
    json_safe.write_json(output / "audit_summary.json", summary)
    manifest = read_json(round_run / "manifest_paths.json", {})
    integrity = verify_inputs(round_run, reference_run, manifest,
                              max_hash_files=max_hash_files)
    summary["integrity"] = integrity
    json_safe.write_json(output / "integrity_report.json", integrity)
    for entry in integrity["entries"]:
        if entry["status"] not in ("ok", "unverified_no_hash"):
            summary["partial"] = True
            summary["partial_reasons"].append(
                "input %s: %s" % (entry["task"], entry["status"]))
    log("integrita': " + integrity["summary"])

    reference = reference_artifacts(reference_run)
    summary["reference"] = {"background_state": reference["background"]["state"],
                            "event_state": reference["event"]["state"],
                            "epochs_recomputed": reference["event"].get(
                                "n_epochs_with_recomputed_profile")}

    log("audit di riproduzione (JSON)")
    reproduction = ra.audit_round(round_run, output, prior_summary=prior_summary,
                                  max_tasks=max_tasks)
    summary["reproduction"] = reproduction["summary"]
    summary["reproduction_examples"] = reproduction["examples"]
    json_safe.write_json(output / "reproduction_summary.json",
                         reproduction["summary"])
    json_safe.write_json(output / "reproduction_examples.json",
                         reproduction["examples"])

    tasks = plan["tasks"]
    if max_tasks:
        tasks = tasks[:int(max_tasks)]
    shape_rows = jt.load_shape_ranking(round_run / "shape_ranking.csv")
    reference_record = read_json(round_run / "reference_features.json", {}) or {}
    reference_flat = sf.flatten_new_features(reference_record)
    compact = []
    for plan_task in tasks:
        task = plan_task.get("task")
        features_json = ra.read_json(round_run / "features" / (str(task) + ".json"))
        screening = (features_json or {}).get("screening_error") or {}
        temporal_value, missing = jt.temporal_max(screening)
        shape_row = shape_rows.get(task, {})
        shape_distance = shape_row.get("shape_distance")
        shape_source = shape_row.get("source") if shape_distance is not None else None
        if shape_distance is None:
            flat = (features_json or {}).get("flat") or {}
            shape_distance, _missing_shape = jt.distance_from_flat(flat, reference_flat)
            if shape_distance is not None:
                shape_source = "ricalcolata_da_flat"
        compact.append({
            "task": task, "group_label": rp.group_label(plan_task),
            "stratum": plan_task.get("stratum"), "state": (
                (features_json or {}).get("state", "missing_features_json")),
            "shape_distance": shape_distance, "shape_source": shape_source,
            "shape_rank": shape_row.get("rank"),
            "temporal_max": temporal_value,
            "temporal_per_feature": {name: screening.get(name)
                                     for name in fc.FEATURES_4},
        })
    prior = prior_summary if prior_summary is not None else read_json(
        round_run / "round_mirato_summary.json", {})
    provisional = jt.evaluate(compact, shape_rows, prior_summary=prior)
    union = provisional["representatives"]
    union_tasks = {item["task"]: item["reasons"] for item in union}
    summary["representatives"] = union
    json_safe.write_json(output / "representatives.json", union)
    log("rappresentanti da mostrare: %d" % len(union))

    background_rows, event_rows, background_states, event_states = [], [], {}, {}
    reference_median = reference["detail"].get("median_norm")
    examples, joint_records = {}, []
    processed = 0
    deadline_hit = False
    for index, plan_task in enumerate(tasks, start=1):
        task = plan_task.get("task")
        if _STOP["requested"]:
            stop_signal = _STOP["signal"]
            summary["partial"] = True
            summary["partial_reasons"].append(
                "stop richiesto dal segnale %s: analizzati %d/%d task"
                % (stop_signal, index - 1, len(tasks)))
            log("stop richiesto (%s): finalizzo con %d/%d task"
                % (stop_signal, index - 1, len(tasks)))
            break
        if time.monotonic() - started > deadline_minutes * 60.0:
            deadline_hit = True
            log("deadline morbida raggiunta: finalizzo con %d/%d task" % (index - 1,
                                                                         len(tasks)))
            break
        task_dir = round_run / "tasks" / str(task)
        background = trace_audit.audit_task_trace(task_dir, label=task)
        trace = None
        try:
            trace = trace_audit.load_rate_trace(task_dir)
            event_summary, event_detail = event_stability.event_audit(
                trace[0], trace[1], trace[2], trace[3], task,
                reference_median=reference_median)
        except trace_audit.TraceAuditError as exc:
            event_summary, event_detail = (
                {"label": task, "state": "missing_or_corrupt_trace",
                 "reasons": [str(exc)], "aggregate": None}, None)
        except Exception as exc:  # difesa in profondita': un task non ferma gli altri
            event_summary, event_detail = (
                {"label": task, "state": "event_audit_failed",
                 "reasons": [type(exc).__name__ + ": " + str(exc)], "aggregate": None},
                None)
        payload = {"task": task, "group_label": rp.group_label(plan_task),
                   "stratum": plan_task.get("stratum"),
                   "background": trace_audit.json_view(background),
                   "event": _json_view_event(event_summary)}
        json_safe.write_json(task_dir_output(output, task) / "audit.json", payload)
        processed += 1
        state = background.get("gap_metrics_state") or background.get("state")
        background_states[state] = background_states.get(state, 0) + 1
        event_states[event_summary.get("state")] = event_states.get(
            event_summary.get("state"), 0) + 1
        record = next((item for item in compact if item["task"] == task), None)
        if record is None:
            continue
        # Le metriche restano per tutti i task; gli array delle tracce servono
        # soltanto ai pannelli dei rappresentanti. Trattenerli per ~2000 task
        # fa crescere il processo oltre la memoria Slurm (OOM del job 144203).
        record["background"] = (background if task in union_tasks else
                                trace_audit.json_view(background))
        record["event"] = event_summary
        record["background_discrepancy"] = trace_audit.discrepancy(
            background, reference["background"])
        joint_records.append(record)
        if task in union_tasks:
            if trace is None:
                try:
                    trace = trace_audit.load_rate_trace(task_dir)
                except trace_audit.TraceAuditError:
                    trace = None
            if trace is None:
                continue
            examples[task] = {
                "trace_artifacts": {"t": trace[0], "rate": trace[1],
                                    "burst_times": trace[2],
                                    "burst_heights": trace[3]},
                "event_detail": event_detail,
            }
            record["trace_artifacts"] = examples[task]["trace_artifacts"]
            record["event_detail"] = event_detail
        if index % 250 == 0:
            log("task analizzati: %d/%d" % (index, len(tasks)))

    summary["counts"] = {
        "plan_tasks": len(plan["tasks"]), "processed": processed,
        "not_processed": len(tasks) - processed,
        "representatives_requested": len(union),
        "representatives_with_detail": len(examples),
    }
    if deadline_hit:
        summary["partial"] = True
        summary["partial_reasons"].append(
            "deadline morbida di %g minuti raggiunta: analizzati %d/%d task"
            % (deadline_minutes, processed, len(tasks)))
    summary["background"] = _background_summary(
        joint_records, reference["background"], background_states)
    summary["event"] = _event_summary(
        joint_records, reference["event"], event_states)
    json_safe.write_json(output / "background_summary.json", summary["background"])
    json_safe.write_json(output / "event_summary.json", summary["event"])

    joint = jt.evaluate(joint_records, shape_rows, prior_summary=prior,
                        background_discrepancies={
                            record["task"]: record.get("background_discrepancy")
                            for record in joint_records})
    summary["joint"] = {key: joint[key] for key in
                        ("thresholds", "denominators", "counts", "frontier",
                         "n_frontier", "representatives", "note")}
    json_safe.write_json(output / "joint_summary.json", summary["joint"])
    jt.write_rows_csv(output / "joint_rows.csv", joint["rows"])

    plots_audit.write_flat_csv(output / "per_task_audit.csv", joint_records)
    manifest_out = {
        "note": ("manifesto degli input letti e delle tracce verificate; i "
                 "percorsi sono immutabili e di sola lettura"),
        "round_run": str(round_run), "reference_run": str(reference_run),
        "entries": integrity["entries"], "reference_files": integrity[
            "reference_files"],
    }
    json_safe.write_json(output / "manifest_paths.json", manifest_out)

    log("figure")
    figures = plots_audit.make_all(output, joint_records, joint,
                                   reference, examples,
                                   histograms=(summary["reproduction"] or {}).get(
                                       "feature_error_histograms"))
    summary["figures"] = figures
    for item in figures.get("skipped_details") or []:
        summary["partial"] = True
        summary["partial_reasons"].append(
            "figura %s non resa: %s" % (item.get("figure_id"), item.get("reason")))
    if figures.get("spec_problems"):
        summary["partial"] = True
        summary["partial_reasons"].append(
            "problemi di specifica nelle figure: %d" % figures["spec_problems"])
    summary["states"] = {"background": background_states, "event": event_states}
    summary["stop_signal"] = _STOP["signal"]
    summary["processed_tasks"] = [
        record["task"] for record in joint_records]
    summary["finished_utc"] = utc()
    summary["wall_seconds"] = float(time.monotonic() - started)
    summary["state"] = "completed_for_review"
    summary["exit_code"] = 3 if summary["partial"] else 0
    json_safe.write_json(output / "audit_summary.json", summary)
    return summary


def task_dir_output(output, task):
    path = Path(output) / "tasks" / str(task)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _median(values):
    array = np.asarray([np.nan if value is None else value for value in values],
                       dtype=float)
    finite = array[np.isfinite(array)]
    return float(np.median(finite)) if finite.size else None


def _background_summary(records, reference_background, states):
    by_group = {}
    for record in records:
        background = record.get("background") or {}
        bucket = by_group.setdefault(record["group_label"],
                                     {"duty": [], "gap": [], "low": [], "n": 0,
                                      "n_gap_ok": 0})
        bucket["n"] += 1
        if background.get("gap_metrics_state") == "ok":
            bucket["n_gap_ok"] += 1
            bucket["duty"].append(background.get("duty_fraction"))
            bucket["gap"].append(background.get("gap_median_over_peak"))
            bucket["low"].append(background.get("gap_fraction_below_low_threshold"))
    output = {"states": states,
              "reference_state": reference_background.get("state"),
              "reference_duty_fraction": reference_background.get("duty_fraction"),
              "reference_gap_duration_s": reference_background.get("gap_duration_s"),
              "reference_gap_median_over_peak": reference_background.get(
                  "gap_median_over_peak"),
              "reference_gap_metrics_state": reference_background.get(
                  "gap_metrics_state"),
              "by_group": {}}
    for group, bucket in by_group.items():
        output["by_group"][group] = {
            "n": bucket["n"], "n_gap_ok": bucket["n_gap_ok"],
            "duty_fraction_median": _median(bucket["duty"]),
            "gap_median_over_peak_median": _median(bucket["gap"]),
            "gap_fraction_below_low_threshold_median": _median(bucket["low"]),
        }
    return output


def _event_summary(records, reference_event, states):
    by_group = {}
    for record in records:
        event = record.get("event") or {}
        aggregate = event.get("aggregate") or {}
        bucket = by_group.setdefault(record["group_label"],
                                     {"n": 0, "n_profiles": 0, "epochs": [],
                                      "reverb": [], "n_with_reverb": 0,
                                      "rmse": []})
        bucket["n"] += 1
        epochs = event.get("n_epochs_with_recomputed_profile")
        if epochs:
            bucket["n_profiles"] += 1
            bucket["epochs"].append(epochs)
            count = (aggregate.get("median_profile_reverb") or {}).get("count")
            bucket["reverb"].append(count)
            bucket["n_with_reverb"] += int(bool(count))
            bucket["rmse"].append(
                (aggregate.get("event_rmse_vs_reference") or {}).get("median"))
    output = {"states": states,
              "reference_epochs": reference_event.get(
                  "n_epochs_with_recomputed_profile"),
              "reference_median_reverb_count": (
                  (reference_event.get("aggregate") or {}).get(
                      "median_profile_reverb") or {}).get("count"),
              "by_group": {}}
    for group, bucket in by_group.items():
        output["by_group"][group] = {
            "n": bucket["n"], "n_profiles": bucket["n_profiles"],
            "epochs_median": _median(bucket["epochs"]),
            "reverb_count_median": _median(bucket["reverb"]),
            "n_with_reverb": bucket["n_with_reverb"],
            "event_rmse_median": _median(bucket["rmse"]),
        }
    return output


def diagnostic_archive(output, text):
    """Diagnostica durabile con il traceback e gli output parziali."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "round_mirato_1b_diagnostica.tar.gz"
    trace_path = output / "DIAGNOSTICA.txt"
    trace_path.write_text(text, encoding="utf-8", newline="\n")
    with tarfile.open(path, "w:gz") as tar:
        tar.add(trace_path, arcname=str(output.name) + "/DIAGNOSTICA.txt")
        for name in ("audit_summary.json", "integrity_report.json",
                     "reproduction_summary.json", "AUDIT_1B.md"):
            item = output / name
            if item.is_file():
                tar.add(item, arcname=str(output.name) + "/" + name)
    return path


def finalize(output, summary, token):
    """Stato finale PRIMA dell'archivio, poi archivio condiviso."""
    output = Path(output)
    run_state.write_json(output / STATUS, summary)
    run_state.write_json(output / "job_exit.json", {
        "exit_code": int(summary.get("exit_code") or 0),
        "state": summary.get("state"), "partial": bool(summary.get("partial")),
        "utc": utc()})
    report_path = report_audit.write_report(output, summary)
    archive = None
    try:
        archive = report_audit.shareable_archive(output)
        archive_state = "built"
    except Exception as exc:
        archive_state = "failed: " + type(exc).__name__ + ": " + str(exc)
    payload = read_json(output / STATUS, {}) or {}
    payload.update({"archive": str(archive) if archive else None,
                    "archive_state": archive_state,
                    "report": str(report_path)})
    payload["updated_utc"] = utc()
    run_state.write_json(output / STATUS, payload)
    release_lock(output, token)
    return {"status": output / STATUS, "job_exit": output / "job_exit.json",
            "report": report_path, "archive": archive, "archive_state": archive_state}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-run", default=ac.DEFAULT_ROUND_RUN)
    parser.add_argument("--reference-run", default=ac.DEFAULT_REFERENCE_RUN)
    parser.add_argument("--output", required=True)
    parser.add_argument("--deadline-minutes",
                        default=ac.RESOURCES["soft_deadline_minutes"], type=float)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--max-hash-files", type=int, default=None)
    parser.add_argument("--synthetic-fixture", action="store_true")
    parser.add_argument("--recover-stale-lock", action="store_true")
    parser.add_argument("--prior-summary", default=None)
    args = parser.parse_args(argv)
    output = Path(args.output)
    try:
        output = assert_output_disjoint(output, args.round_run, args.reference_run)
    except AuditError as exc:
        print("GUARDIA: " + str(exc), file=sys.stderr)
        return 2
    token = None
    try:
        token = acquire_lock(output, recover_stale=args.recover_stale_lock)
    except LockContention as exc:
        print("LOCK: " + str(exc), file=sys.stderr)
        return 2
    install_signal_handlers(output)
    try:
        prior = read_json(args.prior_summary) if args.prior_summary else None
        summary = audit_round(args.round_run, args.reference_run, output,
                              deadline_minutes=args.deadline_minutes,
                              max_tasks=args.max_tasks,
                              max_hash_files=args.max_hash_files,
                              synthetic_fixture=args.synthetic_fixture,
                              prior_summary=prior)
        result = finalize(output, summary, token)
        token = None
        print("Rapporto: " + str(result["report"]))
        print("Archivio: %s (%s)" % (result["archive"], result["archive_state"]))
        return int(summary.get("exit_code") or 0)
    except Exception:
        text = traceback.format_exc()
        try:
            archive = diagnostic_archive(output, text)
        except Exception:
            archive = None
        try:
            existing = read_json(output / STATUS, {}) or {}
            if existing.get("state") != "completed_for_review":
                existing.update({"state": "failed", "exit_code": 2,
                                 "exception": text[-4000:], "failed_utc": utc(),
                                 "diagnostic_archive": (str(archive) if archive
                                                        else None)})
                run_state.write_json(output / STATUS, existing)
                run_state.write_json(output / "job_exit.json",
                                     {"exit_code": 2, "state": "failed",
                                      "utc": utc()})
        except Exception:
            pass
        if token:
            release_lock(output, token)
        print(text, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
