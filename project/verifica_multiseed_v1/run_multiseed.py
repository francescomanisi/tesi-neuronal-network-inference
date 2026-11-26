#!/usr/bin/env python3
"""Verifica multi-seme: robustezza a vettore di parametri FISSO (nessun training).

Flusso (tutto sotto `<run>` NUOVO e disgiunto da piano/riferimento/audit):

1. guardie di disgiunzione, lock esclusivo del run, provenienza di resume;
2. selezione per ID ESATTO delle 3 configurazioni dal piano reale, piano dei semi
   deterministico (10 coppie nuove appaiate + 1 replay) e piano immutabile dei 33
   task; `dry-plan` possibile in sola lettura prima di ogni simulazione;
3. preparazione idempotente dei task (theta + SEMI, durata 200.1 s) e
   risimulazione con `ppc_worker --drop-raw` tramite `pool_runner` (pool reale,
   timeout per task, deadline globale, stop su segnale);
4. feature nuove e metriche multi-seme in STREAMING (background, per-evento,
   riverberazioni, distanza di forma), senza trattenere le tracce complete;
5. figure, rapporto con etichette corrette e archivio condivisibile; le tracce
   compresse restano sul run con un manifest esplicito.

Exit: 0 pulito, 3 parziale con motivo, 2 errore.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import socket
import sys
import tarfile
import time
import traceback
import uuid

import numpy as np

import config_selection as cs
import feature_contract as fc
import multiseed_analysis as ma
import multiseed_protocol as mp
import json_safe
import round_protocol as rp
import run_state
import seed_plan as sp
import shape_features as sf

ANALYSIS_SEED = 2026093003
EXIT_OK, EXIT_ERROR, EXIT_PARTIAL = 0, 2, 3
FINISHED_STATES = ("finished", "completed_for_review", "partial_for_review")
TASK_SUBDIR = "tasks"
FEATURE_SUBDIR = "features"
LOG_SUBDIR = "logs"
ARCHIVE_NAME = "report_multiseed_da_condividere.tar.gz"
DIAGNOSTIC_NAME = "report_multiseed_diagnostica.tar.gz"
LOCK_NAME = ".verifica_multiseed.lock"
EXPECTED_DURATION_S = 200.1
TERMINAL_STATES = ("analyzed", "insufficient_bursts", "early_stopped",
                   "simulation_error", "simulator_empty_return", "duration_mismatch",
                   "duration_contract_mismatch", "missing_features",
                   "features_out_of_domain")
PREPARE_CALL = "data_utils.fill_params_dict(params_sim, frame, prior_dict, 1)"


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


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      default=str)


def _matplotlib_available():
    try:
        import matplotlib  # noqa: F401
        return True
    except ImportError:
        return False


def automind():
    """Import nell'ordine richiesto da AutoMIND (brian2, sim, poi utils)."""
    import brian2  # noqa: F401
    from automind.sim import b2_interface, runners  # noqa: F401
    from automind.utils import analysis_utils, data_utils
    import quality_core
    return {"compute": analysis_utils.compute_summary_features,
            "quality": quality_core.analyze, "data_utils": data_utils,
            "second_unit": brian2.second}


class RunLockError(RuntimeError):
    """Contesa, lock non recuperabile o recupero non autorizzato."""


class ResumeRefused(RuntimeError):
    """Resume rifiutato: le provenance del run non corrispondono a questo input."""


def process_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class RunLock:
    def __init__(self, run, token, payload, path):
        self.run = Path(run)
        self.token = token
        self.payload = dict(payload)
        self.path = Path(path)
        self.released = False

    def owned(self):
        current = read_json(self.path, {}) or {}
        return isinstance(current, dict) and current.get("token") == self.token

    def release(self):
        if self.released:
            return False
        self.released = True
        if not self.owned():
            return False
        try:
            os.unlink(self.path)
        except OSError:
            return False
        return True

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.release()
        return False


def acquire_lock(run, recover_stale=False):
    run = Path(run)
    path = run / LOCK_NAME
    host = socket.gethostname()
    payload = {"token": uuid.uuid4().hex, "pid": os.getpid(), "host": host,
               "created_utc": utc(), "run": str(run.resolve())}
    recoveries = 0
    while True:
        try:
            descriptor = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            previous = read_json(path, {}) or {}
            previous_host = previous.get("host")
            previous_pid = previous.get("pid")
            if previous_host != host:
                raise RunLockError(
                    "lock di un ALTRO host (%r, pid %r): fail closed, non tocco il "
                    "lock." % (previous_host, previous_pid))
            if process_alive(previous_pid):
                raise RunLockError(
                    "lock attivo dello stesso host (pid %r): un'altra sottoposizione "
                    "sta girando." % previous_pid)
            if not recover_stale:
                raise RunLockError(
                    "lock dello stesso host con pid %r non vivo: recupero NON "
                    "autorizzato (usa --recover-stale-lock)." % previous_pid)
            recoveries += 1
            if recoveries > 1:
                raise RunLockError("contesa durante il recupero del lock stantio")
            quarantine = run / (LOCK_NAME + ".stale_%s" % datetime.now(
                timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
            os.replace(path, quarantine)
            payload["stale_lock_quarantined"] = str(quarantine)
            payload["stale_lock_previous"] = previous
            log("lock stantio messo in quarantena: " + str(quarantine))
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
        return RunLock(run, payload["token"], payload, path)


def assert_run_disjoint(run, reference_run, source_plan=None, audit_run=None):
    """Il run non puo' intersecare riferimento, piano sorgente ne' run di audit."""
    run = Path(run).resolve()
    reference = Path(reference_run).resolve()
    if run == reference or run in reference.parents or reference in run.parents:
        raise ValueError("cartella del run non disgiunta dal riferimento: " + str(run))
    if source_plan is not None:
        plan_path = Path(source_plan).resolve()
        plan_dir = plan_path.parent
        if run == plan_dir or run in plan_dir.parents or plan_dir in run.parents:
            raise ValueError("cartella del run non disgiunta dal piano sorgente: "
                             + str(run))
    if audit_run is not None:
        audit = Path(audit_run).resolve()
        if run == audit or run in audit.parents or audit in run.parents:
            raise ValueError("cartella del run non disgiunta dal run di audit: "
                             + str(run))
    return {"run": str(run), "reference_run": str(reference)}


# --------------------------------------------------------------------------- #
# Fingerprint di provenienza
# --------------------------------------------------------------------------- #
CODE_SUFFIXES = (".py", ".json", ".md", ".sh", ".slurm", ".txt", ".csv")


def code_fingerprint(code_dir):
    code_dir = Path(code_dir)
    files = {}
    for path in sorted(code_dir.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.suffix in CODE_SUFFIXES or path.name == "SHA256SUMS":
            files[path.relative_to(code_dir).as_posix()] = sha256_file(path)
    return {"dir": str(code_dir.resolve()), "files": files, "n_files": len(files),
            "sha256": hashlib.sha256(canonical(files).encode("utf-8")).hexdigest()}


def resume_fingerprint(reference_fingerprint, params_path, prior_sha256, bounds,
                       code, protocol_sha256, plan_sha256, source_plan_sha256):
    params_path = Path(params_path)
    payload = {
        "reference_inputs_sha256": reference_fingerprint["sha256"],
        "params": ({"path": str(params_path.resolve()), "sha256": sha256_file(
            params_path)} if params_path.is_file() else {"path": str(params_path),
                                                         "sha256": None}),
        "prior_sha256": prior_sha256,
        "prior_bounds_sha256": hashlib.sha256(
            canonical(np.asarray(bounds, dtype=float).tolist()).encode("utf-8")
        ).hexdigest(),
        "code_sha256": code["sha256"], "code_files": code["files"],
        "code_dir": code["dir"], "protocol_sha256": protocol_sha256,
        "plan_sha256": plan_sha256, "source_plan_sha256": source_plan_sha256,
    }
    payload["sha256"] = hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()
    return payload


def verify_resume(run, plan, reference_fingerprint, fingerprint):
    """Il resume deve trovare piano, input, parametri, prior, codice e protocollo uguali.

    L'hash del piano esistente viene RICALCOLATO dal contenuto: il campo `sha256`
    memorizzato non viene mai creduto sulla parola.
    """
    run = Path(run)
    existing = read_json(run / "plan.json")
    if existing is None:
        return {"state": "fresh"}
    problems = []
    recomputed_existing = plan_hash(existing)
    if existing.get("sha256") and existing.get("sha256") != recomputed_existing:
        problems.append("il campo sha256 del piano esistente non corrisponde al suo "
                        "contenuto: piano alterato (%s invece di %s)"
                        % (existing.get("sha256"), recomputed_existing))
    if recomputed_existing != plan.get("sha256"):
        problems.append("piano diverso: sha256 ricostruito %s invece di %s" % (
            recomputed_existing, plan.get("sha256")))
    if existing.get("reference_run_fingerprint_sha256") != reference_fingerprint["sha256"]:
        problems.append("fingerprint degli input di riferimento diverso")
    stored = read_json(run / "resume_fingerprint.json")
    if stored is None:
        problems.append("provenance di resume assente (resume_fingerprint.json)")
    else:
        for key in ("reference_inputs_sha256", "params", "prior_sha256",
                    "prior_bounds_sha256", "code_sha256", "protocol_sha256",
                    "plan_sha256", "source_plan_sha256"):
            if stored.get(key) != fingerprint.get(key):
                problems.append("resume fingerprint diverso per %s" % key)
        if stored.get("sha256") != fingerprint.get("sha256"):
            problems.append("sha256 del fingerprint di resume diverso")
    if problems:
        raise ResumeRefused("resume rifiutato: " + "; ".join(problems))
    return {"state": "resume", "plan_sha256": existing.get("sha256"),
            "resume_fingerprint_sha256": fingerprint["sha256"]}


def verify_original_params(source_run, params_path):
    source = Path(source_run) / "resume_fingerprint.json"
    original = read_json(source, {}) or {}
    expected = (original.get("params") or {}).get("sha256")
    observed = sha256_file(params_path)
    if not expected or expected != observed:
        raise RuntimeError("parametri del simulatore non verificati contro il round "
                           "originale: resume_fingerprint.json assente o hash diverso")
    return {"source": str(source), "source_sha256": sha256_file(source),
            "expected_sha256": expected, "observed_sha256": observed, "match": True}


def archive_previous_attempts(pending, tasks_dir, run):
    """Preserva gli output/log di un tentativo precedente prima di rieseguire.

    Solo per i task che verranno ritentati: nessun risultato finito viene toccato.
    I file vengono spostati in `attempts/<task>/<utc>/` con un indice JSON.
    """
    run = Path(run)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archived = []
    for item in pending:
        folder = Path(tasks_dir) / item["task"]
        if not folder.is_dir():
            continue
        names = [name for name in ("status.json", "analysis.json", "metrics.json",
                                   "timeout.json", "worker.log", "rate_trace.npz")
                 if (folder / name).is_file()]
        log_path = Path(run) / LOG_SUBDIR / (str(item["task"]) + ".log")
        if not names and not log_path.is_file():
            # Nessuna prova di un tentativo precedente (solo file di
            # preparazione): non c'e' nulla da preservare.
            continue
        target = run / "attempts" / item["task"] / stamp
        target.mkdir(parents=True, exist_ok=True)
        moved = []
        for name in names:
            os.replace(folder / name, target / name)
            moved.append(name)
        if log_path.is_file():
            os.replace(log_path, target / (str(item["task"]) + ".log"))
            moved.append("logs/" + str(item["task"]) + ".log")
        json_safe.write_json(target / "attempt_index.json",
                             {"task": item["task"], "archived_utc": utc(),
                              "files": moved,
                              "note": ("tentativo precedente preservato prima della "
                                       "riesecuzione; nessun risultato finito e' "
                                       "stato toccato")})
        archived.append({"task": item["task"], "archive": str(target),
                         "files": moved})
    if archived:
        log("tentativi precedenti archiviati: %d" % len(archived))
    return archived


def archive_previous_stop(run):
    run = Path(run)
    stop_path = run / run_state.SIGNAL_DIR / run_state.STOP_REQUEST
    previous = run_state.stop_request(run)
    if previous is None:
        return None
    archive = run / run_state.SIGNAL_DIR / ("stop_request_ack_%s.json" % datetime.now(
        timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    os.replace(stop_path, archive)
    log("richiesta di stop precedente archiviata: " + str(archive))
    return {"archived": str(archive), "previous": previous}


# --------------------------------------------------------------------------- #
# Piano immutabile
# --------------------------------------------------------------------------- #
def plan_hash(plan):
    payload = {key: value for key, value in plan.items()
               if key not in ("sha256", "created_utc")}
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


def build_plan(run, source_plan_path, source_plan, configs, provenance, pairs, tasks,
               reference_run, reference_fingerprint, protocol_sha256,
               audit_run=None):
    plan = {
        "protocol": mp.PROTOCOL_NAME,
        "protocol_sha256": protocol_sha256,
        "source_plan": str(Path(source_plan_path).resolve()),
        "source_plan_sha256": sha256_file(source_plan_path),
        "source_plan_declared_sha256": source_plan.get("sha256"),
        "source_plan_protocol": source_plan.get("protocol"),
        "reference_run": str(Path(reference_run).resolve()),
        "reference_run_fingerprint_sha256": reference_fingerprint["sha256"],
        "audit_run": str(Path(audit_run).resolve()) if audit_run else None,
        "created_utc": utc(),
        "selection": provenance,
        "configurations": [{
            "task": config["task"], "role": config["role"], "reason": config["reason"],
            "theta_sha256": config["theta_sha256"],
            "random_seed": config["random_seed"],
            "batch_seed": config["batch_seed"],
            "sigma": config.get("sigma"), "group": config.get("group"),
            "stratum": config.get("stratum"),
        } for config in configs],
        "seed_pairs": pairs,
        "seed_design": dict(mp.SEED_DESIGN),
        "tasks": tasks,
        "counts": {
            "total": len(tasks),
            "new": sum(1 for item in tasks if item["label"] == "new"),
            "replay": sum(1 for item in tasks if item["label"] == "replay"),
            "per_configuration": {config["task"]: 11 for config in configs},
        },
        "thresholds": dict(mp.THRESHOLDS),
        "analysis": dict(mp.ANALYSIS),
    }
    plan["sha256"] = plan_hash(plan)
    return plan


def write_plan(run, plan):
    json_safe.write_json(Path(run) / "plan.json", plan)
    (Path(run) / "plan_sha256.txt").write_text(
        plan["sha256"] + "  plan.json\n", encoding="utf-8", newline="\n")
    json_safe.write_json(Path(run) / "seed_pairs.json",
                         {"generator_seed": mp.SEED_DESIGN["generator_seed"],
                          "pairs": plan["seed_pairs"],
                          "collisions": "nessuna (verificato in validate_tasks)"})


def stage(run, name, **payload):
    """Checkpoint durabile di stadio: sopravvive a un kill e resta nel run."""
    payload["utc"] = utc()
    return run_state.write_stage_status(run, name, payload)


# --------------------------------------------------------------------------- #
# Preparazione dei task (idempotente) e verifica dei semi
# --------------------------------------------------------------------------- #
def prepared_duration_seconds(params_run, second_unit=None):
    settings = (params_run or {}).get("params_settings") or {}
    if "sim_time" not in settings:
        return None, "params_settings.sim_time assente"
    value = settings["sim_time"]
    if hasattr(value, "units"):
        if second_unit is None:
            return None, ("sim_time e' una quantita' brian2 e l'unita' 'second' non "
                          "e' disponibile")
        try:
            return float(value / second_unit), None
        except Exception as exc:
            return None, "sim_time/second non convertibile: " + type(exc).__name__
    try:
        return float(value), None
    except (TypeError, ValueError):
        return None, "sim_time non numerico: " + repr(value)


def prepare_tasks(tasks, tasks_dir, params_path, prior_dict, data_utils, overwrite=False,
                  second_unit=None):
    """Prepara `params_input.pickle` con la STESSA chiamata del Job 1 e i semi.

    Il riuso di un task preparato richiede un controllo di CONTENUTO: hash del
    pickle, semi effettivamente presenti nel pickle e durata. Un task il cui
    `params_input.pickle` non corrisponde al piano NON viene riusato.
    """
    import pandas as pd
    tasks_dir = Path(tasks_dir)
    with Path(params_path).open("rb") as handle:
        params_sim = pickle.load(handle)
    prepared, failures, durations = [], [], []
    for item in tasks:
        folder = tasks_dir / item["task"]
        folder.mkdir(parents=True, exist_ok=True)
        params_file = folder / "params_input.pickle"
        meta_file = folder / "task.json"
        if params_file.is_file() and meta_file.is_file() and not overwrite:
            reason = reuse_problem(params_file, meta_file, item, second_unit)
            if reason is None:
                meta = read_json(meta_file, {}) or {}
                prepared.append({**item, "reused_prepared": True,
                                 "duration_s": meta.get("observed_duration_s"),
                                 "params_input_sha256": sha256_file(params_file)})
                continue
            log("riuso rifiutato per %s: %s" % (item["task"], reason))
        try:
            frame = pd.DataFrame([dict(zip(fc.THETA_NAMES, item["theta"]))],
                                 columns=fc.THETA_NAMES)
            params_run = data_utils.fill_params_dict(params_sim, frame, prior_dict, 1)
            if isinstance(params_run, list):
                params_run = params_run[0]
            seconds, problem = prepared_duration_seconds(params_run, second_unit)
            if problem is not None or seconds is None:
                raise ValueError("contratto di durata non verificabile: " + str(problem))
            if abs(seconds - EXPECTED_DURATION_S) > 1e-6:
                raise ValueError("durata reale %.6f s invece di %.6f s"
                                 % (seconds, EXPECTED_DURATION_S))
            settings = params_run["params_settings"]
            settings["random_seed"] = int(item["random_seed"])
            seeds = {"random_seed": int(item["random_seed"])}
            if item.get("batch_seed") is not None and np.isfinite(item["batch_seed"]):
                settings["batch_seed"] = int(item["batch_seed"])
                seeds["batch_seed"] = int(item["batch_seed"])
            with params_file.open("wb") as handle:
                pickle.dump(params_run, handle, protocol=pickle.HIGHEST_PROTOCOL)
            json_safe.write_json(meta_file, {
                "state": "prepared", "task": item["task"],
                "config_task": item["config_task"], "label": item["label"],
                "role": item.get("role"), "seed_index": item.get("seed_index"),
                "seeds": seeds, "requested_duration_s": EXPECTED_DURATION_S,
                "observed_duration_s": seconds,
                "params_input_sha256": sha256_file(params_file),
                "duration_source": "params_settings.sim_time / brian2.second",
                "prepare_call": PREPARE_CALL, "prepared_utc": utc()})
            durations.append(seconds)
            prepared.append({**item, "reused_prepared": False, "duration_s": seconds})
        except Exception as exc:
            failures.append({"task": item["task"], "error": type(exc).__name__ + ": "
                             + str(exc)})
    contract = {"call": PREPARE_CALL, "rows_per_call": 1,
                "expected_duration_s": EXPECTED_DURATION_S,
                "second_unit_available": second_unit is not None,
                "n_prepared": len(prepared),
                "n_reused": sum(1 for item in prepared if item.get("reused_prepared")),
                "n_failed": len(failures), "durations_s": durations,
                "all_durations_ok": all(abs(value - EXPECTED_DURATION_S) <= 1e-6
                                        for value in durations)}
    return prepared, failures, contract


def reuse_problem(params_file, meta_file, item, second_unit=1.0):
    """Motivo per cui un task preparato NON puo' essere riusato (None se riusabile)."""
    try:
        meta = read_json(meta_file, {}) or {}
        with Path(params_file).open("rb") as handle:
            params_run = pickle.load(handle)
    except Exception as exc:
        return "pickle non leggibile: " + type(exc).__name__
    settings = (params_run or {}).get("params_settings") or {}
    expected_random = int(item["random_seed"])
    if int(settings.get("random_seed", -1)) != expected_random:
        return "random_seed nel pickle diverso dal piano"
    if item.get("batch_seed") is not None:
        if int(settings.get("batch_seed", -1)) != int(item["batch_seed"]):
            return "batch_seed nel pickle diverso dal piano"
    seconds, problem = prepared_duration_seconds(params_run, second_unit)
    if problem is not None or seconds is None:
        return "durata non verificabile: " + str(problem)
    if abs(seconds - EXPECTED_DURATION_S) > 1e-6:
        return "durata nel pickle diversa da %.6f s" % EXPECTED_DURATION_S
    recorded = meta.get("params_input_sha256")
    if recorded and recorded != sha256_file(params_file):
        return "hash del pickle diverso da quello registrato in task.json"
    if meta.get("seeds", {}).get("random_seed") != expected_random:
        return "seeds in task.json diversi dal piano"
    return None


def verify_seed_propagation(tasks, tasks_dir):
    """Verifica che il WORKER consumi davvero ENTRAMBI i semi (params_input.pickle)."""
    problems, checked = [], 0
    for item in tasks:
        folder = Path(tasks_dir) / item["task"]
        meta = read_json(folder / "task.json", {}) or {}
        seeds = meta.get("seeds") or {}
        expected = {"random_seed": int(item["random_seed"])}
        if item.get("batch_seed") is not None:
            expected["batch_seed"] = int(item["batch_seed"])
        if seeds.get("random_seed") != expected.get("random_seed"):
            problems.append("%s: random_seed non propagato" % item["task"])
        if "batch_seed" in expected and seeds.get("batch_seed") != expected["batch_seed"]:
            problems.append("%s: batch_seed non propagato" % item["task"])
        params_file = folder / "params_input.pickle"
        if not params_file.is_file():
            problems.append("%s: params_input.pickle assente" % item["task"])
            continue
        try:
            with params_file.open("rb") as handle:
                params_run = pickle.load(handle)
            settings = (params_run or {}).get("params_settings") or {}
        except Exception as exc:
            problems.append("%s: params_input.pickle non leggibile (%s)"
                            % (item["task"], type(exc).__name__))
            continue
        if int(settings.get("random_seed", -1)) != expected["random_seed"]:
            problems.append("%s: params_input random_seed diverso dal piano"
                            % item["task"])
        if "batch_seed" in expected and \
                int(settings.get("batch_seed", -1)) != expected["batch_seed"]:
            problems.append("%s: params_input batch_seed diverso dal piano"
                            % item["task"])
        recorded = meta.get("params_input_sha256")
        if recorded and recorded != sha256_file(params_file):
            problems.append("%s: params_input cambiato dopo la preparazione"
                            % item["task"])
        checked += 1
    return {"checked": checked, "problems": problems, "ok": not problems}


# --------------------------------------------------------------------------- #
# Simulazione con il vero pool
# --------------------------------------------------------------------------- #
def worker_environment(run, extra=None):
    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("MPLCONFIGDIR", str(Path(run) / "matplotlib_cache"))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if extra:
        env.update({str(key): str(value) for key, value in extra.items()})
    return env


def simulate_tasks(tasks, tasks_dir, reference_run, params_path, run, code_dir,
                   workers, per_task_walltime, deadline_epoch, env=None):
    import pool_runner
    tasks_dir = Path(tasks_dir)
    cache = tasks_dir / "_brian2_cache"
    cache.mkdir(parents=True, exist_ok=True)

    def command(task_id, item):
        folder = tasks_dir / task_id
        return [sys.executable, "-u", str(Path(code_dir) / "ppc_worker.py"),
                "--folder", str(folder),
                "--target-dir", str(Path(reference_run) / "target"),
                "--params", str(params_path),
                "--seed", str(int(item["random_seed"])),
                "--arm", item["config_task"],
                "--circuit", str(int(item["circuit"])),
                "--replicate", str(int(item["seed_index"] or 0)),
                "--cache", str(cache),
                "--analysis-seed", str(ANALYSIS_SEED),
                "--drop-raw"]

    pairs = [(item["task"], item) for item in tasks]
    return pool_runner.run_pool(pairs, command, Path(run) / LOG_SUBDIR, workers=workers,
                                per_task_timeout=float(per_task_walltime),
                                deadline_epoch=deadline_epoch,
                                env=env or worker_environment(run))


def task_state(folder):
    folder = Path(folder)
    status = read_json(folder / "status.json", {}) or {}
    analysis = read_json(folder / "analysis.json", {}) or {}
    state = analysis.get("state") or status.get("state")
    return state, status, analysis


def completed_tasks(tasks, tasks_dir):
    done, pending = [], []
    for item in tasks:
        state, _status, _analysis = task_state(Path(tasks_dir) / item["task"])
        if state in TERMINAL_STATES and (Path(tasks_dir) / item["task"] /
                                         "analysis.json").is_file():
            done.append((item["task"], state))
        else:
            pending.append(item)
    return done, pending


# --------------------------------------------------------------------------- #
# Feature nuove per task
# --------------------------------------------------------------------------- #
def reproduction_diff(features_csv, features_sim):
    """Differenza ASSOLUTA replay vs feature CSV di training (blocco SECONDARIO).

    Le feature CSV dello staging possono essere medie del centro o statistiche
    della riga: NON sono la sorgente della risimulazione originale. Il confronto
    autoritativo replay vs originale e' in `multiseed_analysis.replay_comparison`.
    """
    if not features_csv or not features_sim:
        return {"state": "non applicabile (solo righe di training risimulate)"}
    diffs = {}
    for name in fc.FEATURES_6:
        csv_value = features_csv.get(name)
        sim_value = features_sim.get(name)
        if csv_value is None or sim_value is None:
            diffs[name] = None
            continue
        diffs[name] = abs(float(sim_value) - float(csv_value))
    values = [value for value in diffs.values() if value is not None]
    return {"state": "confrontata", "per_feature_absolute_diff": diffs,
            "max_absolute_diff": float(max(values)) if values else None,
            "n_features": len(values),
            "note": ("confronto descrittivo replay vs feature originali: nessuna "
                     "promessa di uguaglianza bit a bit")}


def collect_features(tasks, tasks_dir, out):
    tasks_dir = Path(tasks_dir)
    features_dir = Path(out) / FEATURE_SUBDIR
    features_dir.mkdir(parents=True, exist_ok=True)
    records, errors = [], []
    for item in tasks:
        folder = tasks_dir / item["task"]
        state, _status, analysis = task_state(folder)
        record = {
            "task": item["task"], "config_task": item["config_task"],
            "label": item["label"], "role": item.get("role"),
            "seed_index": item.get("seed_index"), "group": item.get("group"),
            "stratum": item.get("stratum"),
            "random_seed": item.get("random_seed"),
            "batch_seed": item.get("batch_seed"), "state": state,
            "circuit": item.get("circuit"), "replicate": item.get("replicate"),
            "theta": item["theta"], "theta_sha256": item["theta_sha256"],
            "official": {name: (analysis.get("features") or {}).get(name)
                         for name in fc.FEATURES_6},
            "screening_error": analysis.get("screening_error_per_feature"),
            "worst_screening_error": analysis.get("worst_screening_error"),
            "trace_saved": analysis.get("trace_saved"),
            "burst_count": analysis.get("burst_count"),
        }
        try:
            new = sf.features_from_folder(folder, item["task"])
        except Exception as exc:
            new = {"state": "unavailable",
                   "reasons": [type(exc).__name__ + ": " + str(exc)],
                   "shape": {key: None for key in rp.SHAPE_KEYS},
                   "bands": {key: None for key in rp.BAND_KEYS},
                   "reverb": {"count": None, "positions_s": [], "heights": [],
                              "spacings_s": []},
                   "profile_available": False, "profile_source": None}
            errors.append({"task": item["task"], "error": new["reasons"][0]})
        record["new"] = new
        record["flat"] = sf.flatten_new_features(new)
        record["training_csv_reproduction_secondary"] = reproduction_diff(
            item.get("features_csv"), analysis.get("features"))
        json_safe.write_json(features_dir / (item["task"] + ".json"), record)
        records.append(record)
    return records, errors


# --------------------------------------------------------------------------- #
# Manifest, archivio e diagnostica
# --------------------------------------------------------------------------- #
def save_manifest(out, run, tasks):
    entries = []
    for item in tasks:
        folder = Path(run) / TASK_SUBDIR / item["task"]
        for name in ("rate_trace.npz", "quality_profiles.npz"):
            path = folder / name
            if path.is_file():
                entries.append({"task": item["task"], "kind": name,
                                "path": str(path.resolve()),
                                "bytes": int(path.stat().st_size),
                                "sha256": sha256_file(path)})
    payload = {"note": ("tracce compresse e profili QC conservati sul run HPC; "
                        "l'archivio condiviso NON li include per dimensione"),
               "run": str(Path(run).resolve()), "entries": entries}
    json_safe.write_json(Path(out) / "manifest_paths.json", payload)
    return payload


def build_archive(out, name):
    out = Path(out)
    archive = out / name
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(out.rglob("*")):
            if not path.is_file() or path == archive:
                continue
            if path.name.startswith(LOCK_NAME):
                # Il lock del run non fa parte del contenuto da condividere.
                continue
            if path.suffix in (".pickle", ".npz"):
                continue
            if "_brian2_cache" in path.parts or "matplotlib_cache" in path.parts:
                continue
            tar.add(path, arcname=str(Path(out.name) / path.relative_to(out)))
    return archive


def diagnostic_archive(out, text):
    out = Path(out)
    (out / "DIAGNOSTIC_TRACEBACK.txt").write_text(text, encoding="utf-8",
                                                  newline="\n")
    return build_archive(out, DIAGNOSTIC_NAME)


# --------------------------------------------------------------------------- #
# Segnali
# --------------------------------------------------------------------------- #
def request_stop_from_signal(run, name):
    run = Path(run)
    name = str(name).upper()
    run_state.record_signal(run, name)
    bare = name[3:] if name.startswith("SIG") else name
    if bare in ("TERM", "INT", "HUP", "BREAK", "USR1"):
        run_state.request_stop(run, "segnale " + name, source="signal")
    return name


def install_signal_handlers(run):
    import signal
    installed = []

    def handler(signum, _frame):
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = str(signum)
        try:
            request_stop_from_signal(run, name)
        except Exception:
            pass

    for name in ("SIGUSR1", "SIGTERM", "SIGINT", "SIGHUP", "SIGBREAK"):
        if not hasattr(signal, name):
            continue
        try:
            signal.signal(getattr(signal, name), handler)
            installed.append(name)
        except (ValueError, OSError, RuntimeError):
            continue
    return installed


# --------------------------------------------------------------------------- #
# Orchestrazione
# --------------------------------------------------------------------------- #
def execute(args, modules=None, bounds=None, env=None, plan_override=None):
    reference_run = Path(args.reference_run).resolve()
    source_plan_path = Path(args.source_plan).resolve()
    code_dir = Path(getattr(args, "code_dir", None) or Path(__file__).parent).resolve()
    try:
        disjoint = assert_run_disjoint(args.run, reference_run, source_plan_path)
    except ValueError as exc:
        log("GUARDIA: " + str(exc))
        raise
    run = Path(disjoint["run"])
    run.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(run, recover_stale=bool(getattr(args, "recover_stale_lock",
                                                       False)))
    try:
        return _run_locked(args, run, reference_run, source_plan_path, code_dir,
                           modules, bounds, env, plan_override)
    except BaseException as exc:
        text = traceback.format_exc()
        if isinstance(exc, ResumeRefused):
            try:
                json_safe.write_json(run / ("resume_refused_%s.json" % datetime.now(
                    timezone.utc).strftime("%Y%m%dT%H%M%SZ")),
                    {"state": "resume_refused", "utc": utc(), "reason": str(exc),
                     "traceback": text})
            except Exception:
                pass
            log("Resume rifiutato, run non toccato: " + str(exc))
            raise
        try:
            existing = read_json(run / "run_status.json", {}) or {}
            if existing.get("state") in FINISHED_STATES:
                # Un run gia' finalizzato NON viene sovrascritto: il guasto
                # successivo resta in un file separato.
                json_safe.write_json(run / ("failed_after_finish_%s.json" % datetime.now(
                    timezone.utc).strftime("%Y%m%dT%H%M%SZ")),
                    {"state": "failed_after_finish", "utc": utc(),
                     "previous_state": existing.get("state"), "traceback": text})
            else:
                json_safe.write_json(run / "run_status.json", {
                    "state": "failed", "failed_utc": utc(), "exit_code": EXIT_ERROR,
                    "traceback": text, "reference_run": str(reference_run)})
                run_state.write_job_exit(run, EXIT_ERROR, state="failed",
                                         extra={"diagnostic": DIAGNOSTIC_NAME})
        except Exception:
            pass
        try:
            archive = diagnostic_archive(run, text)
            log("Diagnostica salvata: " + str(archive))
        except Exception:
            log("Archivio di diagnostica non esportabile; run_status conservato")
        raise
    finally:
        log("lock rilasciato: %s" % lock.release())


def _run_locked(args, run, reference_run, source_plan_path, code_dir, modules, bounds,
                env, plan_override):
    if getattr(args, "install_signals", False):
        log("Segnali gestiti: " + ", ".join(install_signal_handlers(run)))
    started = time.monotonic()
    out = run
    modules = modules or automind()

    source_plan = cs.load_plan(source_plan_path)
    reference_fingerprint = cs.round_reference_fingerprint(reference_run)
    if reference_fingerprint["missing"]:
        raise RuntimeError("input del riferimento mancanti (staged/target): "
                           + ", ".join(reference_fingerprint["missing"]))
    prior_dict = {}
    if bounds is None:
        import prior_guard
        prior, observed, matched = prior_guard.load_prior(
            args.prior, args.prior_sha256, require_match=True)
        if not matched:
            raise RuntimeError("hash del prior non corrispondente: " + observed)
        prior_validation = prior_guard.validate_prior(prior)
        bounds = prior_validation["minmax"]
        prior_dict = getattr(prior, "as_dict", {}) or {}
    bounds = np.asarray(bounds, dtype=float)

    configs, provenance = cs.select_configurations(source_plan)
    bounds_check = cs.verify_prior_bounds(configs, bounds)
    if not bounds_check["all_inside"]:
        raise RuntimeError("theta selezionato fuori dai bounds del prior: "
                           + json.dumps(bounds_check["per_config"]))
    validation = cs.validate_source(
        source_plan, reference_run,
        expected_protocol_sha256=hashlib.sha256(
            canonical(rp.as_dict()).encode("utf-8")).hexdigest(),
        require_reference_fingerprint=True,
        reference_fingerprint=reference_fingerprint)
    validation["original_simulator_params"] = (
        {"state": "synthetic_fixture_only"} if getattr(args, "synthetic", False)
        else verify_original_params(source_plan_path.parent, args.params))
    if validation["problems"]:
        raise RuntimeError("validazione del piano sorgente fallita: "
                           + "; ".join(validation["problems"]))
    forbidden_pairs = sp.original_pairs(configs)
    forbidden_ids = {config["task"] for config in configs}
    pairs = sp.choose_seed_pairs(forbidden_pairs=forbidden_pairs,
                                 forbidden_ids=forbidden_ids)
    tasks = sp.build_tasks(configs, pairs)
    counts = sp.validate_tasks(tasks, configs, pairs)
    protocol_sha256 = hashlib.sha256(
        canonical(mp.as_dict()).encode("utf-8")).hexdigest()
    source_plan_sha256 = sha256_file(source_plan_path)
    plan = plan_override or build_plan(
        run, source_plan_path, source_plan, configs, provenance, pairs, tasks,
        reference_run, reference_fingerprint, protocol_sha256,
        audit_run=getattr(args, "audit_run", None))
    code = code_fingerprint(code_dir)
    fingerprint = resume_fingerprint(reference_fingerprint, args.params,
                                     getattr(args, "prior_sha256", None), bounds, code,
                                     protocol_sha256, plan["sha256"],
                                     source_plan_sha256)
    resume = verify_resume(run, plan, reference_fingerprint, fingerprint)
    previous_stop = archive_previous_stop(run)

    json_safe.write_json(out / "run_status.json", {
        "state": "starting", "started_utc": utc(),
        "reference_run": str(reference_run), "source_plan": str(source_plan_path),
        "resume_state": resume["state"], "plan_sha256": plan["sha256"],
        "previous_stop_archived": previous_stop})
    json_safe.write_json(out / "input_fingerprint.json", reference_fingerprint)
    json_safe.write_json(out / "source_validation.json", validation)
    json_safe.write_json(out / "versions.json", {
        "python": sys.version,
        "numpy": np.__version__,
        "protocol_sha256": protocol_sha256,
        "code_sha256": code["sha256"],
        "source_plan_sha256": sha256_file(source_plan_path),
        "plan_sha256": plan["sha256"],
        "matplotlib_available": _matplotlib_available(),
        "written_utc": utc()})
    json_safe.write_json(out / "resume_fingerprint.json", fingerprint)
    json_safe.write_json(out / "code_fingerprint.json", code)
    json_safe.write_json(out / "prior_bounds.json",
                         {"bounds": bounds.tolist(),
                          "sha256": fingerprint["prior_bounds_sha256"]})
    json_safe.write_json(out / "bounds_check.json", bounds_check)
    write_plan(run, plan)
    json_safe.write_json(out / "protocol.json",
                         {"protocol": mp.as_dict(), "sha256": protocol_sha256})
    mp.write(out / mp.PROTOCOL_FILE)
    stage(run, "plan", plan_sha256=plan["sha256"], counts=counts,
          source_plan_sha256=source_plan_sha256)

    tasks_dir = out / TASK_SUBDIR
    log("Piano: %d task (%d nuovi, %d replay) su 3 configurazioni, resume=%s" % (
        counts["total"], counts["new"], counts["replay"], resume["state"]))
    log("Configurazioni: " + ", ".join("%s (%s)" % (config["task"], config["role"])
                                       for config in configs))

    prepared, prepare_failures, prepare_contract = prepare_tasks(
        tasks, tasks_dir, args.params, prior_dict, modules["data_utils"],
        overwrite=False, second_unit=modules.get("second_unit"))
    json_safe.write_json(out / "prepare_failures.json",
                         {"failures": prepare_failures, "contract": prepare_contract})
    seed_check = verify_seed_propagation(prepared, tasks_dir)
    json_safe.write_json(out / "seed_propagation.json", seed_check)
    if not seed_check["ok"]:
        raise RuntimeError("propagazione dei semi incoerente: "
                           + "; ".join(seed_check["problems"]))
    stage(run, "prepare", n_prepared=prepare_contract["n_prepared"],
          n_reused=prepare_contract["n_reused"], n_failed=prepare_contract["n_failed"],
          seeds_ok=seed_check["ok"])

    budget_seconds = float(getattr(args, "time_budget_hours", 5.0)) * 3600.0
    deadline = time.time() + budget_seconds
    stop_flag = {"requested": False}

    def deadline_epoch():
        if run_state.stop_request(run):
            stop_flag["requested"] = True
        if stop_flag["requested"]:
            return time.time()
        return deadline

    attempts = []
    if getattr(args, "skip_sims", False):
        pool_results = []
        log("Simulazioni saltate su richiesta (--skip-sims).")
        json_safe.write_json(out / "pool_results.json",
                             {"results": [], "skipped_resume": []})
    else:
        done_before, pending = completed_tasks(prepared, tasks_dir)
        log("Resume: %d task gia' completati, %d da eseguire" % (len(done_before),
                                                                 len(pending)))
        attempts = archive_previous_attempts(pending, tasks_dir, run)
        json_safe.write_json(out / "attempts_index.json", {"archived": attempts})
        pool_results = simulate_tasks(
            pending, tasks_dir, reference_run, args.params, run, code_dir,
            args.workers, args.per_sim_walltime, deadline_epoch, env=env)
        json_safe.write_json(out / "pool_results.json",
                             {"results": pool_results,
                              "skipped_resume": [{"task": task, "state": state}
                                                 for task, state in done_before]})
    stage(run, "simulate", n_results=len(pool_results),
          states={state: sum(1 for item in pool_results if item["state"] == state)
                  for state in sorted({item["state"] for item in pool_results})})

    feature_records, feature_errors = collect_features(tasks, tasks_dir, out)
    json_safe.write_json(out / "feature_errors.json", {"errors": feature_errors})
    stage(run, "features", n_records=len(feature_records),
          n_errors=len(feature_errors))
    reference = ma.reference_bundle(reference_run)
    json_safe.write_json(out / "reference_bundle.json", {
        "official": reference["official"], "flat": reference["flat"],
        "event_state": reference["event"].get("state"),
        "event_epochs": reference["event"].get("n_epochs_with_recomputed_profile"),
        "background": trace_json_view(reference["background"]),
        "plot": reference["plot"]})
    pool_states = {item["task"]: item.get("state") for item in pool_results}
    records, analysis_errors = ma.analyze_run(
        run, tasks, reference, pool_states=pool_states,
        source_run=source_plan_path.parent, log=log)
    json_safe.write_json(out / "analysis_errors.json", {"errors": analysis_errors})
    stage(run, "analysis", n_records=len(records), n_errors=len(analysis_errors),
          planned=len(tasks))

    config_summaries = []
    for config in configs:
        subset = [record for record in records
                  if record["config_task"] == config["task"]]
        summary = ma.summarize_configuration(subset, reference)
        summary["theta_sha256"] = config["theta_sha256"]
        summary["original_random_seed"] = config["random_seed"]
        summary["original_batch_seed"] = config["batch_seed"]
        config_summaries.append(summary)

    per_task_rows = [flatten_record(record) for record in records]
    write_csv(out / "per_task_multiseed.csv", per_task_rows)
    json_safe.write_json(out / "configuration_summaries.json",
                         {"configurations": config_summaries,
                          "reference": {"official": reference["official"],
                                        "flat": reference["flat"],
                                        "event_state": reference["event"].get("state"),
                                        "event_epochs": reference["event"].get(
                                            "n_epochs_with_recomputed_profile"),
                                        "background": json_view(reference[
                                            "background"])}})

    manifest = save_manifest(out, run, tasks)

    figures_report = {}
    figures_error = None
    try:
        import plots_multiseed
        figures_report = plots_multiseed.make_all(out, records, config_summaries,
                                                  reference, configs)
    except Exception:
        figures_error = traceback.format_exc()
        figures_report = {"backend": "non disponibile", "rendered": 0, "skipped": 0,
                          "requested": [], "mandatory": [], "missing_mandatory": [],
                          "spec_problems": 0, "skipped_details": [],
                          "problem_details": [], "figures": [],
                          "error_traceback": figures_error}
        log("Figure non prodotte (registrato nel rapporto)")
    stage(run, "figures", rendered=figures_report.get("rendered"),
          skipped=figures_report.get("skipped"),
          missing_mandatory=figures_report.get("missing_mandatory"))

    failed_states = [record for record in records
                     if record.get("state") in ma.TECHNICAL]
    timeout_states = [record for record in records if record.get("timeout")]
    missing_traces = [record for record in records
                      if not record.get("trace_available")
                      and record.get("state") not in ("early_stopped",
                                                      "not_attempted")]
    never_attempted = [record for record in records
                       if not record.get("worker_attempted")]
    partial_reasons = []
    if prepare_failures:
        partial_reasons.append("preparazione: %d task falliti" % len(prepare_failures))
    if not prepare_contract.get("all_durations_ok", True):
        partial_reasons.append("contratto di durata non rispettato")
    if failed_states:
        partial_reasons.append("stati non definitivi: %d" % len(failed_states))
    if timeout_states:
        partial_reasons.append("timeout del pool: %d" % len(timeout_states))
    if missing_traces:
        partial_reasons.append("tracce mancanti/corrotte su task tentati: %d"
                               % len(missing_traces))
    if never_attempted:
        partial_reasons.append("task mai tentati: %d" % len(never_attempted))
    if feature_errors:
        partial_reasons.append("errori di feature: %d" % len(feature_errors))
    if analysis_errors:
        partial_reasons.append("errori di metrica: %d" % len(analysis_errors))
    figures_partial = bool(figures_report.get("error_traceback") or
                           figures_report.get("missing_mandatory") or
                           figures_report.get("skipped_details") or
                           figures_report.get("spec_problems"))
    if figures_partial:
        partial_reasons.append("figure: %d saltate, %d obbligatorie mancanti" % (
            figures_report.get("skipped", 0),
            len(figures_report.get("missing_mandatory") or [])))
    if len(records) != len(tasks):
        partial_reasons.append("righe di metrica %d invece di %d task pianificati"
                               % (len(records), len(tasks)))
    partial = bool(partial_reasons)
    exit_code = EXIT_PARTIAL if partial else EXIT_OK

    summary = {
        "protocol": mp.PROTOCOL_NAME, "protocol_sha256": protocol_sha256,
        "plan_sha256": plan["sha256"],
        "source_plan": str(source_plan_path), "source_plan_sha256": source_plan_sha256,
        "source_plan_declared_sha256": source_plan.get("sha256"),
        "source_validation": validation,
        "versions": read_json(out / "versions.json", {}),
        "reference_run": str(reference_run),
        "reference_run_fingerprint_sha256": reference_fingerprint["sha256"],
        "synthetic_fixture": bool(getattr(args, "synthetic", False)),
        "selection": provenance,
        "configurations": plan["configurations"],
        "seed_pairs": pairs,
        "counts": counts,
        "attempts_archived": attempts,
        "prepare_contract": prepare_contract,
        "seed_propagation": seed_check,
        "configuration_summaries": config_summaries,
        "replay_comparisons": [
            {"task": record["task"], "config_task": record["config_task"],
             "replay_vs_source": record.get("replay_vs_source"),
             "training_csv_reproduction": record.get("training_csv_reproduction")}
            for record in records if record.get("label") == "replay"],
        "reference": {"official": reference["official"], "flat": reference["flat"],
                      "event_state": reference["event"].get("state"),
                      "event_epochs": reference["event"].get(
                          "n_epochs_with_recomputed_profile"),
                      "qc_state": reference["event"].get("qc_state"),
                      "median_profile_reverb_count": (
                          (reference["event"].get("aggregate") or {}).get(
                              "median_profile_reverb") or {}).get("count"),
                      "background": json_view(reference["background"])},
        "figures": figures_report,
        "feature_errors": feature_errors,
        "analysis_errors": analysis_errors,
        "partial": partial, "partial_reasons": partial_reasons,
        "exit_code": exit_code,
        "resume_state": resume["state"],
        "resume_fingerprint_sha256": fingerprint["sha256"],
        "previous_stop_archived": previous_stop,
        "finished_utc": utc(),
        "wall_seconds": time.monotonic() - started,
    }
    json_safe.write_json(out / "multiseed_summary.json", summary)

    import report_multiseed
    report = report_multiseed.markdown(summary, records, manifest)
    (out / "REPORT_MULTISEED.md").write_text(report, encoding="utf-8", newline="\n")
    stage(run, "report", report=str(out / "REPORT_MULTISEED.md"),
          exit_code=exit_code, partial=partial)

    archive_path = run / ARCHIVE_NAME
    status = {
        "state": "finished", "exit_code": exit_code, "finished_utc": utc(),
        "partial": partial, "partial_reasons": partial_reasons,
        "prepare_failures": len(prepare_failures),
        "failed_states": len(failed_states),
        "feature_errors": len(feature_errors), "analysis_errors": len(analysis_errors),
        "counts": counts,
        "figures": {"backend": figures_report.get("backend"),
                    "rendered": figures_report.get("rendered"),
                    "skipped": figures_report.get("skipped"),
                    "missing_mandatory": figures_report.get("missing_mandatory"),
                    "spec_problems": figures_report.get("spec_problems"),
                    "error_traceback": bool(figures_report.get("error_traceback"))},
        "wall_seconds": time.monotonic() - started,
        "report": str(out / "REPORT_MULTISEED.md"),
        "archive": str(archive_path), "archive_state": "built",
        "previous_stop_archived": previous_stop,
    }
    json_safe.write_json(out / "run_status.json", status)
    run_state.write_job_exit(
        run, exit_code,
        state=("completed_for_review" if exit_code == EXIT_OK
               else "partial_for_review"),
        extra={"partial": partial, "partial_reasons": partial_reasons,
               "report": str(out / "REPORT_MULTISEED.md"),
               "archive": str(archive_path)})
    archive_error = None
    try:
        archive = build_archive(out, ARCHIVE_NAME)
    except Exception:
        archive_error = traceback.format_exc()
        archive = None
    if archive_error:
        status.update({"archive_state": "failed", "archive_error": archive_error,
                       "exit_code": EXIT_ERROR, "partial": True,
                       "partial_reasons": partial_reasons + ["export fallito"]})
        json_safe.write_json(out / "run_status.json", status)
        run_state.write_job_exit(run, EXIT_ERROR, state="failed_export",
                                 extra={"archive_error": archive_error})
        log("Export dell'archivio fallito (exit 2)")
        return EXIT_ERROR
    stage(run, "archive", archive=str(archive))
    log("Rapporto: " + str(out / "REPORT_MULTISEED.md"))
    log("Archivio da scaricare: " + str(archive))
    return exit_code


def write_csv(path, rows, columns=None):
    import csv
    rows = list(rows)
    if columns is None:
        columns = sorted({key for row in rows for key in row})
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if row.get(key) is None else row.get(key))
                             for key in columns})


def flatten_record(record):
    background = record.get("background") or {}
    event = record.get("event") or {}
    aggregate = event.get("aggregate") or {}
    flags = record.get("flags") or {}
    axes = record.get("axes") or {}
    row = {
        "task": record.get("task"), "config_task": record.get("config_task"),
        "role": record.get("role"), "label": record.get("label"),
        "seed_index": record.get("seed_index"),
        "random_seed": record.get("random_seed"),
        "batch_seed": record.get("batch_seed"),
        "state": record.get("state"),
        "pool_state": record.get("pool_state"),
        "prepared": record.get("prepared"),
        "worker_attempted": record.get("worker_attempted"),
        "timeout": record.get("timeout"),
        "trace_available": record.get("trace_available"),
        "axis_temporal": axes.get("temporal"),
        "axis_shape": axes.get("shape"),
        "axis_joint": axes.get("joint"),
        "axis_event_qc": axes.get("event_qc"),
        "axis_background_gap": axes.get("background_gap"),
        "temporal_max": record.get("temporal_max"),
        "shape_distance": record.get("shape_distance"),
        "temporal_compatible": flags.get("temporal_compatible"),
        "shape_close": flags.get("shape_close"),
        "joint_compatible": flags.get("joint_compatible"),
        "evaluable": flags.get("evaluable"),
        "event_state": event.get("state"),
        "accepted_epochs": event.get("n_epochs_with_recomputed_profile"),
        "event_rmse_median": (aggregate.get("event_rmse_vs_reference") or {}).get(
            "median"),
        "median_profile_reverb_count": (
            aggregate.get("median_profile_reverb") or {}).get("count"),
        "duty_fraction": background.get("duty_fraction"),
        "gap_duration_s": background.get("gap_duration_s"),
        "gap_median_over_peak": background.get("gap_median_over_peak"),
        "gap_q90_over_peak": background.get("gap_q90_over_peak"),
        "peak": background.get("peak"), "floor": background.get("floor"),
        "replay_source_state": ((record.get("replay_vs_source") or {}).get(
            "provenance") or {}).get("state"),
        "replay_max_abs_trace_diff": ((record.get("replay_vs_source") or {}).get(
            "trace_comparison") or {}).get("max_absolute_difference"),
    }
    for name in fc.FEATURES_4:
        row["temporal_error_" + name] = (record.get("screening_error") or {}).get(name)
    for key in rp.NEW_FEATURE_KEYS:
        row["new_" + key] = (record.get("flat") or {}).get(key)
    return row


def json_view(payload):
    if not payload:
        return payload
    arrays = ("t", "rate", "gap_mask", "window_t", "window_rate", "gap_t",
              "gap_rate", "masked_rate")
    return {key: value for key, value in payload.items() if key not in arrays}


def trace_json_view(payload):
    return json_view(payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verifica multi-seme (33 task).")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--source-plan", required=True, type=Path)
    parser.add_argument("--reference-run", required=True, type=Path)
    parser.add_argument("--audit-run", type=Path, default=None)
    parser.add_argument("--code-dir", type=Path, default=None)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--prior-sha256")
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    parser.add_argument("--per-sim-walltime", type=float,
                        default=mp.RESOURCES["per_task_timeout_s"])
    parser.add_argument("--time-budget-hours", type=float,
                        default=mp.RESOURCES["soft_budget_hours"])
    parser.add_argument("--skip-sims", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--recover-stale-lock", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    args.install_signals = True
    try:
        code = execute(args)
    except Exception:
        traceback.print_exc()
        log("Run terminato con errore: nessuno stato pulito dichiarato")
        code = EXIT_ERROR
    print("Exit code verifica multi-seme: " + str(code))
    return code


if __name__ == "__main__":
    sys.exit(main())
