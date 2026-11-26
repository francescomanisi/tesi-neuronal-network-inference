#!/usr/bin/env python3
"""Verifica dell'adattamento attorno alla theta 0018 (dose-risposta, nessun training).

Deriva dal round locale OAT: stesso motore, piano diverso. Nel codice la fase A si
chiama ancora "screening" e la replica "validazione".

Flusso (tutto sotto `<run>` NUOVO e disgiunto da piano/riferimento/multi-seme):

1. guardie di disgiunzione, lock esclusivo, provenienza di resume;
2. centro 0018 per ID ESATTO + configurazioni dose-risposta dichiarate (valori
   oltre il prior solo se dichiarati) + piani dei semi CONGELATI (7 coppie della
   fase A, verificate contro le coppie attese; 7 della replica) risolti PRIMA di
   ogni simulazione;
3. fase A: tutte le configurazioni x 7 coppie appaiate con il vero pool
   (`pool_runner` + `ppc_worker`, timeout per task, deadline globale, stop durabile);
4. gate: nessuna selezione finche' OGNI task di screening non e' terminale; con
   deadline/budget esaurito il run si ferma in `partial` e al resume riprende lo
   screening;
5. selezione sul fronte di Pareto (T, S, L, G, D) con `selection.json` IMMUTABILE;
6. validazione: centro + fino a 3 selezionati x 7 coppie nuove appaiate, se ci
   sono candidati (altrimenti la fase B e' SALTATA con motivo esplicito);
7. metriche in STREAMING, figure, rapporto con etichette corrette e archivio
   condivisibile; le tracce compresse restano sul run con un manifest esplicito.

Exit: 0 pulito, 3 parziale con motivo, 2 errore.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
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

import feature_contract as fc
import json_safe
import locale_analysis as la
import locale_protocol as lp
import oat_plan as op
import oat_selection as sel
import round_protocol as rp
import run_state
import source_guard as sg

ANALYSIS_SEED = 2026093003
EXIT_OK, EXIT_ERROR, EXIT_PARTIAL = 0, 2, 3
FINISHED_STATES = ("finished", "completed_for_review", "partial_for_review")
TASK_SUBDIR = "tasks"
FEATURE_SUBDIR = "features"
LOG_SUBDIR = "logs"
ARCHIVE_NAME = lp.EXPORT["name"]
DIAGNOSTIC_NAME = "report_adattamento_diagnostica.tar.gz"
LOCK_NAME = ".verifica_adattamento.lock"
EXPECTED_DURATION_S = 200.1
PREPARE_CALL = "data_utils.fill_params_dict(params_sim, frame, prior_dict, 1)"
MAX_ATTEMPTS_TOTAL = int(lp.ANALYSIS["retry_policy"]["max_attempts_total"])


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


def backend_versions():
    """Identificatori REALI di AutoMIND/Brian/sbi quando importabili.

    Se un modulo non e' presente l'esito e' `unavailable` con il motivo
    esplicito: nessuna versione inventata e nessun ripiego silenzioso.
    """
    report = {}
    for name in ("brian2", "automind", "sbi", "torch", "numpy", "pandas"):
        try:
            module = importlib.import_module(name)
            report[name] = {
                "state": "available",
                "version": getattr(module, "__version__", None),
                "file": getattr(module, "__file__", None),
                "identifier": (getattr(module, "GIT_REVISION", None)
                               or getattr(module, "__git_revision__", None))}
        except Exception as exc:  # pragma: no cover - dipende dall'ambiente
            report[name] = {"state": "unavailable",
                            "error": type(exc).__name__ + ": " + str(exc)}
    try:
        import analysis_contract
        report["automind_pinned_source"] = {
            "state": "declared", "path": analysis_contract.PINNED_SOURCE,
            "markers": list(analysis_contract.PINNED_SOURCE_MARKERS)}
    except Exception as exc:  # pragma: no cover
        report["automind_pinned_source"] = {
            "state": "unavailable", "error": type(exc).__name__ + ": " + str(exc)}
    return report


def automind_bootstrap_best_effort():
    """Importa AutoMIND/Brian nell'ordine noto PRIMA di unpicklare il prior.

    L'unpickle del prior risolve classi del pacchetto AutoMIND: importare prima i
    moduli nell'ordine documentato riduce il rischio di import circolare. Un
    fallimento qui non e' fatale: l'errore reale lo dara' `prior_guard.load_prior`.
    """
    steps = []
    for name in ("brian2", "automind.sim.b2_interface", "automind.sim.runners",
                 "automind.utils.analysis_utils", "automind.utils.data_utils"):
        try:
            importlib.import_module(name)
            steps.append({"module": name, "state": "ok"})
        except Exception as exc:
            steps.append({"module": name, "state": "unavailable",
                          "error": type(exc).__name__ + ": " + str(exc)})
    return steps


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


def assert_run_disjoint(run, reference_run, source_plan=None, audit_run=None,
                        multiseed_run=None, extra_read_only=()):
    """Il run non puo' intersecare alcun input di sola lettura.

    Il confronto usa i percorsi REALI (`os.path.realpath`, quindi anche i
    genitori che sono symlink) e copre riferimento, piano sorgente, run
    multi-seme/audit e ogni altro file di input (prior, parametri). Nessuna
    directory viene creata qui: il controllo precede ogni scrittura.
    """
    read_only = []
    if reference_run is not None:
        read_only.append(("reference_run", Path(reference_run)))
    if source_plan is not None:
        # il PIANO vive in una cartella di run di sola lettura: si confronta la
        # cartella, non il solo file plan.json
        read_only.append(("source_plan_dir", Path(source_plan).parent))
    if audit_run is not None:
        read_only.append(("audit_run", Path(audit_run)))
    if multiseed_run is not None:
        read_only.append(("multiseed_run", Path(multiseed_run)))
    for path in extra_read_only:
        if path is not None:
            read_only.append(("input", Path(path)))
    try:
        sg.assert_paths_disjoint(run, [path for _label, path in read_only])
    except sg.DisjointnessError as exc:
        raise ValueError(str(exc))
    return {"run": str(sg._real(run)),
            "read_only": [str(path) for _label, path in read_only]}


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
        "params": ({"path": str(params_path.resolve()),
                    "sha256": sha256_file(params_path)}
                   if params_path.is_file() else {"path": str(params_path),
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
    """Il resume deve trovare piano, input, parametri, prior, codice e protocollo uguali."""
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
        problems.append("piano diverso: sha256 ricostruito %s invece di %s"
                        % (recomputed_existing, plan.get("sha256")))
    if existing.get("reference_run_fingerprint_sha256") != \
            reference_fingerprint["sha256"]:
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
    """Preserva gli output/log di un tentativo precedente prima di rieseguire."""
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


def attempt_count(run, task):
    """Numero di TENTATIVI ARCHIVIATI (file spostati), solo per il rapporto."""
    folder = Path(run) / "attempts" / task
    if not folder.is_dir():
        return 0
    return sum(1 for path in folder.iterdir() if path.is_dir())


def starts_path(run, task):
    return Path(run) / "attempts" / task / "starts.json"


def start_count(run, task):
    """Numero di AVVII REALI del task (nessun archivio senza lancio conta)."""
    payload = read_json(starts_path(run, task), {}) or {}
    try:
        return max(0, int(payload.get("starts", 0)))
    except (TypeError, ValueError):
        return 0


def record_starts(run, results):
    """Registra i tentativi di lancio del pool prima della creazione del processo.

    `not_run_deadline` significa che il task NON e' mai partito: non incrementa
    il contatore degli avvii e non consuma un tentativo. Un archivio di un
    tentativo precedente senza un nuovo lancio non puo' quindi far sembrare
    esauriti i tentativi. Anche Popen fallito consuma un tentativo; la prenotazione
    precedente a Popen evita di perdere il conteggio in caso di hard kill.
    """
    updated = {}
    for item in results or []:
        if item.get("state") in (None, "not_run_deadline"):
            continue
        task = item.get("task")
        if task is None:
            continue
        path = starts_path(run, task)
        payload = read_json(path, {}) or {}
        count = start_count(run, task) + 1
        history = list(payload.get("history") or [])
        history.append({"utc": utc(), "state": item.get("state"),
                        "returncode": item.get("returncode"),
                        "elapsed_s": item.get("elapsed_s")})
        json_safe.write_json(path, {"task": task, "starts": count,
                                    "history": history[-10:],
                                    "policy": ("massimo %d avvii per task; "
                                               "not_run_deadline non conta"
                                               % MAX_ATTEMPTS_TOTAL)})
        updated[task] = count
    return updated


def starts_report(run, tasks):
    rows = []
    for item in tasks:
        rows.append({"task": item["task"],
                     "starts": start_count(run, item["task"]),
                     "archived_attempts": attempt_count(run, item["task"])})
    return rows


def archive_previous_stop(run):
    run = Path(run)
    stop_path = run / run_state.SIGNAL_DIR / run_state.STOP_REQUEST
    previous = run_state.stop_request(run)
    if previous is None:
        return None
    archive = run / run_state.SIGNAL_DIR / ("stop_request_ack_%s.json"
                                            % datetime.now(timezone.utc).strftime(
                                                "%Y%m%dT%H%M%SZ"))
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


def build_plan(run, source_plan_path, source_plan, center, provenance, configs,
               shortfalls, screening_tasks, screen_pairs, validation_pairs,
               reference_run, reference_fingerprint, protocol_sha256,
               multiseed_run=None, audit_run=None):
    plan = {
        "protocol": lp.PROTOCOL_NAME,
        "protocol_sha256": protocol_sha256,
        "source_plan": str(Path(source_plan_path).resolve()),
        "source_plan_sha256": sha256_file(source_plan_path),
        "source_plan_declared_sha256": source_plan.get("sha256"),
        "source_plan_protocol": source_plan.get("protocol"),
        "reference_run": str(Path(reference_run).resolve()),
        "reference_run_fingerprint_sha256": reference_fingerprint["sha256"],
        "multiseed_run": str(Path(multiseed_run).resolve()) if multiseed_run else None,
        "audit_run": str(Path(audit_run).resolve()) if audit_run else None,
        "created_utc": utc(),
        "selection": provenance,
        "center": {"task": center["task"], "role": center["role"],
                   "theta_sha256": center["theta_sha256"],
                   "random_seed": center["random_seed"],
                   "batch_seed": center["batch_seed"]},
        "oat": dict(lp.OAT),
        "configs": [{"config_id": config["config_id"], "kind": config["kind"],
                     "role": config.get("role"),
                     "dimension_index": config.get("dimension_index"),
                     "dimension_name": config.get("dimension_name"),
                     "direction": config.get("direction"),
                     "requested_delta": config.get("requested_delta"),
                     "actual_delta": config.get("actual_delta"),
                     "clamped": config.get("clamped"),
                     "theta_sha256": config["theta_sha256"]}
                    for config in configs],
        "shortfalls": shortfalls,
        "screening_seed_pairs": screen_pairs,
        "validation_seed_pairs": validation_pairs,
        "screening_tasks": screening_tasks,
        "counts": {
            "configs": len(configs),
            "variants": sum(1 for config in configs
                            if config["kind"] == "variant"),
            "omitted_variants": len(shortfalls),
            "screening_tasks": len(screening_tasks),
            "validation_tasks_max": (1 + int(lp.SELECTION["max_selected"]))
                                    * len(validation_pairs),
            "tasks_max": len(screening_tasks)
                         + (1 + int(lp.SELECTION["max_selected"]))
                         * len(validation_pairs),
        },
        "thresholds": dict(lp.THRESHOLDS),
        "analysis": dict(lp.ANALYSIS),
    }
    plan["sha256"] = plan_hash(plan)
    return plan


def write_plan(run, plan):
    json_safe.write_json(Path(run) / "plan.json", plan)
    (Path(run) / "plan_sha256.txt").write_text(plan["sha256"] + "  plan.json\n",
                                               encoding="utf-8", newline="\n")
    json_safe.write_json(Path(run) / "seed_pairs.json",
                         {"screening": {"generator_seed":
                                        lp.SCREEN_DESIGN["generator_seed"],
                                        "pairs": plan["screening_seed_pairs"]},
                          "validation": {"generator_seed":
                                         lp.VALIDATION_DESIGN["generator_seed"],
                                         "pairs": plan["validation_seed_pairs"]},
                          "collisions": "nessuna (verificato in validate_*), disgiunte "
                                        "da piano sorgente e run multi-seme"})


def stage(run, name, **payload):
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


def _scalar_view(settings):
    """Solo i parametri scalari confrontabili (le quantita' brian2 restano fuori)."""
    view = {}
    for key, value in (settings or {}).items():
        if isinstance(value, (bool, np.bool_)):
            view[key] = bool(value)
        elif isinstance(value, (int, np.integer)):
            view[key] = int(value)
        elif isinstance(value, (float, np.floating)):
            view[key] = float(value)
        elif isinstance(value, str):
            view[key] = value
    return view


def _settings_differences(expected, observed, rtol=1e-9, atol=1e-12):
    differences = []
    for key in sorted(set(expected) | set(observed)):
        left, right = expected.get(key), observed.get(key)
        if isinstance(left, float) or isinstance(right, float):
            if left is None or right is None or not np.isclose(float(left),
                                                               float(right),
                                                               rtol=rtol, atol=atol):
                differences.append({"key": key, "expected": left, "observed": right})
        elif left != right:
            differences.append({"key": key, "expected": left, "observed": right})
    return differences


def _rebuild_params(item, params_sim, prior_dict, data_utils, second_unit):
    """Ricostruisce la params dict dal piano (theta + semi) per il confronto."""
    import pandas as pd
    frame = pd.DataFrame([dict(zip(fc.THETA_NAMES, item["theta"]))],
                         columns=fc.THETA_NAMES)
    params_run = data_utils.fill_params_dict(params_sim, frame, prior_dict, 1)
    if isinstance(params_run, list):
        params_run = params_run[0]
    seconds, problem = prepared_duration_seconds(params_run, second_unit)
    settings = (params_run or {}).get("params_settings")
    if not isinstance(settings, dict):
        return params_run, None, "params_settings assente nel risultato"
    settings["random_seed"] = int(item["random_seed"])
    if item.get("batch_seed") is not None and np.isfinite(item["batch_seed"]):
        settings["batch_seed"] = int(item["batch_seed"])
    return params_run, seconds, problem


def prepare_tasks(tasks, tasks_dir, params_path, prior_dict, data_utils,
                  overwrite=False, second_unit=None, run=None):
    """Prepara `params_input.pickle` con la STESSA chiamata del Job 1 e i semi.

    Un task preparato viene RIUSATO solo dopo una verifica di CONTENUTO: hash
    registrato, theta (`theta_sha256` nel task.json E confronto scalare fra il
    pickle e una ricostruzione dal piano), semi esplicitamente presenti, durata.
    Un cache rifiutato viene ARCHIVIATO prima di essere riscritto, cosi' nessuna
    prova precedente viene persa. I task la cui preparazione fallisce NON vengono
    restituiti fra i preparati: il chiamante non li manda al simulatore.
    """
    import pandas as pd  # noqa: F401  (usato da _rebuild_params)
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
            reason = reuse_problem(params_file, meta_file, item, second_unit,
                                   params_sim=params_sim, prior_dict=prior_dict,
                                   data_utils=data_utils)
            if reason is None:
                meta = read_json(meta_file, {}) or {}
                prepared.append({**item, "reused_prepared": True,
                                 "duration_s": meta.get("observed_duration_s"),
                                 "params_input_sha256": sha256_file(params_file)})
                continue
            log("riuso rifiutato per %s: %s" % (item["task"], reason))
            archive_rejected_prepare(run, item["task"], reason)
        try:
            params_run, seconds, problem = _rebuild_params(
                item, params_sim, prior_dict, data_utils, second_unit)
            if problem is not None or seconds is None:
                raise ValueError("contratto di durata non verificabile: " + str(problem))
            if item.get("batch_seed") is None:
                raise ValueError("batch_seed assente nel piano: entrambi i semi sono "
                                 "obbligatori")
            settings = params_run["params_settings"]
            seeds = {"random_seed": int(item["random_seed"]),
                     "batch_seed": int(item["batch_seed"])}
            with params_file.open("wb") as handle:
                pickle.dump(params_run, handle, protocol=pickle.HIGHEST_PROTOCOL)
            json_safe.write_json(meta_file, {
                "state": "prepared", "task": item["task"],
                "config_id": item["config_id"], "label": item["label"],
                "role": item.get("role"), "seed_index": item.get("seed_index"),
                "dimension_index": item.get("dimension_index"),
                "dimension_name": item.get("dimension_name"),
                "direction": item.get("direction"),
                "theta_sha256": item["theta_sha256"],
                "seeds": seeds, "requested_duration_s": EXPECTED_DURATION_S,
                "observed_duration_s": seconds,
                "params_input_sha256": sha256_file(params_file),
                "duration_source": "params_settings.sim_time / brian2.second",
                "prepare_call": PREPARE_CALL, "prepared_utc": utc()})
            durations.append(seconds)
            prepared.append({**item, "reused_prepared": False, "duration_s": seconds})
        except Exception as exc:
            failures.append({"task": item["task"],
                             "error": type(exc).__name__ + ": " + str(exc)})
            json_safe.write_json(folder / "prepare_failed.json", {
                "task": item["task"], "utc": utc(),
                "error": type(exc).__name__ + ": " + str(exc),
                "note": ("preparazione fallita: il task NON viene mandato al "
                         "simulatore e resta non terminale")})
    contract = {"call": PREPARE_CALL, "rows_per_call": 1,
                "expected_duration_s": EXPECTED_DURATION_S,
                "second_unit_available": second_unit is not None,
                "n_prepared": len(prepared),
                "n_reused": sum(1 for item in prepared if item.get("reused_prepared")),
                "n_failed": len(failures), "durations_s": durations,
                "failed_tasks": [item["task"] for item in failures],
                "all_durations_ok": all(abs(value - EXPECTED_DURATION_S) <= 1e-6
                                        for value in durations)}
    return prepared, failures, contract


def archive_rejected_prepare(run, task, reason):
    """Archivia un cache di preparazione rifiutato prima di riscriverlo."""
    if run is None:
        return None
    folder = Path(run) / "attempts" / task / (datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ") + "_prepare_rejected")
    source = Path(run) / TASK_SUBDIR / task
    folder.mkdir(parents=True, exist_ok=True)
    moved = []
    for name in ("params_input.pickle", "task.json"):
        path = source / name
        if path.is_file():
            os.replace(path, folder / name)
            moved.append(name)
    json_safe.write_json(folder / "prepare_rejected.json",
                         {"task": task, "utc": utc(), "reason": reason,
                          "files": moved,
                          "note": ("cache di preparazione rifiutato (contenuto non "
                                   "verificabile): archiviato prima della "
                                   "riscrittura")})
    return {"task": task, "archive": str(folder), "files": moved, "reason": reason}


def reuse_problem(params_file, meta_file, item, second_unit=1.0, params_sim=None,
                  prior_dict=None, data_utils=None):
    """Motivo per cui un task preparato NON puo' essere riusato (None se ok)."""
    try:
        meta = read_json(meta_file, {}) or {}
        with Path(params_file).open("rb") as handle:
            params_run = pickle.load(handle)
    except Exception as exc:
        return "pickle non leggibile: " + type(exc).__name__
    settings = (params_run or {}).get("params_settings")
    if not isinstance(settings, dict):
        return "params_settings assente nel pickle"
    expected_random = int(item["random_seed"])
    if int(settings.get("random_seed", -1)) != expected_random:
        return "random_seed nel pickle diverso dal piano"
    if item.get("batch_seed") is None:
        return "batch_seed assente nel piano"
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
    if meta.get("seeds", {}).get("batch_seed") != int(item["batch_seed"]):
        return "batch_seed in task.json diverso dal piano"
    if meta.get("theta_sha256") != item["theta_sha256"]:
        return ("theta_sha256 nel task.json diverso dal piano: cache di un'altra "
                "theta")
    for key in ("config_id", "label", "seed_index"):
        if meta.get(key) != item.get(key):
            return "%s nel task.json diverso dal piano" % key
    if params_sim is not None and data_utils is not None:
        try:
            expected_run, _seconds, problem = _rebuild_params(
                item, params_sim, prior_dict, data_utils, second_unit)
        except Exception as exc:
            return ("ricostruzione dei parametri dal piano fallita per il "
                    "controllo di contenuto: " + type(exc).__name__ + ": "
                    + str(exc))
        if problem is not None:
            return "ricostruzione dei parametri non verificabile: " + str(problem)
        expected = _scalar_view((expected_run or {}).get("params_settings"))
        observed = _scalar_view(settings)
        differences = _settings_differences(expected, observed)
        if differences:
            return ("parametri scalari diversi dalla ricostruzione dal piano: "
                    + json.dumps(differences[:4]))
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
        if "batch_seed" in expected and seeds.get("batch_seed") != \
                expected["batch_seed"]:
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
        # Persist the launch attempt before Popen: a hard kill must not erase
        # the retry budget. A failed Popen is still a launch attempt; tasks
        # rejected by the pool deadline never reach this callback.
        record_starts(run, [{"task": task_id, "state": "launch_requested"}])
        return [sys.executable, "-u", str(Path(code_dir) / "ppc_worker.py"),
                "--folder", str(folder),
                "--target-dir", str(Path(reference_run) / "target"),
                "--params", str(params_path),
                "--seed", str(int(item["random_seed"])),
                "--arm", item["config_id"],
                "--circuit", str(int(item["circuit"])),
                "--replicate", str(int(item["seed_index"] or 0)),
                "--cache", str(cache),
                "--analysis-seed", str(ANALYSIS_SEED),
                "--drop-raw"]

    pairs = [(item["task"], item) for item in tasks]
    return pool_runner.run_pool(pairs, command, Path(run) / LOG_SUBDIR,
                                workers=workers,
                                per_task_timeout=float(per_task_walltime),
                                deadline_epoch=deadline_epoch,
                                env=env or worker_environment(run))


def pending_tasks(tasks, tasks_dir, run):
    """Divide in (done, pending) applicando la POLICY DI RETRY dichiarata."""
    done, pending = [], []
    for item in tasks:
        folder = Path(tasks_dir) / item["task"]
        if la.task_is_definitive(folder):
            done.append((item["task"], la.task_state(folder)[0]))
            continue
        if start_count(run, item["task"]) >= MAX_ATTEMPTS_TOTAL:
            done.append((item["task"], "retries_exhausted"))
            continue
        pending.append(item)
    return done, pending


# --------------------------------------------------------------------------- #
# Feature nuove per task
# --------------------------------------------------------------------------- #
def collect_features(tasks, tasks_dir, out):
    tasks_dir = Path(tasks_dir)
    features_dir = Path(out) / FEATURE_SUBDIR
    features_dir.mkdir(parents=True, exist_ok=True)
    import shape_features as sf
    records, errors = [], []
    for item in tasks:
        folder = tasks_dir / item["task"]
        state, _status, analysis = la.task_state(folder)
        record = {
            "task": item["task"], "config_id": item["config_id"],
            "source_task": item.get("source_task"), "kind": item.get("kind"),
            "role": item.get("role"), "label": item.get("label"),
            "seed_index": item.get("seed_index"),
            "dimension_index": item.get("dimension_index"),
            "dimension_name": item.get("dimension_name"),
            "direction": item.get("direction"),
            "actual_delta": item.get("actual_delta"),
            "clamped": item.get("clamped"),
            "random_seed": item.get("random_seed"),
            "batch_seed": item.get("batch_seed"),
            "group": item.get("group"), "stratum": item.get("stratum"),
            "circuit": item.get("circuit"), "replicate": item.get("replicate"),
            "theta": item["theta"], "theta_sha256": item["theta_sha256"],
            "state": state,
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
                continue
            if path.suffix in (".pickle", ".npz"):
                continue
            if "_brian2_cache" in path.parts or "matplotlib_cache" in path.parts:
                continue
            if path.name.startswith("report_adattamento_") and \
                    path.name.endswith(".tar.gz"):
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
def execute(args, modules=None, bounds=None, env=None, plan_override=None,
            configs_override=None):
    reference_run = Path(args.reference_run).resolve()
    source_plan_path = Path(args.source_plan).resolve()
    code_dir = Path(getattr(args, "code_dir", None) or Path(__file__).parent).resolve()
    multiseed_run = getattr(args, "multiseed_run", None)
    try:
        disjoint = assert_run_disjoint(args.run, reference_run, source_plan_path,
                                       getattr(args, "audit_run", None), multiseed_run,
                                       extra_read_only=(
                                           getattr(args, "prior", None),
                                           getattr(args, "params", None)))
    except ValueError as exc:
        log("GUARDIA: " + str(exc))
        raise
    run = Path(disjoint["run"])
    run.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(run, recover_stale=bool(
        getattr(args, "recover_stale_lock", False)))
    try:
        return _run_locked(args, run, reference_run, source_plan_path, code_dir,
                           modules, bounds, env, plan_override, configs_override)
    except BaseException as exc:
        text = traceback.format_exc()
        if isinstance(exc, (ResumeRefused, sel.SelectionError)):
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
                json_safe.write_json(run / ("failed_after_finish_%s.json"
                                            % datetime.now(timezone.utc).strftime(
                                                "%Y%m%dT%H%M%SZ")),
                                     {"state": "failed_after_finish", "utc": utc(),
                                      "previous_state": existing.get("state"),
                                      "traceback": text})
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


def _select_candidates(out, screening_records, n_screen_runs, partial_reasons):
    """Calcola/riconcilia la selezione congelata (policy documentata).

    - file assente -> selezione calcolata e scritta (immutabile);
    - file presente ma INCOERENTE con se stesso (sha256 del contenuto) -> errore
      esplicito (alterazione), il run non viene toccato;
    - file presente e coerente ma i record di screening NON lo riproducono piu'
      (es. una traccia e' andata persa) -> la selezione APPROVATA viene riusata
      senza riscriverla, la divergenza e' registrata e il run resta PARZIALE.
    """
    computed = sel.select(screening_records, expected_runs=n_screen_runs)
    path = Path(out) / "selection.json"
    existing = sel.read_selection(path)      # SelectionError se corrotto
    divergence = None
    if existing is None:
        state, payload = "fresh", computed
        sel.write_immutable(path, payload)
    else:
        if existing.get("sha256") != sel.selection_hash(existing):
            raise sel.SelectionError("selezione congelata alterata: il campo sha256 "
                                     "non corrisponde al suo contenuto")
        state, problems = sel.reconcile(existing, computed)
        payload = existing
        if state == "tampered":
            raise sel.SelectionError("selezione congelata alterata: "
                                     + "; ".join(problems))
        if state != "match":
            divergence = {
                "state": "divergence_frozen_reused",
                "frozen_sha256": existing.get("sha256"),
                "recomputed_sha256": computed.get("sha256"),
                "problems": problems,
                "policy": ("una selezione congelata COERENTE non viene mai "
                           "riscritta: viene riusata, la divergenza e' registrata "
                           "qui e il run resta parziale per revisione umana"),
                "note": ("i record di screening non riproducono piu' la selezione "
                         "approvata (es. traccia persa dopo la selezione)")}
            json_safe.write_json(Path(out) / "selection_divergence.json", divergence)
            partial_reasons.append(
                "selezione congelata riusata, record di screening divergenti da "
                "essa: " + "; ".join(problems))
    json_safe.write_json(Path(out) / "selection_state.json", {
        "state": state, "selected": payload["selected"],
        "frozen_sha256": payload.get("sha256"),
        "recomputed_sha256": computed.get("sha256"),
        "divergence": divergence})
    return payload, state, divergence


def _output_integrity_reasons(records, tasks, run, out, metric_errors,
                              stage_label):
    """Motivi di parzialita' per output richiesti mancanti o incoerenti.

    Nessun successo pulito se manca un output richiesto: uno stato tecnico, un
    errore di metrica, una traccia assente su un task completato o un file
    `metrics.json`/`features/<task>.json` mancante rendono il run parziale.
    """
    reasons = []
    failed = [record for record in records if record.get("state") in la.TECHNICAL]
    if failed:
        reasons.append("%s: %d task in stato tecnico (%s)"
                       % (stage_label, len(failed),
                          ", ".join(sorted({str(record.get("state"))
                                            for record in failed}))))
    if metric_errors:
        reasons.append("%s: %d errori di metrica" % (stage_label, len(metric_errors)))
    missing_traces = [record for record in records
                      if record.get("worker_attempted")
                      and not record.get("trace_available")
                      and record.get("state") not in ("early_stopped",
                                                      "not_attempted")]
    if missing_traces:
        reasons.append("%s: %d task tentati senza traccia disponibile (%s)"
                       % (stage_label, len(missing_traces),
                          ", ".join(str(record.get("task"))
                                    for record in missing_traces[:5])))
    missing_outputs = []
    for item in tasks:
        task = item["task"]
        if not (Path(out) / FEATURE_SUBDIR / (task + ".json")).is_file():
            missing_outputs.append("features/" + task + ".json")
        if not (Path(run) / TASK_SUBDIR / task / "metrics.json").is_file():
            missing_outputs.append("tasks/" + task + "/metrics.json")
    if missing_outputs:
        reasons.append("%s: %d output richiesti mancanti (%s)"
                       % (stage_label, len(missing_outputs),
                          ", ".join(missing_outputs[:5])))
    return reasons


def _run_counts(all_tasks, run):
    """Conteggi reali: pianificati, avviati unici, avvii totali, mai avviati."""
    starts = {item["task"]: start_count(run, item["task"]) for item in all_tasks}
    return {
        "planned_tasks": len(all_tasks),
        "tasks_attempted_unique": sum(1 for value in starts.values() if value >= 1),
        "total_attempts": sum(starts.values()),
        "tasks_never_attempted": sum(1 for value in starts.values() if value == 0),
        "max_attempts_per_task": MAX_ATTEMPTS_TOTAL,
        "per_task_starts": starts,
        "note": ("`tasks_attempted_unique` = task con almeno un AVVIO reale; "
                 "`total_attempts` = somma degli avvii (i task ritentati contano "
                 "piu' volte); un archivio senza lancio non incrementa gli avvii")}


def _render_figures(out, records, screening_summaries, validation_summaries,
                    reference, configs, selection_payload, validation_ran):
    """Figure best-effort: un guasto e' registrato, non nasconde il resto."""
    try:
        import plots_locale
        return plots_locale.make_all(out, records, screening_summaries,
                                     validation_summaries, reference, configs,
                                     selection_payload or {}, validation_ran)
    except Exception:
        traceback_text = traceback.format_exc()
        log("Figure non prodotte (registrato nel rapporto)")
        return {"backend": "non disponibile", "rendered": 0, "skipped": 0,
                "requested": [], "mandatory": [], "missing_mandatory": [],
                "spec_problems": 0, "skipped_details": [], "problem_details": [],
                "figures": [], "error_traceback": traceback_text}


def _finish_partial(run, out, records, selection_payload, partial_reasons,
                    stage_name, reference, configs, started, **extra):
    """Checkpoint durabile con TUTTO il lavoro completato finora.

    Include le righe di metrica di ogni task pianificato, i riassunti per
    configurazione (anche della validazione completata), i CSV, le figure con gli
    slot mancanti dichiarati e il manifest; poi stato parziale e archivio.
    """
    manifest = extra.pop("manifest", None)
    raw_counts = dict(extra.pop("counts", None) or {})
    raw_counts.pop("per_task_starts", None)
    summary = {
        "protocol": lp.PROTOCOL_NAME, "state": "partial", "partial": True,
        "exit_code": EXIT_PARTIAL,
        "partial_reasons": partial_reasons, "checkpoint_stage": stage_name,
        "synthetic_fixture": bool(extra.get("synthetic_fixture", False)),
        "configs": [config["config_id"] for config in configs],
        "selection": selection_payload,
        "selection_state": extra.get("selection_state"),
        "selection_divergence": extra.get("selection_divergence"),
        "records": len(records),
        "screening_summaries": extra.get("screening_summaries") or [],
        "validation_summaries": extra.get("validation_summaries") or [],
        "validation_state": extra.get("validation_state"),
        "sensitivity_table": extra.get("sensitivity_table"),
        "paired_validation": extra.get("paired_validation"),
        "counts": raw_counts,
        "screening_gate": extra.get("screening_gate"),
        "validation_gate": extra.get("validation_gate"),
        "figures": extra.get("figures_report") or {},
        "prepare_failures": extra.get("prepare_failures") or [],
        "feature_errors": extra.get("feature_errors") or [],
        "metric_errors": extra.get("metric_errors") or [],
        "reference": {"official": (reference or {}).get("official"),
                      "flat": (reference or {}).get("flat"),
                      "event_state": ((reference or {}).get("event") or {}).get("state"),
                      "event_epochs": ((reference or {}).get("event") or {}).get(
                          "n_epochs_with_recomputed_profile"),
                      "background": json_view((reference or {}).get("background"))},
        "resume_state": extra.get("resume_state"),
        "finished_utc": utc(), "wall_seconds": time.monotonic() - started,
    }
    summary.update(extra)
    json_safe.write_json(out / "locale_summary.json", summary)
    import report_locale
    report = report_locale.markdown(summary, records, manifest, selection_payload)
    (out / "REPORT_ADATTAMENTO.md").write_text(report, encoding="utf-8",
                                                    newline="\n")
    status = {"state": "partial_for_review", "exit_code": EXIT_PARTIAL,
              "partial": True, "partial_reasons": partial_reasons,
              "checkpoint_stage": stage_name, "finished_utc": utc(),
              "records": len(records),
              "counts": raw_counts,
              "validation_state": extra.get("validation_state"),
              "figures": {"backend": (extra.get("figures_report") or {}).get("backend"),
                          "rendered": (extra.get("figures_report") or {}).get("rendered"),
                          "skipped": (extra.get("figures_report") or {}).get("skipped"),
                          "missing_mandatory": (extra.get("figures_report") or {}).get(
                              "missing_mandatory")},
              "wall_seconds": time.monotonic() - started,
              "report": str(out / "REPORT_ADATTAMENTO.md")}
    json_safe.write_json(out / "run_status.json", status)
    run_state.write_job_exit(run, EXIT_PARTIAL, state="partial_for_review",
                             extra={"partial": True,
                                    "partial_reasons": partial_reasons,
                                    "checkpoint_stage": stage_name})
    archive = build_archive(out, ARCHIVE_NAME)
    json_safe.write_json(out / "run_status.json",
                         {**status, "archive": str(archive),
                          "archive_state": "built"})
    log("Checkpoint parziale (" + stage_name + "): " + str(archive))
    return EXIT_PARTIAL


def _run_locked(args, run, reference_run, source_plan_path, code_dir, modules, bounds,
                env, plan_override, configs_override):
    if getattr(args, "install_signals", False):
        log("Segnali gestiti: " + ", ".join(install_signal_handlers(run)))
    started = time.monotonic()
    out = run
    modules = modules or automind()
    synthetic = bool(getattr(args, "synthetic", False))

    source_plan = sg.load_plan(source_plan_path)
    reference_fingerprint = sg.round_reference_fingerprint(reference_run)
    if reference_fingerprint["missing"]:
        raise RuntimeError("input del riferimento mancanti (staged/target): "
                           + ", ".join(reference_fingerprint["missing"]))
    prior_dict = {}
    bootstrap = []
    if bounds is None:
        import prior_guard
        bootstrap = automind_bootstrap_best_effort()
        prior, observed, matched = prior_guard.load_prior(
            args.prior, args.prior_sha256, require_match=True)
        if not matched:
            raise RuntimeError("hash del prior non corrispondente: " + observed)
        prior_validation = prior_guard.validate_prior(prior)
        # Verifica AUTOREVOLE prima di qualunque simulazione: nomi, ordine e
        # bounds del pickle devono combaciare col contratto documentato.
        contract_path = Path(getattr(args, "prior_contract", None)
                             or (Path(__file__).parent / "PRIOR_CONTRACT.json"))
        contract_check = sg.assert_contract_match(prior, contract_path)
        bounds = prior_validation["minmax"]
        prior_dict = getattr(prior, "as_dict", {}) or {}
    else:
        contract_check = {"state": "bounds_injected",
                          "note": "bounds forniti dal chiamante (fixture/test)"}
    bounds = np.asarray(bounds, dtype=float)

    center, provenance = sg.select_center(source_plan)
    bounds_check = sg.verify_prior_bounds([(center["task"], center["theta"])], bounds)
    if not bounds_check["all_inside"]:
        raise RuntimeError("theta del centro fuori dai bounds del prior: "
                           + json.dumps(bounds_check["per_theta"]))
    validation = sg.validate_source(
        source_plan, reference_run,
        expected_protocol_sha256=hashlib.sha256(
            canonical(rp.as_dict()).encode("utf-8")).hexdigest(),
        require_reference_fingerprint=True,
        reference_fingerprint=reference_fingerprint)
    validation["original_simulator_params"] = (
        {"state": "synthetic_fixture_only"} if synthetic
        else verify_original_params(source_plan_path.parent, args.params))
    if validation["problems"]:
        raise RuntimeError("validazione del piano sorgente fallita: "
                           + "; ".join(validation["problems"]))

    oat = build_oat_configs(center, bounds, configs_override)
    configs = oat["configs"]
    shortfalls = oat["shortfalls"]
    source_pairs = sg.source_seed_pairs(source_plan)
    previous = op.previous_multiseed_pairs(getattr(args, "multiseed_run", None),
                                           source_plan)
    forbidden = set(source_pairs) | set(previous["pairs"])
    screen_pairs = op.choose_seed_pairs(lp.SCREEN_DESIGN["generator_seed"],
                                        lp.SCREEN_DESIGN["n_pairs"],
                                        forbidden_pairs=forbidden)
    observed_pairs = [[pair["random_seed"], pair["batch_seed"]] for pair in screen_pairs]
    if observed_pairs != [list(pair) for pair in lp.SCREEN_DESIGN["expected_pairs"]]:
        raise RuntimeError("le coppie della fase A non coincidono con quelle della "
                           "validazione del round locale dichiarate nel protocollo: "
                           + json.dumps(observed_pairs))
    validation_forbidden = forbidden | {
        (pair["random_seed"], pair["batch_seed"]) for pair in screen_pairs}
    validation_pairs = op.choose_seed_pairs(lp.VALIDATION_DESIGN["generator_seed"],
                                            lp.VALIDATION_DESIGN["n_pairs"],
                                            forbidden_pairs=validation_forbidden)
    screening_tasks = op.build_screening_tasks(configs, screen_pairs)
    screening_counts = op.validate_screening(screening_tasks, configs, screen_pairs)
    seed_disjoint = {
        "source_plan_pairs": len(source_pairs),
        "previous_multiseed": previous,
        "screening_pairs": [[pair["random_seed"], pair["batch_seed"]]
                            for pair in screen_pairs],
        "validation_pairs": [[pair["random_seed"], pair["batch_seed"]]
                             for pair in validation_pairs],
        "screening_disjoint_from_previous": not (
            {(pair["random_seed"], pair["batch_seed"]) for pair in screen_pairs}
            & forbidden),
        "validation_disjoint_from_screening": not (
            {(pair["random_seed"], pair["batch_seed"]) for pair in validation_pairs}
            & {(pair["random_seed"], pair["batch_seed"]) for pair in screen_pairs}),
    }
    protocol_sha256 = hashlib.sha256(canonical(lp.as_dict()).encode("utf-8")).hexdigest()
    source_plan_sha256 = sha256_file(source_plan_path)
    plan = plan_override or build_plan(
        run, source_plan_path, source_plan, center, provenance, configs, shortfalls,
        screening_tasks, screen_pairs, validation_pairs, reference_run,
        reference_fingerprint, protocol_sha256,
        multiseed_run=getattr(args, "multiseed_run", None),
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
        "multiseed_run": str(getattr(args, "multiseed_run", "") or "") or None,
        "resume_state": resume["state"], "plan_sha256": plan["sha256"],
        "previous_stop_archived": previous_stop})
    json_safe.write_json(out / "input_fingerprint.json", reference_fingerprint)
    json_safe.write_json(out / "source_validation.json", validation)
    json_safe.write_json(out / "versions.json", {
        "python": sys.version, "numpy": np.__version__,
        "protocol_sha256": protocol_sha256, "code_sha256": code["sha256"],
        "source_plan_sha256": source_plan_sha256, "plan_sha256": plan["sha256"],
        "matplotlib_available": _matplotlib_available(),
        "pandas": getattr(__import__("pandas"), "__version__", None),
        "backend": backend_versions(),
        "automind_bootstrap": bootstrap,
        "backend_note": ("AutoMIND/Brian/sbi sono riportati solo se importabili in "
                         "questo ambiente; sui nodi di login possono essere "
                         "'unavailable' mentre il job di calcolo li registra reali"),
        "prior_contract_check": contract_check,
        "written_utc": utc()})
    json_safe.write_json(out / "resume_fingerprint.json", fingerprint)
    json_safe.write_json(out / "code_fingerprint.json", code)
    json_safe.write_json(out / "prior_bounds.json",
                         {"bounds": bounds.tolist(),
                          "sha256": fingerprint["prior_bounds_sha256"]})
    json_safe.write_json(out / "bounds_check.json", bounds_check)
    json_safe.write_json(out / "seed_disjoint.json", seed_disjoint)
    json_safe.write_json(out / "oat_plan.json", {
        "counts": oat["counts"], "shortfalls": shortfalls,
        "variants": [{key: config.get(key) for key in (
            "config_id", "dimension_index", "dimension_name", "direction",
            "requested_delta", "actual_delta", "clamped", "theta_sha256",
            "family", "label", "steps", "outside_prior")}
            for config in configs if config["kind"] == "variant"]})
    write_plan(run, plan)
    json_safe.write_json(out / "protocol.json",
                         {"protocol": lp.as_dict(), "sha256": protocol_sha256})
    lp.write(out / lp.PROTOCOL_FILE)
    stage(run, "plan", plan_sha256=plan["sha256"], counts=plan["counts"],
          source_plan_sha256=source_plan_sha256)
    log("Piano OAT: %d configurazioni (%d varianti, %d omesse), %d task di "
        "screening, resume=%s" % (len(configs), oat["counts"]["kept_variants"],
                                  oat["counts"]["omitted"], len(screening_tasks),
                                  resume["state"]))

    tasks_dir = out / TASK_SUBDIR
    budget_seconds = float(getattr(args, "time_budget_hours", 5.0)) * 3600.0
    deadline = time.time() + budget_seconds
    stop_flag = {"requested": False}

    def deadline_epoch():
        if run_state.stop_request(run):
            stop_flag["requested"] = True
        if stop_flag["requested"]:
            return time.time()
        return deadline

    # ---------------- stadio 1: screening ----------------
    (_, _, _, prepare_failures, feature_errors, pool_results,
     partial_reasons, prepare_failed_screen) = _run_stage(
        stage_name="screen", tasks=screening_tasks, configs=configs,
        args=args, run=run, out=out, tasks_dir=tasks_dir,
        reference_run=reference_run, modules=modules, prior_dict=prior_dict,
        deadline_epoch=deadline_epoch, env=env, code_dir=code_dir,
        reference=None, synthetic=synthetic)
    reference = la.reference_bundle(reference_run)
    json_safe.write_json(out / "reference_bundle.json", {
        "official": reference["official"], "flat": reference["flat"],
        "event_state": reference["event"].get("state"),
        "event_epochs": reference["event"].get("n_epochs_with_recomputed_profile"),
        "background": json_view(reference["background"]),
        "plot": reference["plot"]})
    screening_records, screening_metric_errors = la.analyze_run(
        run, screening_tasks, reference,
        pool_states={item["task"]: item.get("state") for item in pool_results},
        log=log)
    json_safe.write_json(out / "screening_metrics_errors.json",
                         {"errors": screening_metric_errors})
    screening_summaries = _summaries_by_config(
        screening_records, configs, reference, "screening")
    write_csv(out / "per_task_screening.csv",
              [flatten_record(record) for record in screening_records])
    json_safe.write_json(out / "screening_summaries.json",
                         {"summaries": screening_summaries,
                          "reference": json_view(reference["background"])})
    screening_gate = _screening_gate(screening_tasks, tasks_dir, run,
                                     prepare_failed_screen)
    json_safe.write_json(out / "screening_gate.json", screening_gate)
    stage(run, "screening", records=len(screening_records),
          gate_complete=screening_gate["complete"])

    selection_payload, selection_state, selection_divergence = None, (
        "not_computed"), None
    partial_reasons.extend(_output_integrity_reasons(
        screening_records, screening_tasks, run, out, screening_metric_errors,
        "screening"))
    if screening_gate["complete"]:
        payload, selection_state, selection_divergence = _select_candidates(
            out, screening_records, len(screen_pairs), partial_reasons)
        selection_payload = payload
        stage(run, "selection", selected=selection_payload["selected"],
              state=selection_state)
        log("Selezione (%s): idonei=%d, fronte=%s, selezionati=%s"
            % (selection_state, selection_payload["n_eligible_candidates"],
               selection_payload["front"], selection_payload["selected"]))
    else:
        partial_reasons.append("gate di screening non completo: "
                               + ", ".join(screening_gate["reasons"]))
        log("Screening non completo: nessuna selezione (gate).")

    validation_tasks, validation_records, validation_summaries = [], [], []
    validation_prepare_failed, validation_metric_errors = [], []
    validation_gate = None
    validation_counts = None
    validation_state = {
        "state": "skipped_screening_incomplete",
        "reason": ("selezione non calcolata: il gate di screening non e' completo; "
                   "al resume si riprende lo screening prima della selezione")}
    if selection_payload is not None:
        if not selection_payload["selected"]:
            validation_state = {
                "state": "skipped_no_candidates",
                "reason": ("nessun candidato idoneo sul fronte: la fase B e' saltata "
                           "per non eseguire 7 task del solo centro senza confronto"),
                "selection_empty": True}
        else:
            by_id = {config["config_id"]: config for config in configs}
            selected_configs = [by_id[identifier] for identifier
                                in selection_payload["selected"]]
            validation_configs = [by_id["center_0018"]] + selected_configs
            validation_tasks = op.build_validation_tasks(validation_configs,
                                                         validation_pairs)
            validation_counts = op.validate_validation(validation_tasks,
                                                       validation_configs,
                                                       validation_pairs)
            json_safe.write_json(out / "validation_plan.json", {
                "configs": [config["config_id"] for config in validation_configs],
                "seed_pairs": validation_pairs, "tasks": validation_tasks,
                "counts": validation_counts,
                "selection_sha256": selection_payload["sha256"]})
            (_, _, _, v_failures, v_feature_errors, v_pool, v_partial,
             validation_prepare_failed) = _run_stage(
                stage_name="validation", tasks=validation_tasks,
                configs=validation_configs, args=args, run=run, out=out,
                tasks_dir=tasks_dir, reference_run=reference_run, modules=modules,
                prior_dict=prior_dict, deadline_epoch=deadline_epoch, env=env,
                code_dir=code_dir, reference=reference, synthetic=synthetic)
            prepare_failures = prepare_failures + v_failures
            feature_errors = feature_errors + v_feature_errors
            partial_reasons = partial_reasons + v_partial
            # Le righe di metrica e i CSV della validazione esistono SEMPRE, anche
            # se il gate non e' completo: un checkpoint parziale deve contenere
            # tutto il lavoro completato, non solo la parte di screening.
            validation_records, validation_metric_errors = la.analyze_run(
                run, validation_tasks, reference,
                pool_states={item["task"]: item.get("state") for item in v_pool},
                log=log)
            json_safe.write_json(out / "validation_metrics_errors.json",
                                 {"errors": validation_metric_errors})
            validation_summaries = _summaries_by_config(
                validation_records, validation_configs, reference, "validation")
            write_csv(out / "per_task_validation.csv",
                      [flatten_record(record) for record in validation_records])
            json_safe.write_json(out / "validation_summaries.json",
                                 {"summaries": validation_summaries,
                                  "reference": json_view(reference["background"])})
            validation_gate = _screening_gate(validation_tasks, tasks_dir, run,
                                              validation_prepare_failed)
            json_safe.write_json(out / "validation_gate.json", validation_gate)
            partial_reasons.extend(_output_integrity_reasons(
                validation_records, validation_tasks, run, out,
                validation_metric_errors, "validazione"))
            if validation_gate["complete"]:
                validation_state = {"state": "validated",
                                    "selected": selection_payload["selected"],
                                    "counts": validation_counts}
                stage(run, "validation", records=len(validation_records),
                      selected=selection_payload["selected"])
            else:
                validation_state = {
                    "state": "incomplete",
                    "reason": ("validazione non completa: "
                               + ", ".join(validation_gate["reasons"])),
                    "counts": validation_counts}
                stage(run, "validation_partial",
                      records=len(validation_records),
                      not_terminal=len(validation_gate["not_terminal"]))

    all_records = screening_records + validation_records
    all_tasks = screening_tasks + validation_tasks
    manifest = save_manifest(out, run, all_tasks)
    counts = _run_counts(all_tasks, run)
    counts.update({
        "configs": plan["counts"]["configs"],
        "variants": plan["counts"]["variants"],
        "omitted_variants": plan["counts"]["omitted_variants"],
        "screening_tasks": len(screening_tasks),
        "validation_tasks_planned": len(validation_tasks),
        "validation_tasks_max": plan["counts"]["validation_tasks_max"],
        "tasks_total_planned": len(all_tasks),
        "tasks_max_contract": lp.as_dict()["n_tasks_max"]})

    # Render all seven slots even when only part of validation completed.
    validation_ran = bool(validation_tasks)
    figures_report = _render_figures(out, all_records, screening_summaries,
                                     validation_summaries, reference, configs,
                                     selection_payload, validation_ran)
    stage(run, "figures", rendered=figures_report.get("rendered"),
          skipped=figures_report.get("skipped"),
          missing_mandatory=figures_report.get("missing_mandatory"))
    figures_partial = bool(figures_report.get("error_traceback")
                           or figures_report.get("missing_mandatory")
                           or figures_report.get("skipped_details")
                           or figures_report.get("spec_problems"))
    if figures_partial:
        partial_reasons.append("figure: %d saltate, %d obbligatorie mancanti"
                               % (figures_report.get("skipped", 0),
                                  len(figures_report.get("missing_mandatory") or [])))
    if feature_errors:
        partial_reasons.append("errori di feature: %d" % len(feature_errors))
    exhausted = [item["task"] for item in all_tasks
                 if not la.task_is_definitive(Path(tasks_dir) / item["task"])
                 and start_count(run, item["task"]) >= MAX_ATTEMPTS_TOTAL]
    if exhausted:
        partial_reasons.append("tentativi esauriti su %d task: %s"
                               % (len(exhausted), ", ".join(exhausted[:10])))

    checkpoint_pending = (not screening_gate["complete"]
                          or validation_state.get("state") == "incomplete")
    if checkpoint_pending:
        checkpoint_stage = ("screening" if not screening_gate["complete"]
                            else "validation")
        return _finish_partial(
            run, out, all_records, selection_payload, partial_reasons,
            checkpoint_stage, reference, configs, started,
            synthetic_fixture=synthetic, screening_summaries=screening_summaries,
            validation_summaries=validation_summaries,
            validation_state=validation_state, selection_state=selection_state,
            selection_divergence=selection_divergence,
            sensitivity_table=_sensitivity_table(screening_records, configs, center),
            paired_validation=_paired_validation(validation_records, reference),
            counts=counts, screening_gate=screening_gate,
            validation_gate=validation_gate, figures_report=figures_report,
            manifest=manifest, prepare_failures=prepare_failures,
            feature_errors=feature_errors,
            metric_errors=screening_metric_errors + validation_metric_errors,
            resume_state=resume["state"])

    # Figure ed errori di feature sono gia' registrati sopra (prima del
    # checkpoint): qui si aggiungono solo i task rimasti non definitivi.
    retries_exhausted = [record for record, item in
                         zip(screening_records + validation_records, all_tasks)
                         if not la.task_is_definitive(
                             Path(tasks_dir) / item["task"])]
    if retries_exhausted:
        partial_reasons.append("tentativi esauriti su %d task"
                               % len(retries_exhausted))
    partial = bool(partial_reasons)
    exit_code = EXIT_PARTIAL if partial else EXIT_OK

    summary = {
        "protocol": lp.PROTOCOL_NAME, "protocol_sha256": protocol_sha256,
        "plan_sha256": plan["sha256"],
        "source_plan": str(source_plan_path),
        "source_plan_sha256": source_plan_sha256,
        "source_plan_declared_sha256": source_plan.get("sha256"),
        "source_validation": validation,
        "versions": read_json(out / "versions.json", {}),
        "reference_run": str(reference_run),
        "reference_run_fingerprint_sha256": reference_fingerprint["sha256"],
        "multiseed_run": str(getattr(args, "multiseed_run", "") or "") or None,
        "synthetic_fixture": synthetic,
        "selection_provenance": provenance,
        "oat_counts": oat["counts"], "shortfalls": shortfalls,
        "configs": plan["configs"],
        "screening_seed_pairs": screen_pairs,
        "validation_seed_pairs": validation_pairs,
        "seed_disjoint": seed_disjoint,
        "counts": {key: value for key, value in counts.items()
                   if key != "per_task_starts"},
        "prepare_failures": prepare_failures,
        "feature_errors": feature_errors,
        "metric_errors": screening_metric_errors + validation_metric_errors,
        "selection": selection_payload,
        "selection_state": selection_state,
        "selection_divergence": selection_divergence,
        "screening_summaries": screening_summaries,
        "validation_state": validation_state,
        "validation_summaries": validation_summaries,
        "paired_validation": _paired_validation(validation_records, reference),
        "sensitivity_table": _sensitivity_table(screening_records, configs, center),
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
        "partial": partial, "partial_reasons": partial_reasons,
        "exit_code": exit_code, "resume_state": resume["state"],
        "resume_fingerprint_sha256": fingerprint["sha256"],
        "previous_stop_archived": previous_stop,
        "finished_utc": utc(), "wall_seconds": time.monotonic() - started,
    }
    json_safe.write_json(out / "locale_summary.json", summary)

    import report_locale
    report = report_locale.markdown(summary, all_records, manifest,
                                    selection_payload)
    (out / "REPORT_ADATTAMENTO.md").write_text(report, encoding="utf-8",
                                                    newline="\n")
    stage(run, "report", report=str(out / "REPORT_ADATTAMENTO.md"),
          exit_code=exit_code, partial=partial)

    archive_path = run / ARCHIVE_NAME
    status = {
        "state": "finished", "exit_code": exit_code, "finished_utc": utc(),
        "partial": partial, "partial_reasons": partial_reasons,
        "prepare_failures": len(prepare_failures),
        "feature_errors": len(feature_errors),
        "counts": summary["counts"], "selected": selection_payload["selected"],
        "figures": {"backend": figures_report.get("backend"),
                    "rendered": figures_report.get("rendered"),
                    "skipped": figures_report.get("skipped"),
                    "missing_mandatory": figures_report.get("missing_mandatory"),
                    "spec_problems": figures_report.get("spec_problems"),
                    "error_traceback": bool(figures_report.get("error_traceback"))},
        "wall_seconds": time.monotonic() - started,
        "report": str(out / "REPORT_ADATTAMENTO.md"),
        "archive": str(archive_path), "archive_state": "built",
        "previous_stop_archived": previous_stop,
    }
    json_safe.write_json(out / "run_status.json", status)
    run_state.write_job_exit(
        run, exit_code,
        state=("completed_for_review" if exit_code == EXIT_OK
               else "partial_for_review"),
        extra={"partial": partial, "partial_reasons": partial_reasons,
               "report": str(out / "REPORT_ADATTAMENTO.md"),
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
    log("Rapporto: " + str(out / "REPORT_ADATTAMENTO.md"))
    log("Archivio da scaricare: " + str(archive))
    return exit_code


def build_oat_configs(center, bounds, configs_override=None):
    if configs_override is not None:
        configs = list(configs_override["configs"])
        variants = [config for config in configs if config["kind"] == "variant"]
        shortfalls = list(configs_override.get("shortfalls") or [])
        return {"center": next((config for config in configs
                                if config["kind"] == "center"), None),
                "variants": variants, "configs": configs, "shortfalls": shortfalls,
                "counts": {"dimensions": len(fc.THETA_NAMES),
                           "requested_variants": len(lp.DOSE_CONFIGS),
                           "kept_variants": len(variants),
                           "omitted": len(shortfalls), "configs": len(configs),
                           "outside_prior": sum(1 for config in variants
                                                if config.get("outside_prior")),
                           "expected_configs": 1 + len(lp.DOSE_CONFIGS)}}
    return op.build_configs(center, bounds)


def _run_stage(stage_name, tasks, configs, args, run, out, tasks_dir, reference_run,
               modules, prior_dict, deadline_epoch, env, code_dir, reference,
               synthetic):
    """Prepara i task, simula SOLO i preparati e colleziona le feature nuove.

    Un task la cui preparazione fallisce non viene mai mandato al simulatore: il
    suo motivo finisce in `<stage>_prepare_failures.json` e il task resta non
    terminale per il gate.
    """
    partial_reasons = []
    prepared, prepare_failures, prepare_contract = prepare_tasks(
        tasks, tasks_dir, args.params, prior_dict, modules["data_utils"],
        overwrite=False, second_unit=modules.get("second_unit"), run=run)
    prepare_failed = set(prepare_contract.get("failed_tasks") or [])
    prepared_ids = {item["task"] for item in prepared}
    json_safe.write_json(out / ("%s_prepare_failures.json" % stage_name),
                         {"failures": prepare_failures,
                          "contract": prepare_contract})
    seed_check = verify_seed_propagation(prepared, tasks_dir)
    json_safe.write_json(out / ("%s_seed_propagation.json" % stage_name), seed_check)
    if not seed_check["ok"]:
        raise RuntimeError("propagazione dei semi incoerente (%s): %s"
                           % (stage_name, "; ".join(seed_check["problems"])))
    if prepare_failures:
        partial_reasons.append("preparazione %s: %d task falliti"
                               % (stage_name, len(prepare_failures)))
    if not prepare_contract.get("all_durations_ok", True):
        partial_reasons.append("contratto di durata non rispettato (%s)" % stage_name)
    if getattr(args, "skip_sims", False):
        pool_results = []
        log("Simulazioni saltate su richiesta (--skip-sims) per lo stadio "
            + stage_name + ".")
        json_safe.write_json(out / ("%s_pool_results.json" % stage_name),
                             {"results": [], "skipped_resume": []})
    else:
        runnable = [item for item in tasks if item["task"] in prepared_ids]
        skipped_unprepared = len(tasks) - len(runnable)
        if skipped_unprepared:
            log("%s: %d task NON preparati e quindi non inviati al simulatore"
                % (stage_name, skipped_unprepared))
        done_before, pending = pending_tasks(runnable, tasks_dir, run)
        log("%s: resume %d completati, %d da eseguire (max %d avvii per task)"
            % (stage_name, len(done_before), len(pending), MAX_ATTEMPTS_TOTAL))
        for item in pending:
            folder = Path(tasks_dir) / item["task"]
            if la.task_state(folder)[0] is not None:
                archive_previous_attempts([item], tasks_dir, run)
        pool_results = simulate_tasks(
            pending, tasks_dir, reference_run, args.params, run, code_dir,
            args.workers, args.per_sim_walltime, deadline_epoch, env=env)
        # Launch counters are already durable in simulate_tasks.command.
        starts = {item["task"]: start_count(run, item["task"])
                  for item in pool_results
                  if item.get("state") != "not_run_deadline"}
        json_safe.write_json(out / ("%s_pool_results.json" % stage_name),
                             {"results": pool_results,
                              "starts_after_pool": starts,
                              "not_run_deadline": [
                                  item["task"] for item in pool_results
                                  if item.get("state") == "not_run_deadline"],
                              "prepare_failed_not_sent": sorted(prepare_failed),
                              "skipped_resume": [{"task": task, "state": state}
                                                 for task, state in done_before]})
    features, feature_errors = collect_features(tasks, tasks_dir, out)
    json_safe.write_json(out / ("%s_feature_errors.json" % stage_name),
                         {"errors": feature_errors})
    return [], [], features, prepare_failures, feature_errors, pool_results, \
        partial_reasons, sorted(prepare_failed)


def _screening_gate(tasks, tasks_dir, run, prepare_failed=()):
    """Un gate e' completo solo se OGNI task e' terminale secondo la policy.

    Un task la cui PREPARAZIONE e' fallita non e' terminale: non e' mai stato
    mandato al simulatore e il run non puo' dichiararsi completo.
    """
    reasons, not_terminal = [], []
    prepare_failed = set(prepare_failed or ())
    for item in tasks:
        task = item["task"]
        if task in prepare_failed:
            not_terminal.append({"task": task, "state": "prepare_failed",
                                 "starts": start_count(run, task)})
            continue
        folder = Path(tasks_dir) / task
        if la.task_is_definitive(folder):
            continue
        starts = start_count(run, task)
        if starts >= MAX_ATTEMPTS_TOTAL:
            continue
        state, _status, _analysis = la.task_state(folder)
        not_terminal.append({"task": task, "state": state, "starts": starts})
    if not_terminal:
        missing = sum(1 for item in not_terminal
                      if item["state"] in (None, "prepare_failed"))
        reasons.append("%d task non terminali (%d preparazione/mai avviati)"
                       % (len(not_terminal), missing))
    return {"complete": not not_terminal, "n_tasks": len(tasks),
            "not_terminal": not_terminal[:40], "reasons": reasons,
            "max_attempts_total": MAX_ATTEMPTS_TOTAL,
            "n_prepare_failed": len([item for item in not_terminal
                                     if item["state"] == "prepare_failed"])}


def _summaries_by_config(records, configs, reference, stage_label):
    summaries = []
    for config in configs:
        subset = [record for record in records
                  if record["config_id"] == config["config_id"]]
        summary = la.summarize_records(subset, reference, same_seed_group=stage_label)
        summary["theta_sha256"] = config["theta_sha256"]
        summary["dimension_index"] = config.get("dimension_index")
        summary["dimension_name"] = config.get("dimension_name")
        summary["direction"] = config.get("direction")
        summary["actual_delta"] = config.get("actual_delta")
        summary["clamped"] = config.get("clamped")
        summaries.append(summary)
    return summaries


def _finite_stats(values):
    """Statistiche SOLO sui valori finiti, con n e n_missing espliciti."""
    array = np.asarray([np.nan if value is None else value for value in values],
                       dtype=float)
    finite = array[np.isfinite(array)]
    stats = {"n": int(finite.size), "n_missing": int(array.size - finite.size),
             "median": None, "q25": None, "q75": None, "min": None, "max": None}
    if finite.size:
        stats.update({"median": float(np.median(finite)),
                      "q25": float(np.percentile(finite, 25)),
                      "q75": float(np.percentile(finite, 75)),
                      "min": float(finite.min()), "max": float(finite.max())})
    return stats


def _paired_validation(validation_records, reference):
    """Differenze appaiate per-seme candidato-centro, con le 7 righe ESPLICITE.

    Non si salvano solo array anonimi: per ogni asse (e per ogni feature
    ufficiale) vengono conservate le 7 righe pianificate con seme, task, valore
    del centro, valore del candidato, delta e MOTIVO quando il delta manca. Le
    statistiche usano solo i delta finiti e riportano `n` e `n_missing`.
    """
    n_seeds = int(lp.VALIDATION_DESIGN["n_pairs"])
    center_records = {int(record["seed_index"]): record for record in
                      validation_records if record["config_id"] == "center_0018"}
    candidates = sorted({record["config_id"] for record in validation_records
                         if record["config_id"] != "center_0018"})
    block = {"reference_scale": {
        "L": {"reference_late_area_fraction": (reference.get("flat") or {}).get(
            "late_area_fraction"), "scale": 0.1},
        "G": {"reference_gap_median_over_peak": (reference.get("background") or {}).get(
            "gap_median_over_peak"), "scale": 0.05},
        "D": {"reference_duty_fraction": (reference.get("background") or {}).get(
            "duty_fraction"), "scale": 0.05}},
        "axes": list(sel.AXES), "n_validation_seeds": len(center_records),
        "n_validation_seeds_planned": n_seeds,
        "center_rows": [], "candidates": {},
        "note": ("differenze appaiate per-seme sui SOLI 7 semi di validazione; "
                 "un delta mancante resta null con motivo, mai zero")}
    for index in range(1, n_seeds + 1):
        record = center_records.get(index)
        block["center_rows"].append({
            "index": index, "task": (record or {}).get("task"),
            "random_seed": (record or {}).get("random_seed"),
            "batch_seed": (record or {}).get("batch_seed"),
            "state": (record or {}).get("state"),
            "present": record is not None,
            "reason": None if record is not None else "task del centro mancante",
            "components": (record or {}).get("components"),
            "official": (record or {}).get("official")})
    for config_id in candidates:
        by_index = {int(record["seed_index"]): record for record in validation_records
                    if record["config_id"] == config_id}
        per_axis, per_feature = {}, {}
        for axis in sel.AXES:
            rows = []
            for index in range(1, n_seeds + 1):
                center = center_records.get(index)
                other = by_index.get(index)
                center_value = (center or {}).get("components", {}).get(axis) \
                    if center is not None else None
                candidate_value = (other or {}).get("components", {}).get(axis) \
                    if other is not None else None
                row = {"index": index,
                       "random_seed": (other or center or {}).get("random_seed"),
                       "batch_seed": (other or center or {}).get("batch_seed"),
                       "center_task": (center or {}).get("task"),
                       "candidate_task": (other or {}).get("task"),
                       "center_value": center_value, "candidate_value": candidate_value,
                       "delta": None, "state": "ok", "reason": None}
                if center is None or other is None:
                    row.update({"state": "missing",
                                "reason": "task di validazione mancante per questo "
                                          "seme"})
                elif center_value is None or candidate_value is None:
                    row.update({"state": "not_evaluable",
                                "reason": "componente non finito o non calcolabile"})
                elif not (la._finite(center_value) and la._finite(candidate_value)):
                    row.update({"state": "not_evaluable",
                                "reason": "componente non finito"})
                else:
                    row["delta"] = float(candidate_value) - float(center_value)
                rows.append(row)
            stats = _finite_stats([row["delta"] for row in rows])
            stats["rows"] = rows
            stats["n_expected"] = n_seeds
            per_axis[axis] = stats
        for name in fc.FEATURES_6:
            rows = []
            for index in range(1, n_seeds + 1):
                center = center_records.get(index)
                other = by_index.get(index)
                center_value = (center or {}).get("official", {}).get(name) \
                    if center is not None else None
                candidate_value = (other or {}).get("official", {}).get(name) \
                    if other is not None else None
                row = {"index": index,
                       "random_seed": (other or center or {}).get("random_seed"),
                       "batch_seed": (other or center or {}).get("batch_seed"),
                       "center_task": (center or {}).get("task"),
                       "candidate_task": (other or {}).get("task"),
                       "center_value": center_value, "candidate_value": candidate_value,
                       "delta": None, "state": "ok", "reason": None}
                if center is None or other is None:
                    row.update({"state": "missing",
                                "reason": "task di validazione mancante per questo "
                                          "seme"})
                elif not (la._finite(center_value) and la._finite(candidate_value)):
                    row.update({"state": "not_evaluable",
                                "reason": "feature ufficiale assente o non finita"})
                else:
                    row["delta"] = float(candidate_value) - float(center_value)
                rows.append(row)
            per_feature[name] = {**_finite_stats([row["delta"] for row in rows]),
                                 "rows": rows, "n_expected": n_seeds}
        block["candidates"][config_id] = {"per_axis": per_axis,
                                          "official_features": per_feature}
    return block


def _sensitivity_table(screening_records, configs, center):
    """Effetto locale di +/- ciascuna dimensione sul centro (mediana dei 3 semi)."""
    reference_rows = [record for record in screening_records
                      if record["config_id"] == "center_0018"]
    center_axes = {axis: _median_safe([(record.get("components") or {}).get(axis)
                                       for record in reference_rows])
                   for axis in sel.AXES}
    table = []
    for config in configs:
        if config["kind"] != "variant":
            continue
        rows = [record for record in screening_records
                if record["config_id"] == config["config_id"]]
        axes = {axis: _median_safe([(record.get("components") or {}).get(axis)
                                    for record in rows]) for axis in sel.AXES}
        deltas = {axis: (None if axes[axis] is None or center_axes[axis] is None
                         else axes[axis] - center_axes[axis]) for axis in sel.AXES}
        table.append({
            "config_id": config["config_id"],
            "dimension_index": config["dimension_index"],
            "dimension_name": config["dimension_name"],
            "direction": config["direction"],
            "requested_delta": config["requested_delta"],
            "actual_delta": config["actual_delta"], "clamped": config["clamped"],
            "n_runs": len(rows), "axes": axes, "delta_vs_center": deltas})
    table.sort(key=lambda row: (row["dimension_index"],
                                0 if row["direction"] == "minus" else 1))
    return {"center_axes": center_axes, "center_config_id": "center_0018",
            "rows": table,
            "note": ("una dimensione alla volta, 3 semi appaiati per configurazione; "
                     "delta = mediana(variante) - mediana(centro) sulla stessa lista "
                     "di semi")}


def _median_safe(values):
    finite = [float(value) for value in values
              if value is not None and np.isfinite(float(value))]
    if len(finite) != len(values) or not finite:
        return None
    return float(np.median(finite))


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
    components = record.get("components") or {}
    row = {
        "task": record.get("task"), "config_id": record.get("config_id"),
        "source_task": record.get("source_task"), "kind": record.get("kind"),
        "role": record.get("role"), "label": record.get("label"),
        "seed_index": record.get("seed_index"),
        "dimension_index": record.get("dimension_index"),
        "dimension_name": record.get("dimension_name"),
        "direction": record.get("direction"),
        "actual_delta": record.get("actual_delta"), "clamped": record.get("clamped"),
        "random_seed": record.get("random_seed"),
        "batch_seed": record.get("batch_seed"),
        "state": record.get("state"), "pool_state": record.get("pool_state"),
        "prepared": record.get("prepared"),
        "worker_attempted": record.get("worker_attempted"),
        "timeout": record.get("timeout"),
        "trace_available": record.get("trace_available"),
        "axis_temporal": axes.get("temporal"), "axis_shape": axes.get("shape"),
        "axis_joint": axes.get("joint"), "axis_event_qc": axes.get("event_qc"),
        "axis_background_gap": axes.get("background_gap"),
        "component_T": components.get("T"), "component_S": components.get("S"),
        "component_L": components.get("L"), "component_G": components.get("G"),
        "component_D": components.get("D"),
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
    }
    for name in fc.FEATURES_4:
        row["temporal_error_" + name] = (record.get("screening_error") or {}).get(name)
    for name in fc.FEATURES_6:
        row["official_" + name] = (record.get("official") or {}).get(name)
    for key in rp.NEW_FEATURE_KEYS:
        row["new_" + key] = (record.get("flat") or {}).get(key)
    return row


def json_view(payload):
    if not payload:
        return payload
    arrays = ("t", "rate", "gap_mask", "window_t", "window_rate", "gap_t",
              "gap_rate", "masked_rate")
    return {key: value for key, value in payload.items() if key not in arrays}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Round locale OAT attorno alla theta 0018 (<=199 task).")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--source-plan", required=True, type=Path)
    parser.add_argument("--reference-run", required=True, type=Path)
    parser.add_argument("--multiseed-run", type=Path, default=None)
    parser.add_argument("--audit-run", type=Path, default=None)
    parser.add_argument("--code-dir", type=Path, default=None)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--prior-sha256")
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    parser.add_argument("--per-sim-walltime", type=float,
                        default=lp.RESOURCES["per_task_timeout_s"])
    parser.add_argument("--time-budget-hours", type=float,
                        default=lp.RESOURCES["soft_budget_hours"])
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
    print("Exit code round locale 0018: " + str(code))
    return code


if __name__ == "__main__":
    sys.exit(main())
