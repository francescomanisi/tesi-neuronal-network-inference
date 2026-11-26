#!/usr/bin/env python3
"""Round mirato v1 — JOB 1: dataset con tracce, nessun training.

Flusso (tutto sotto `<run>` nuovo, mai dentro il run di riferimento):

1. protocollo + fingerprint degli input + piano immutabile (selezione 1000+500
   righe di training e 500 perturbazioni) con lock del run;
2. preparazione idempotente delle cartelle dei task e risimulazione con
   `ppc_worker --drop-raw` attraverso `pool_runner` (vero pool di processi,
   timeout per task, deadline globale, stop su segnale);
3. feature nuove (forma, bande, riverberazioni) per OGNI task e per il
   riferimento, con la stessa funzione, salvate subito e atomicamente;
4. rapporti, figure e archivio condivisibile; le tracce compresse restano sul
   run con un manifest esplicito.

Resume: i task con esito definitivo registrato NON vengono rieseguiti; il piano
immutabile e il fingerprint degli input devono coincidere o il resume si ferma.
Un errore in una fase non cancella le precedenti e finisce nel rapporto.
Exit: 0 ok, 3 parziale, 2 errore.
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

import classifier
import dataset_selection as ds
import feature_contract as fc
import json_safe
import round_protocol as rp
import run_state
import shape_features as sf

ANALYSIS_SEED = 2026093003
EXIT_OK, EXIT_ERROR, EXIT_PARTIAL = 0, 2, 3
TASK_SUBDIR = "tasks"
FEATURE_SUBDIR = "features"
LOG_SUBDIR = "logs"
TERMINAL_STATES = ("analyzed", "insufficient_bursts", "early_stopped",
                   "simulation_error", "simulator_empty_return", "duration_mismatch",
                   "duration_contract_mismatch", "missing_features",
                   "features_out_of_domain")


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
    except (OSError, json.JSONDecodeError):
        return default


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      default=str)


def automind():
    """Import nell'ordine richiesto da AutoMIND (brian2, sim, poi utils)."""
    import brian2  # noqa: F401
    from automind.sim import b2_interface, runners  # noqa: F401
    from automind.utils import analysis_utils, data_utils
    import quality_core
    return {"compute": analysis_utils.compute_summary_features,
            "quality": quality_core.analyze, "data_utils": data_utils,
            "second_unit": brian2.second}


# --------------------------------------------------------------------------- #
# Fingerprint degli input (immutabilita')
# --------------------------------------------------------------------------- #
INPUT_FILES = {
    "staged": ("staged/train.npz", "staged/validation.npz", "staged/test.npz"),
    "target": ("target/target.json", "target/analysis_options.pickle",
               "target/quality_summary.json", "target/quality_profiles.npz",
               "target/reference_trace.npz", "target/spikes_seconds_200p1.pickle"),
}


def input_fingerprint(reference_run):
    reference_run = Path(reference_run)
    fingerprint = {"reference_run": str(reference_run.resolve()), "files": {}}
    missing = []
    for group, names in INPUT_FILES.items():
        for name in names:
            path = reference_run / name
            if not path.is_file():
                missing.append(str(path))
                continue
            fingerprint["files"][name] = {"sha256": sha256_file(path),
                                          "bytes": int(path.stat().st_size)}
    fingerprint["missing"] = missing
    fingerprint["sha256"] = hashlib.sha256(
        canonical(fingerprint["files"]).encode("utf-8")).hexdigest()
    return fingerprint


# --------------------------------------------------------------------------- #
# Lock del run
# --------------------------------------------------------------------------- #
class RunLockError(RuntimeError):
    """Contesa, lock non recuperabile o recupero non autorizzato."""


class ResumeRefused(RuntimeError):
    """Resume rifiutato: le provenance del run non corrispondono a questo input.

    Un rifiuto NON deve toccare lo stato di un run esistente: viene registrato a
    parte (`resume_refused_<utc>.json`) e il run resta quello di prima.
    """


LOCK_NAME = ".round_mirato.lock"


def process_alive(pid):
    """True se il pid e' ancora vivo (anche se appartiene a un altro utente)."""
    if not isinstance(pid, int) or pid <= 0:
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
    """Lock del run con token di proprieta': libera solo il PROPRIO lock."""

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
            # Il file e' di un altro processo: non lo tocco.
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
    """Lock del run fail-closed.

    - lock di un ALTRO host: non viene mai toccato (serve un intervento umano);
    - lock dello stesso host: recuperato solo se il pid NON e' vivo E il recupero
      e' esplicito (`--recover-stale-lock`); il lock recuperato viene messo in
      quarantena nel run;
    - il rilascio cancella il file solo se il token e' ancora il nostro.
    """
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
                    "lock di un ALTRO host (%r, pid %r, creato %r): fail closed, non "
                    "tocco il lock. Verifica che quel run sia terminato e rimuovi il "
                    "file a mano, oppure rilancia con --recover-stale-lock dopo aver "
                    "confermato l'host." % (previous_host, previous_pid,
                                            previous.get("created_utc")))
            if process_alive(previous_pid):
                raise RunLockError(
                    "lock attivo dello stesso host (pid %r, creato %r): un'altra "
                    "sottoposizione sta girando, nessuna interferenza."
                    % (previous_pid, previous.get("created_utc")))
            if not recover_stale:
                raise RunLockError(
                    "lock dello stesso host con pid %r non piu' vivo: recupero NON "
                    "autorizzato. Rilancia con --recover-stale-lock se sei sicuro che "
                    "il run precedente sia terminato." % previous_pid)
            recoveries += 1
            if recoveries > 1:
                raise RunLockError("contesa durante il recupero del lock stantio")
            quarantine = run / (LOCK_NAME + ".stale_%s" % datetime.now(
                timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
            os.replace(path, quarantine)
            payload["stale_lock_quarantined"] = str(quarantine)
            payload["stale_lock_previous"] = previous
            log("lock stantio dello stesso host messo in quarantena: " + str(quarantine))
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
        return RunLock(run, payload["token"], payload, path)


def assert_run_disjoint(run, reference_run):
    """Cartella del run e run di riferimento devono essere disgiunti.

    Il controllo precede OGNI scrittura: un run dentro (o sopra) il riferimento
    potrebbe sovrascrivere dati che non sono nostri.
    """
    run = Path(run).resolve()
    reference = Path(reference_run).resolve()
    if run == reference:
        raise ValueError("cartella del run identica al run di riferimento: " + str(run))
    if run in reference.parents:
        raise ValueError("cartella del run DENTRO il run di riferimento: %s dentro %s"
                         % (run, reference))
    if reference in run.parents:
        raise ValueError("run di riferimento DENTRO la cartella del run: %s dentro %s"
                         % (reference, run))
    return {"run": str(run), "reference_run": str(reference)}


# --------------------------------------------------------------------------- #
# Provenance di resume: input, parametri, prior, codice, protocollo, piano
# --------------------------------------------------------------------------- #
CODE_SUFFIXES = (".py", ".json", ".md", ".sh", ".slurm", ".txt", ".csv")


def code_fingerprint(code_dir):
    """Digest di ogni file della copia immutabile del codice."""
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
                       code, protocol_sha256, plan_sha256):
    """Tutto cio' che rende un run riproducibile: se cambia, il resume si rifiuta."""
    params_path = Path(params_path)
    if not params_path.is_file():
        raise RuntimeError("dizionario dei parametri assente: " + str(params_path))
    payload = {
        "reference_inputs_sha256": reference_fingerprint["sha256"],
        "params": {"path": str(params_path.resolve()), "sha256": sha256_file(params_path)},
        "prior_sha256": prior_sha256,
        "prior_bounds_sha256": hashlib.sha256(
            canonical(np.asarray(bounds, dtype=float).tolist()).encode("utf-8")).hexdigest(),
        "code_sha256": code["sha256"], "code_files": code["files"],
        "code_dir": code["dir"],
        "protocol_sha256": protocol_sha256,
        "plan_sha256": plan_sha256,
    }
    payload["sha256"] = hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()
    return payload


def archive_previous_stop(run):
    """Archivia (e azzera) una richiesta di stop precedente, sotto lock."""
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
def build_plan(reference_run, fingerprint, staged, prior_bounds, modules, n_all=30,
               n_morph=10):
    target = (read_json(Path(reference_run) / "target" / "target.json", {}) or {}).get(
        "target", {})
    if not target:
        raise RuntimeError("target.json senza blocco 'target'")
    training, selection = ds.select_training(staged)
    centers, center_meta = ds.resolve_centers(reference_run, staged, target,
                                              n_all, n_morph)
    perturbations = ds.build_perturbations(centers, prior_bounds)
    tasks = []
    for row in training:
        tasks.append({
            "task": "tr_row%07d" % row["row_id"],
            "group": "training",
            "stratum": row["stratum"],
            "row_id": row["row_id"],
            "split": row["split"],
            "theta": row["theta"],
            "random_seed": int(row["random_seed"]),
            "batch_seed": int(row["batch_seed"]) if np.isfinite(row["batch_seed"]) else None,
            "selection_probability": row["selection_probability"],
            "shortfall_fill": row["shortfall_fill"],
            "split_group_key": row["split_group_key"],
            "features_csv": row["features_csv"],
            "circuit": int(row["row_id"]),
            "replicate": 0,
        })
    for item in perturbations:
        tasks.append({
            "task": item["task"],
            "group": "perturbazione",
            "stratum": "sigma_%03d" % int(round(item["sigma"] * 100)),
            "row_id": None,
            "split": item["center_split"],
            "theta": item["theta"],
            "random_seed": item["random_seed"],
            "batch_seed": item["batch_seed"],
            "sigma": item["sigma"],
            "center_rank": item["center_rank"],
            "center_row_id": item["center_row_id"],
            "center_task": item["center_task"],
            "theta_center": item["theta_center"],
            "noise_seed": item["noise_seed"],
            "clipped_dims": item["clipped_dims"],
            "clipped_names": item["clipped_names"],
            "n_clipped": item["n_clipped"],
            "clipped_fraction": item["clipped_fraction"],
            "max_clip_magnitude": item["max_clip_magnitude"],
            "proposal": item["proposal"],
            "split_group_key": item["split_group_key"],
            "circuit": int(item["center_rank"]),
            "replicate": int(item["task"].rsplit("_", 1)[1]),
        })
    identifiers = [item["task"] for item in tasks]
    if len(set(identifiers)) != len(identifiers):
        raise RuntimeError("piano con task duplicati")
    plan = {
        "protocol": rp.PROTOCOL_NAME,
        "protocol_sha256": hashlib.sha256(
            canonical(rp.as_dict()).encode("utf-8")).hexdigest(),
        "reference_run": str(Path(reference_run).resolve()),
        "reference_run_fingerprint_sha256": fingerprint["sha256"],
        "created_utc": utc(),
        "tasks": tasks,
        "selection": selection,
        "centers": centers,
        "center_meta": center_meta,
        "perturbation_cells": [
            {"center_rank": center["center_rank"], "sigma": sigma, "count": count}
            for center, sigma, count in ds.perturbation_cells(centers)],
        "counts": {
            "total": len(tasks),
            "training": sum(1 for item in tasks if item["group"] == "training"),
            "perturbazione": sum(1 for item in tasks if item["group"] == "perturbazione"),
            "training_with_subpeaks": sum(1 for item in tasks if item.get("stratum")
                                          == "with_subpeaks"),
            "training_without_subpeaks": sum(1 for item in tasks if item.get("stratum")
                                             == "without_subpeaks"),
        },
        "proposal_note": rp.PERTURBATION["nature"],
    }
    # L'hash copre il contenuto del piano, non il timestamp di creazione: il
    # resume ricalcola lo stesso piano e deve trovare lo stesso hash.
    plan["sha256"] = plan_hash(plan)
    return plan


def plan_hash(plan):
    payload = {key: value for key, value in plan.items()
               if key not in ("sha256", "created_utc")}
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


def write_plan(run, plan):
    json_safe.write_json(Path(run) / "plan.json", plan)
    (Path(run) / "plan_sha256.txt").write_text(
        plan["sha256"] + "  plan.json\n", encoding="utf-8", newline="\n")


def verify_resume(run, plan, reference_fingerprint, fingerprint):
    """Il resume deve trovare piano, input, parametri, prior, codice e protocollo uguali.

    La lettura delle provenance avviene PRIMA di qualunque scrittura: un run
    rifiutato non viene toccato.
    """
    run = Path(run)
    existing = read_json(run / "plan.json")
    if existing is None:
        return {"state": "fresh"}
    problems = []
    if existing.get("sha256") != plan.get("sha256"):
        problems.append("piano diverso: sha256 %s invece di %s" % (
            existing.get("sha256"), plan.get("sha256")))
    if existing.get("reference_run_fingerprint_sha256") != reference_fingerprint["sha256"]:
        problems.append("fingerprint degli input di riferimento diverso")
    stored = read_json(run / "resume_fingerprint.json")
    if stored is None:
        problems.append("provenance di resume assente (resume_fingerprint.json): "
                        "run non riproducibile, serve un run nuovo")
    else:
        for key in ("reference_inputs_sha256", "params", "prior_sha256",
                    "prior_bounds_sha256", "code_sha256", "protocol_sha256",
                    "plan_sha256"):
            if stored.get(key) != fingerprint.get(key):
                problems.append("resume fingerprint diverso per %s: %r invece di %r"
                                % (key, stored.get(key), fingerprint.get(key)))
        if stored.get("sha256") != fingerprint.get("sha256"):
            problems.append("sha256 del fingerprint di resume diverso")
    if problems:
        raise ResumeRefused(
            "resume rifiutato (input/parametri/prior/codice/protocollo/piano non "
            "immutabili): " + "; ".join(problems))
    return {"state": "resume", "plan_sha256": existing.get("sha256"),
            "resume_fingerprint_sha256": fingerprint["sha256"]}


# --------------------------------------------------------------------------- #
# Preparazione dei task (idempotente)
# --------------------------------------------------------------------------- #
EXPECTED_DURATION_S = 200.1
PREPARE_CALL = "data_utils.fill_params_dict(params_sim, frame, prior_dict, 1)"
PREPARE_PROVEN_CALLER = ("project/esplorazione_morfologia_v1/run_esplorazione.py:"
                         "prepare_neighbours")


def prepared_duration_seconds(params_run, second_unit=None):
    """Durata reale della simulazione dai parametri preparati.

    Convenzione verificata sul sorgente AutoMIND pinnato
    (`work/automind_official_alignment/automind/sim/runners.py` e
    `automind/utils/data_utils.py`): `params_settings.sim_time` e' in unita'
    brian2 e la durata in secondi e' `sim_time / brian2.second`. Un valore
    numerico semplice viene trattato come gia' in unita' della stessa scala
    (`second = 1 s`), come nel chiamante provato.
    """
    settings = (params_run or {}).get("params_settings") or {}
    if "sim_time" not in settings:
        return None, "params_settings.sim_time assente"
    value = settings["sim_time"]
    if hasattr(value, "units"):  # quantita' brian2
        if second_unit is None:
            return None, ("sim_time e' una quantita' brian2 e l'unita' 'second' non e' "
                          "disponibile: contratto di durata non verificabile")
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
    """Prepara `params_input.pickle` con la STESSA chiamata del chiamante provato.

    Chiamata: `PREPARE_CALL`, identica a
    `run_esplorazione.prepare_neighbours`. Oltre a copiare i semi, verifica che la
    durata REALE richiesta sia 200.1 s (`sim_time / brian2.second`) e non solo che
    la chiave esista: un task che non rispetta il contratto non viene preparato.
    """
    import pandas as pd
    tasks_dir = Path(tasks_dir)
    with Path(params_path).open("rb") as handle:
        params_sim = pickle.load(handle)
    prepared, failures = [], []
    durations = []
    for item in tasks:
        folder = tasks_dir / item["task"]
        folder.mkdir(parents=True, exist_ok=True)
        params_file = folder / "params_input.pickle"
        meta_file = folder / "task.json"
        if params_file.is_file() and meta_file.is_file() and not overwrite:
            prepared.append({**item, "reused_prepared": True, "duration_s": None})
            continue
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
                raise ValueError(
                    "durata reale della simulazione %.6f s invece di %.6f s "
                    "(sim_time/second): il task NON viene preparato"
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
                "state": "prepared", "task": item["task"], "group": item["group"],
                "stratum": item.get("stratum"), "row_id": item.get("row_id"),
                "sigma": item.get("sigma"), "center_rank": item.get("center_rank"),
                "center_row_id": item.get("center_row_id"),
                "seeds": seeds, "requested_duration_s": EXPECTED_DURATION_S,
                "observed_duration_s": seconds,
                "duration_source": "params_settings.sim_time / brian2.second",
                "prepared_utc": utc()})
            durations.append(seconds)
            prepared.append({**item, "reused_prepared": False, "duration_s": seconds})
        except Exception as exc:
            failures.append({"task": item["task"], "group": item["group"],
                             "error": type(exc).__name__ + ": " + str(exc)})
    contract = {
        "call": PREPARE_CALL, "proven_caller": PREPARE_PROVEN_CALLER,
        "frame_columns": list(fc.THETA_NAMES), "rows_per_call": 1,
        "expected_duration_s": EXPECTED_DURATION_S,
        "duration_source": "params_settings.sim_time / brian2.second "
                           "(convenzione del sorgente AutoMIND pinnato)",
        "second_unit_available": second_unit is not None,
        "n_prepared": len(prepared), "n_reused": sum(
            1 for item in prepared if item.get("reused_prepared")),
        "n_failed": len(failures),
        "durations_s": durations,
        "all_durations_ok": all(abs(value - EXPECTED_DURATION_S) <= 1e-6
                                for value in durations),
    }
    return prepared, failures, contract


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
                   workers, per_task_walltime, deadline_epoch, env=None, on_event=None):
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
                "--arm", item["group"],
                "--circuit", str(int(item["circuit"])),
                "--replicate", str(int(item["replicate"])),
                "--cache", str(cache),
                "--analysis-seed", str(ANALYSIS_SEED),
                "--drop-raw"]

    pairs = [(item["task"], item) for item in tasks]
    return pool_runner.run_pool(pairs, command, Path(run) / LOG_SUBDIR, workers=workers,
                                per_task_timeout=float(per_task_walltime),
                                deadline_epoch=deadline_epoch, on_event=on_event,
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
# Feature nuove
# --------------------------------------------------------------------------- #
def collect_features(tasks, tasks_dir, out):
    """Feature nuove per ogni task; salvataggio immediato e atomico per task."""
    tasks_dir = Path(tasks_dir)
    features_dir = Path(out) / FEATURE_SUBDIR
    features_dir.mkdir(parents=True, exist_ok=True)
    records, errors = [], []
    for item in tasks:
        folder = tasks_dir / item["task"]
        state, _status, analysis = task_state(folder)
        record = {"task": item["task"], "group": item["group"],
                  "stratum": item.get("stratum"), "row_id": item.get("row_id"),
                  "sigma": item.get("sigma"), "center_rank": item.get("center_rank"),
                  "center_row_id": item.get("center_row_id"),
                  "split": item.get("split"), "state": state,
                  "circuit": item.get("circuit"), "replicate": item.get("replicate"),
                  "random_seed": item.get("random_seed"),
                  "split_group_key": item.get("split_group_key"),
                  "clipped_fraction": item.get("clipped_fraction"),
                  "n_clipped": item.get("n_clipped"),
                  "max_clip_magnitude": item.get("max_clip_magnitude"),
                  "clipped_names": item.get("clipped_names"),
                  "proposal": item.get("proposal"),
                  "selection_probability": item.get("selection_probability"),
                  "official": {name: (analysis.get("features") or {}).get(name)
                               for name in fc.FEATURES_6},
                  "screening_error": analysis.get("screening_error_per_feature"),
                  "worst_screening_error": analysis.get("worst_screening_error")}
        try:
            new = sf.features_from_folder(folder, item["task"])
        except Exception as exc:
            new = {"state": "unavailable", "reasons": [type(exc).__name__ + ": " +
                                                       str(exc)],
                   "shape": {key: None for key in rp.SHAPE_KEYS},
                   "bands": {key: None for key in rp.BAND_KEYS},
                   "reverb": {"count": None, "positions_s": [], "heights": [],
                              "spacings_s": []},
                   "profile_available": False, "profile_source": None}
            errors.append({"task": item["task"], "error": new["reasons"][0]})
        record["new"] = new
        flat = sf.flatten_new_features(new)
        record["flat"] = flat
        record["theta"] = item["theta"]
        record["reproduction"] = reproduction_diff(item.get("features_csv"),
                                                   analysis.get("features"))
        json_safe.write_json(features_dir / (item["task"] + ".json"), record)
        records.append(record)
    return records, errors


# --------------------------------------------------------------------------- #
# Riconciliazione con le feature originali delle righe di training
# --------------------------------------------------------------------------- #
def reproduction_diff(features_csv, features_sim):
    """Scostamento fra le 6 feature della riga di training e la risimulazione."""
    if not features_csv or not features_sim:
        return {"state": "non applicabile (solo righe di training risimulate)"}
    diffs = {}
    for name in fc.FEATURES_6:
        csv_value = features_csv.get(name)
        sim_value = features_sim.get(name)
        if csv_value is None or sim_value is None:
            diffs[name] = None
            continue
        scale = max(abs(float(csv_value)), 1e-9)
        diffs[name] = abs(float(sim_value) - float(csv_value)) / scale
    values = [value for value in diffs.values() if value is not None]
    return {"state": "confrontata", "per_feature_relative_diff": diffs,
            "max_relative_diff": float(max(values)) if values else None,
            "n_features": len(values),
            "reproduced_exact": bool(values) and len(values) == 6 and max(values) < 1e-6,
            "within_5pct": bool(values) and len(values) == 6 and max(values) < 0.05,
            "source": "feature originali dello staging usato per selezionare la riga"}


def reproduction_summary(records):
    rows = [record for record in records
            if record.get("reproduction", {}).get("state") == "confrontata"]
    values = [record["reproduction"]["max_relative_diff"] for record in rows
              if record["reproduction"]["max_relative_diff"] is not None]
    return {
        "n_training_tasks": sum(1 for record in records
                                if record["group"] == "training"),
        "n_compared": len(rows),
        "n_reproduced_exact": sum(1 for record in rows
                                  if record["reproduction"]["reproduced_exact"]),
        "n_within_5pct": sum(1 for record in rows
                             if record["reproduction"]["within_5pct"]),
        "median_max_relative_diff": float(np.median(values)) if values else None,
        "max_relative_diff": float(max(values)) if values else None,
        "note": "le differenze piccole sono attese: l'analisi originale puo' aver "
                "usato un seme di analisi diverso. Un valore alto segnala che la "
                "risimulazione NON riproduce la riga originale.",
    }


def joint_summary(records, reference_flat):
    """Flag congiunto tempi+forma preregistrato (descrittivo, non un successo)."""
    spec = rp.JOINT
    temporal_names = list(fc.FEATURES_4)
    rows, _ranked = distance_table(records, reference_flat)
    distance_of = {row["task"]: row for row in rows}
    temporal_ok, shape_ok, joint_ok = [], [], []
    excluded = 0
    for record in records:
        errors = record.get("screening_error") or {}
        temporal = [errors.get(name) for name in temporal_names]
        temporal_values = [value for value in temporal
                           if value is not None and np.isfinite(value)]
        row = distance_of.get(record["task"]) or {}
        distance = row.get("shape_distance")
        if row.get("excluded") or distance is None or \
                len(temporal_values) != len(temporal_names):
            excluded += 1
            continue
        temporal_flag = all(value < spec["temporal_threshold"]
                            for value in temporal_values)
        shape_flag = distance < spec["shape_distance_threshold"]
        temporal_ok.append((record["task"], temporal_flag))
        shape_ok.append((record["task"], shape_flag))
        joint_ok.append((record["task"], temporal_flag and shape_flag))
    temporal_flags = [flag for _task, flag in temporal_ok]
    shape_flags = [flag for _task, flag in shape_ok]
    joint_flags = [flag for _task, flag in joint_ok]
    return {
        "rule": spec["rule"], "note": spec["note"],
        "thresholds": {"temporal": spec["temporal_threshold"],
                       "shape_distance": spec["shape_distance_threshold"]},
        "n_evaluable": len(joint_flags), "n_excluded": excluded,
        "n_temporally_compatible": int(sum(temporal_flags)),
        "n_shape_close": int(sum(shape_flags)),
        "n_joint_compatible": int(sum(joint_flags)),
        "tasks_temporally_compatible": [task for task, flag in temporal_ok if flag][:50],
        "tasks_joint_compatible": [task for task, flag in joint_ok if flag][:50],
    }


# --------------------------------------------------------------------------- #
# Riassunti e rapporti
# --------------------------------------------------------------------------- #
def group_summaries(records, keys):
    groups = {}
    for record in records:
        group = rp.group_label(record)
        bucket = groups.setdefault(group, {})
        for key in keys:
            bucket.setdefault(key, []).append(record["flat"].get(key))
    return {group: {key: sf.finite_summary(values) for key, values in bucket.items()}
            for group, bucket in groups.items()}


def distance_table(records, reference_flat):
    """Classifica di forma a pesi uguali con scale fisiche dichiarate."""
    scales = rp.DISTANCE["scales"]
    rows = []
    for record in records:
        terms, missing = [], []
        for key, scale in scales.items():
            value = record["flat"].get(key)
            reference = reference_flat.get(key)
            if value is None or reference is None or not np.isfinite(value) \
                    or not np.isfinite(reference):
                missing.append(key)
                continue
            terms.append(abs(float(value) - float(reference)) / float(scale))
        if missing:
            rows.append({"task": record["task"], "group": record["group"],
                         "excluded": True, "missing_features": missing,
                         "shape_distance": None})
            continue
        rows.append({"task": record["task"], "group": record["group"],
                     "excluded": False, "missing_features": [],
                     "shape_distance": float(np.mean(terms)) if terms else None})
    usable = [row for row in rows if not row["excluded"] and row["shape_distance"] is not None]
    usable.sort(key=lambda row: (row["shape_distance"], row["task"]))
    for rank, row in enumerate(usable, start=1):
        row["rank"] = rank
    return rows, usable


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


def save_manifest(out, run, records):
    entries = []
    for record in records:
        folder = Path(run) / TASK_SUBDIR / record["task"]
        for name in ("rate_trace.npz", "quality_profiles.npz"):
            path = folder / name
            if path.is_file():
                entries.append({"task": record["task"], "kind": name,
                                "path": str(path.resolve()),
                                "bytes": int(path.stat().st_size),
                                "sha256": sha256_file(path)})
    payload = {"note": "tracce compresse e profili QC conservati sul run HPC; "
                       "l'archivio da condividere NON li include per dimensione",
               "run": str(Path(run).resolve()), "entries": entries}
    json_safe.write_json(Path(out) / "manifest_paths.json", payload)
    return payload


def build_archive(out, name):
    """Archivio del run: figure, riassunti e stato; mai pickle o tracce npz."""
    out = Path(out)
    archive = out / name
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(out.rglob("*")):
            if not path.is_file() or path == archive:
                continue
            if path.suffix in (".pickle", ".npz"):
                continue
            if "_brian2_cache" in path.parts or "matplotlib_cache" in path.parts:
                continue
            tar.add(path, arcname=str(Path(out.name) / path.relative_to(out)))
    return archive


def shareable_archive(out, name="round_mirato_da_condividere.tar.gz"):
    return build_archive(out, name)


def diagnostic_archive(out, traceback_text):
    """Archivio di diagnostica per un guasto di preflight/preparazione/rapporto."""
    out = Path(out)
    (out / "DIAGNOSTIC_TRACEBACK.txt").write_text(traceback_text, encoding="utf-8",
                                                  newline="\n")
    return build_archive(out, "round_mirato_diagnostica.tar.gz")


# --------------------------------------------------------------------------- #
# Orchestrazione
# --------------------------------------------------------------------------- #
def request_stop_from_signal(run, name):
    """Registra il segnale E chiede lo stop del pool.

    `run_state.record_signal` da solo non ferma il pool per TERM/INT/HUP: senza una
    richiesta di stop il ciclo di `pool_runner` continuerebbe a lanciare task. Per
    questo ogni segnale gestito scrive anche `signal/stop_request.json`.
    """
    run = Path(run)
    name = str(name).upper()
    run_state.record_signal(run, name)
    bare = name[3:] if name.startswith("SIG") else name
    if bare in ("TERM", "INT", "HUP", "BREAK", "USR1"):
        run_state.request_stop(run, "segnale " + name, source="signal")
    return name


def install_signal_handlers(run):
    """I segnali di anticipo/preavviso diventano richieste di stop durabili.

    `USR1` (il segnale di anticipo Slurm) chiede di fermarsi al prossimo confine:
    il pool smette di lanciare nuovi task e chiude i figli attivi. `TERM`/`INT`
    registrano uno stato incompleto, cosi' nessun exit 0 viene inventato.
    """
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


COVERAGE_KEYS = tuple(rp.SHAPE_KEYS) + tuple(rp.BAND_KEYS) + ("reverb_count",)


def execute(args, modules=None, bounds=None, env=None, plan_override=None):
    """Entry point del job 1.

    Ordine deliberato: (1) il run non deve intersecare il riferimento, (2) lock
    esclusivo, (3) SOLO dopo il lock si scrive lo stato. Ogni errore scrive uno
    stato `failed` piu' un archivio di diagnostica con il traceback, e il lock
    viene rilasciato solo se e' ancora nostro.
    """
    reference_run = Path(args.reference_run).resolve()
    code_dir = Path(getattr(args, "code_dir", None) or Path(__file__).parent).resolve()
    disjoint = assert_run_disjoint(args.run, reference_run)
    run = Path(disjoint["run"])
    # mkdir serve solo a ospitare il lock: nessun file di stato prima del lock.
    run.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(run, recover_stale=bool(getattr(args, "recover_stale_lock",
                                                       False)))
    try:
        return _run_locked(args, run, reference_run, code_dir, modules, bounds, env,
                           plan_override)
    except BaseException as exc:
        text = traceback.format_exc()
        if isinstance(exc, ResumeRefused):
            # Un resume rifiutato non deve sovrascrivere lo stato del run: il
            # rifiuto resta in un file separato, le provenance originali intatte.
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
            json_safe.write_json(run / "run_status.json", {
                "state": "failed", "failed_utc": utc(), "exit_code": EXIT_ERROR,
                "traceback": text, "reference_run": str(reference_run)})
            run_state.write_job_exit(run, EXIT_ERROR, state="failed",
                                     extra={"diagnostic": "round_mirato_diagnostica.tar.gz"})
        except Exception:
            pass
        try:
            archive = diagnostic_archive(run, text)
            log("Diagnostica salvata: " + str(archive))
        except Exception:
            log("Archivio di diagnostica non esportabile; run_status conservato")
        raise
    finally:
        released = lock.release()
        log("lock rilasciato: %s" % released)


def _run_locked(args, run, reference_run, code_dir, modules, bounds, env, plan_override):
    if getattr(args, "install_signals", False):
        log("Segnali gestiti: " + ", ".join(install_signal_handlers(run)))
    started = time.monotonic()
    out = run
    modules = modules or automind()

    # --- provenance: nessuna scrittura nel run prima di queste verifiche ---
    reference_fingerprint = input_fingerprint(reference_run)
    if reference_fingerprint["missing"]:
        raise RuntimeError("input del run di riferimento mancanti: " +
                           ", ".join(reference_fingerprint["missing"]))
    prior_dict = {}
    if bounds is None:
        import prior_guard
        prior, observed, matched = prior_guard.load_prior(
            args.prior, args.prior_sha256, require_match=True)
        if not matched:
            raise RuntimeError("hash del prior non corrispondente: " + observed)
        validation = prior_guard.validate_prior(prior)
        bounds = validation["minmax"]
        prior_dict = getattr(prior, "as_dict", {}) or {}
    bounds = np.asarray(bounds, dtype=float)
    protocol_path = Path(code_dir) / rp.PROTOCOL_FILE
    if protocol_path.is_file():
        contract = read_json(protocol_path, {}) or {}
        if contract.get("dataset", {}).get("seed") != rp.DATASET["seed"] or \
                contract.get("protocol") != rp.PROTOCOL_NAME:
            raise RuntimeError("PROTOCOL_ROUND.json non coerente con round_protocol")
    staged = ds.load_staged(reference_run)
    plan = plan_override or build_plan(reference_run, reference_fingerprint, staged,
                                       bounds, modules, getattr(args, "n_all", 30),
                                       getattr(args, "n_morph", 10))
    code = code_fingerprint(code_dir)
    fingerprint = resume_fingerprint(reference_fingerprint, args.params,
                                     getattr(args, "prior_sha256", None), bounds, code,
                                     plan["protocol_sha256"], plan["sha256"])
    resume = verify_resume(run, plan, reference_fingerprint, fingerprint)
    previous_stop = archive_previous_stop(run)

    # --- da qui in poi si puo' scrivere nel run (lock acquisito e verificato) ---
    json_safe.write_json(out / "run_status.json", {
        "state": "starting", "started_utc": utc(), "reference_run": str(reference_run),
        "resume_state": resume["state"], "plan_sha256": plan["sha256"],
        "previous_stop_archived": previous_stop})
    json_safe.write_json(out / "input_fingerprint.json", reference_fingerprint)
    json_safe.write_json(out / "resume_fingerprint.json", fingerprint)
    json_safe.write_json(out / "code_fingerprint.json", code)
    json_safe.write_json(out / "prior_bounds.json",
                         {"bounds": bounds.tolist(),
                          "sha256": fingerprint["prior_bounds_sha256"]})
    write_plan(run, plan)
    json_safe.write_json(out / "protocol.json",
                         {"protocol": rp.as_dict(),
                          "sha256": plan["protocol_sha256"]})
    rp.write(out / rp.PROTOCOL_FILE)

    tasks = plan["tasks"]
    tasks_dir = out / TASK_SUBDIR
    log("Piano: %d task (%d training, %d perturbazioni), resume=%s" % (
        len(tasks), plan["counts"]["training"], plan["counts"]["perturbazione"],
        resume["state"]))

    prepared, prepare_failures, prepare_contract = prepare_tasks(
        tasks, tasks_dir, args.params, prior_dict, modules["data_utils"],
        overwrite=False, second_unit=modules.get("second_unit"))
    json_safe.write_json(out / "prepare_failures.json",
                         {"failures": prepare_failures, "contract": prepare_contract})

    # Deadline globale e stop su segnale.
    budget_seconds = float(getattr(args, "time_budget_hours", 21.0)) * 3600.0
    # `pool_runner` confronta la deadline con `time.time()` (epoca Unix), non con
    # `time.monotonic()`: usare l'orologio sbagliato farebbe scadere il job subito.
    deadline = time.time() + budget_seconds
    stop_flag = {"requested": False}

    def deadline_epoch():
        if run_state.stop_request(run):
            stop_flag["requested"] = True
        if stop_flag["requested"]:
            return time.time()
        return deadline

    if getattr(args, "skip_sims", False):
        pool_results = []
        log("Simulazioni saltate su richiesta (--skip-sims).")
        json_safe.write_json(out / "pool_results.json",
                             {"results": [], "skipped_resume": []})
    else:
        done_before, pending = completed_tasks(prepared, tasks_dir)
        log("Resume: %d task gia' completati, %d da eseguire" % (len(done_before),
                                                                 len(pending)))
        pool_results = simulate_tasks(
            pending, tasks_dir, reference_run, args.params, run, code_dir,
            args.workers, args.per_sim_walltime, deadline_epoch, env=env)
        json_safe.write_json(out / "pool_results.json",
                             {"results": pool_results,
                              "skipped_resume": [{"task": task, "state": state}
                                                 for task, state in done_before]})

    records, feature_errors = collect_features(tasks, tasks_dir, out)
    json_safe.write_json(out / "feature_errors.json", {"errors": feature_errors})
    target_official = (read_json(reference_run / "target" / "target.json", {}) or {}).get(
        "target", {}) or {}
    reference = sf.reference_features(reference_run / "target")
    # Le 6 feature ufficiali del riferimento vengono dalle STESSE fonti ufficiali
    # (target.json) usate dal PPC: cosi' il rapporto non rimanda a un file vuoto.
    reference["official"] = {name: target_official.get(name) for name in fc.FEATURES_6}
    reference["official_source"] = "target/target.json (analisi ufficiale del riferimento)"
    reference_flat = sf.flatten_new_features(reference)
    json_safe.write_json(out / "reference_features.json", reference)

    coverage = {
        "mandatory_coverage_keys": list(COVERAGE_KEYS),
        "n_records": len(records),
        "reference_mandatory_complete": all(
            reference_flat.get(key) is not None for key in COVERAGE_KEYS),
        "n_complete_mandatory": sum(
            1 for record in records
            if all(record["flat"].get(key) is not None for key in COVERAGE_KEYS)),
        "per_feature_finite": {key: sum(1 for record in records
                                        if record["flat"].get(key) is not None)
                               for key in COVERAGE_KEYS},
        "note": "reverb_count = 0 e' un valore valido (nessuna riverberazione): "
                "il criterio e' 'dato calcolato', non 'maggiore di zero'",
    }
    if not coverage["reference_mandatory_complete"]:
        raise RuntimeError(
            "riferimento senza le feature obbligatorie (profilo QC/bande): nessun "
            "confronto possibile. Mancanti: " + ", ".join(
                key for key in COVERAGE_KEYS if reference_flat.get(key) is None))
    if coverage["n_complete_mandatory"] == 0:
        raise RuntimeError(
            "nessuna feature obbligatoria calcolabile su tutto il dataset (%d task): "
            "un run cosi' non puo' dichiararsi completo" % len(records))

    keys = list(rp.NEW_FEATURE_KEYS)
    summaries = group_summaries(records, keys)
    rows, ranked = distance_table(records, reference_flat)
    ranking = [{key: row.get(key) for key in
                ("rank", "task", "group", "shape_distance", "missing_features")}
               for row in ranked]
    top = [row["task"] for row in ranked[:int(rp.THRESHOLDS["top_gallery"])]]
    by_task = {record["task"]: record for record in records}
    top_detail = []
    for row in ranked[:int(rp.THRESHOLDS["top_gallery"])]:
        record = by_task[row["task"]]
        errors = record.get("screening_error") or {}
        temporal_values = [errors.get(name) for name in fc.FEATURES_4]
        temporal_ok = (len(temporal_values) == len(fc.FEATURES_4) and
                       all(value is not None and np.isfinite(value) and
                           value < rp.JOINT["temporal_threshold"]
                           for value in temporal_values))
        top_detail.append({
            "rank": row["rank"], "task": row["task"], "group": record["group"],
            "shape_distance": row["shape_distance"],
            "temporal_compatible": bool(temporal_ok),
            "joint_compatible": bool(temporal_ok and np.isfinite(row["shape_distance"]) and
                                     row["shape_distance"] <
                                     rp.JOINT["shape_distance_threshold"]),
            "official": record["official"],
            "temporal_screening_error": record["screening_error"],
            "new_features": record["flat"]})
    reverb_counts = {}
    for record in records:
        group = rp.group_label(record)
        bucket = reverb_counts.setdefault(group, {"n_tasks": 0, "n_evaluable": 0,
                                                  "n_with_reverb": 0})
        bucket["n_tasks"] += 1
        count = record["flat"].get("reverb_count")
        if count is not None and np.isfinite(count):
            bucket["n_evaluable"] += 1
            if count >= 1:
                bucket["n_with_reverb"] += 1
    classifier_records = [{"task": record["task"], "theta": record["theta"],
                           "flat": record["flat"], "group": record["group"],
                           "stratum": record.get("stratum") or record["group"],
                           "split_group_key": record.get("split_group_key")}
                          for record in records]
    classification = classifier.fit_descriptive(classifier_records)
    reproduction = reproduction_summary(records)
    joint = joint_summary(records, reference_flat)

    rows_out = []
    for record in records:
        row = {"task": record["task"], "group": record["group"],
               "stratum": record.get("stratum"), "row_id": record.get("row_id"),
               "sigma": record.get("sigma"), "state": record["state"],
               "profile_source": (record["new"] or {}).get("profile_source"),
               "worst_screening_error": record.get("worst_screening_error"),
               "selection_probability": record.get("selection_probability"),
               "clipped_fraction": record.get("clipped_fraction")}
        for name in fc.FEATURES_6:
            row["official_" + name] = record["official"].get(name)
        row.update({("new_" + key): value for key, value in record["flat"].items()})
        rows_out.append(row)
    write_csv(out / "per_task_new_features.csv", rows_out)
    write_csv(out / "shape_ranking.csv", rows)

    summary = {
        "protocol": rp.PROTOCOL_NAME, "protocol_sha256": plan["protocol_sha256"],
        "plan_sha256": plan["sha256"],
        "reference_run_fingerprint_sha256": fingerprint["sha256"],
        "reference_features": reference,
        "reference_flat": reference_flat,
        "counts": plan["counts"],
        "selection": plan["selection"],
        "centers": plan["centers"], "center_meta": plan["center_meta"],
        "perturbation_cells": plan["perturbation_cells"],
        "proposal_note": plan["proposal_note"],
        "group_summaries": summaries,
        "reproduction": reproduction,
        "joint_check": joint,
        "reference_percentile": {key: sf.percentile_position(
            reference_flat.get(key),
            [record["flat"].get(key) for record in records]) for key in keys},
        "reverb_counts": reverb_counts,
        "classification": classification,
        "top20": top_detail,
        "top20_denominator": {"evaluable": len(ranked), "total": len(records),
                              "excluded": len(records) - len(ranked)},
        "ranking_note": rp.DISTANCE["rule"],
        "feature_errors": feature_errors,
        "prepare_failures": len(prepare_failures),
        "prepare_contract": prepare_contract,
        "coverage": coverage,
        "resume_state": resume["state"],
        "resume_fingerprint_sha256": fingerprint["sha256"],
        "previous_stop_archived": previous_stop,
        "new_training": False,
        "synthetic_fixture": bool(getattr(args, "synthetic", False)),
        "finished_utc": utc(),
    }
    json_safe.write_json(out / "round_mirato_summary.json", summary)
    manifest = save_manifest(out, run, records)

    figures_error = None
    figures_report = {}
    try:
        import plots_round
        figures_report = plots_round.make_all(out, records, reference, reference_flat,
                                              reference_run / "target", top, ranked)
    except Exception as exc:
        figures_error = traceback.format_exc()
        try:
            import plots_round as _plots
            mandatory = list(_plots.MANDATORY_FIGURES)
        except Exception:
            mandatory = []
        figures_report = {"backend": "non disponibile", "rendered": 0, "skipped": 0,
                          "requested": [], "mandatory": mandatory,
                          "missing_mandatory": mandatory, "spec_problems": 0,
                          "skipped_details": [], "problem_details": [],
                          "figures": [], "error_traceback": figures_error}
        log("Figure non prodotte (registrato nel rapporto): " + str(exc))
    figures_block = {"render": figures_report}

    figures_partial = bool(figures_report.get("error_traceback") or
                           figures_report.get("missing_mandatory") or
                           figures_report.get("skipped_details") or
                           figures_report.get("spec_problems"))
    missing_records = int(coverage["n_records"] - coverage["n_complete_mandatory"])
    failed_states = [record for record in records
                     if record["state"] not in ("analyzed", "insufficient_bursts")]
    partial_reasons = []
    if prepare_failures:
        partial_reasons.append("preparazione: %d task falliti" % len(prepare_failures))
    if not prepare_contract.get("all_durations_ok", True):
        partial_reasons.append("contratto di durata non rispettato su tutti i task "
                               "preparati")
    if failed_states:
        partial_reasons.append("stati non definitivi: %d" % len(failed_states))
    if feature_errors:
        partial_reasons.append("errori di feature: %d" % len(feature_errors))
    if missing_records:
        partial_reasons.append("feature obbligatorie mancanti su %d/%d task"
                               % (missing_records, coverage["n_records"]))
    if figures_partial:
        partial_reasons.append(
            "figure: %d saltate, %d obbligatorie mancanti, %d problemi di specifica%s"
            % (figures_report.get("skipped", 0),
               len(figures_report.get("missing_mandatory") or []),
               figures_report.get("spec_problems", 0),
               ", traceback presente" if figures_report.get("error_traceback") else ""))
    partial = bool(partial_reasons)
    exit_code = EXIT_PARTIAL if partial else EXIT_OK
    summary.update({"figures": figures_report, "partial": partial,
                    "partial_reasons": partial_reasons, "exit_code": exit_code})
    json_safe.write_json(out / "round_mirato_summary.json", summary)

    import report_round
    report = report_round.markdown(summary, records, figures_block, manifest)
    (out / "ROUND_MIRATO.md").write_text(report, encoding="utf-8", newline="\n")

    # Stato FINALE prima dell'archivio: l'archivio condiviso lo contiene davvero.
    archive_path = run / "round_mirato_da_condividere.tar.gz"
    status = {
        "state": "finished", "exit_code": exit_code, "finished_utc": utc(),
        "partial": partial, "partial_reasons": partial_reasons,
        "prepare_failures": len(prepare_failures),
        "failed_states": len(failed_states),
        "feature_errors": len(feature_errors),
        "coverage": coverage,
        "figures": {"backend": figures_report.get("backend"),
                    "rendered": figures_report.get("rendered"),
                    "skipped": figures_report.get("skipped"),
                    "missing_mandatory": figures_report.get("missing_mandatory"),
                    "spec_problems": figures_report.get("spec_problems"),
                    "error_traceback": bool(figures_report.get("error_traceback")),
                    "skipped_details": figures_report.get("skipped_details"),
                    "problem_details": figures_report.get("problem_details")},
        "wall_seconds": time.monotonic() - started,
        "report": str(out / "ROUND_MIRATO.md"),
        "previous_stop_archived": previous_stop,
        "archive": str(archive_path), "archive_state": "built",
    }
    json_safe.write_json(out / "run_status.json", status)
    run_state.write_job_exit(run, exit_code,
                             state="completed_for_review" if exit_code == EXIT_OK
                             else "partial_for_review",
                             extra={"partial": partial, "partial_reasons": partial_reasons,
                                    "report": str(out / "ROUND_MIRATO.md"),
                                    "archive": str(archive_path)})
    archive_error = None
    try:
        archive = shareable_archive(out)
    except Exception:
        archive_error = traceback.format_exc()
        archive = None
    if archive_error:
        status.update({"archive_state": "failed", "archive_error": archive_error,
                       "exit_code": EXIT_ERROR, "partial": True,
                       "partial_reasons": partial_reasons +
                       ["export dell'archivio fallito"]})
        json_safe.write_json(out / "run_status.json", status)
        run_state.write_job_exit(run, EXIT_ERROR, state="failed_export",
                                 extra={"archive_error": archive_error})
        log("Export dell'archivio fallito (exit 2): " + archive_error.splitlines()[-1])
        return EXIT_ERROR
    log("Rapporto: " + str(out / "ROUND_MIRATO.md"))
    log("Archivio da scaricare: " + str(archive))
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description="Round mirato v1 (job 1, nessun training).")
    parser.add_argument("--run", required=True, type=Path,
                        help="cartella NUOVA del run (scrive solo qui)")
    parser.add_argument("--reference-run", required=True, type=Path,
                        help="run di riferimento in sola lettura")
    parser.add_argument("--code-dir", type=Path, default=None)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--prior-sha256")
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    parser.add_argument("--per-sim-walltime", type=float, default=3000.0)
    parser.add_argument("--time-budget-hours", type=float, default=21.0)
    parser.add_argument("--n-all", type=int, default=30)
    parser.add_argument("--n-morph", type=int, default=10)
    parser.add_argument("--skip-sims", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="riprende il run esistente nella --run: archivia una "
                             "richiesta di stop precedente sotto lock e verifica le "
                             "provenance prima di scrivere")
    parser.add_argument("--recover-stale-lock", action="store_true",
                        help="recupera un lock dello stesso host con pid morto; i lock "
                             "di ALTRI host restano fail-closed")
    parser.add_argument("--synthetic", action="store_true",
                        help="fixture sintetica: il rapporto lo dichiara")
    args = parser.parse_args(argv)
    args.install_signals = True
    try:
        code = execute(args)
    except Exception:
        traceback.print_exc()
        # Lo stato di errore e la diagnostica sono gia' scritti da `execute` quando
        # il lock era acquisito; un guasto PRIMA del lock non deve scrivere nulla.
        log("Run terminato con errore: nessuno stato pulito dichiarato")
        code = EXIT_ERROR
    print("Exit code round mirato: " + str(code))
    return code


if __name__ == "__main__":
    sys.exit(main())
