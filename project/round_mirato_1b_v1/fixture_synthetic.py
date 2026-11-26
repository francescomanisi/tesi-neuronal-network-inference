#!/usr/bin/env python3
"""Fixture SINTETICA minima per i test del Job 1B: nessuna simulazione reale.

Costruisce un finto run mirato e un finto run di riferimento con la stessa
struttura di file del Job 1 (plan.json, features/, tasks/, shape_ranking.csv,
manifest_paths.json, target/reference_trace.npz) e tracce di rate generate a
mano. Serve SOLO a esercitare la pipeline, i test e la QA locale: i numeri della
fixture non sono mai misure del run HPC reale e il rapporto lo dichiara
(`synthetic_fixture = true`).
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import feature_contract as fc
import legacy_core as old
import round_protocol as rp
import shape_features as sf

T_END = 200.1
DT = 0.001
FIXTURE_NOTE = ("fixture sintetica costruita per i test del Job 1B: non e' il run "
                "HPC reale")


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True,
                               allow_nan=False, default=str) + "\n",
                    encoding="utf-8", newline="\n")
    return path


def _norm_profile(grid, bumps=(0.85, 1.29, 1.83), bump_amp=0.22):
    """Profilo normalizzato sintetico con il picco a g=0 (come i dati reali)."""
    base = np.zeros_like(grid)
    rise = (grid >= -0.05) & (grid < 0.0)
    base[rise] = (grid[rise] + 0.05) / 0.05
    decay = (grid >= 0.0) & (grid < 0.6)
    base[decay] = 0.35 + 0.65 * np.exp(-grid[decay] / 0.18)
    tail = grid >= 0.6
    base[tail] = 0.35 * np.exp(-(grid[tail] - 0.6) / 1.2)
    profile = base.copy()
    for centre in bumps:
        profile += bump_amp * np.exp(-((grid - centre) / 0.045) ** 2)
    return profile


def make_trace(burst_times, amplitude=600.0, baseline=0.0, noise=1.0, rng=None,
               bumps=(0.85, 1.29, 1.83)):
    """Traccia di rate sintetica con burst e riverberazioni a ~2 Hz."""
    rng = rng or np.random.default_rng(0)
    t = np.arange(0.0, T_END, DT)
    rate = np.full(t.shape, float(baseline))
    grid = old.GRID
    profile = _norm_profile(grid, bumps=bumps)
    for peak in burst_times:
        absolute = peak + grid
        inside = (absolute >= t[0]) & (absolute <= t[-1])
        if not inside.any():
            continue
        rate += amplitude * np.interp(t, absolute, np.maximum(profile, 0.0),
                                      left=0.0, right=0.0)
    rate += rng.normal(0.0, noise, size=rate.shape)
    return t, np.maximum(rate, 0.0)


def _bursts(start, stop, step):
    return [float(value) for value in np.arange(start, stop + 1e-9, step)]


OFFICIAL_STEP = {
    "burst_interval_mean": 1.02,
    "burst_interval_cv": 1.35,
    "burst_width_mean": 0.98,
    "burst_offset_time_mean": 1.01,
    "burst_mean_fr_mean": 0.97,
    "burst_numsubpeaks_mean": 1.0,
}


def _observe(original, task_index):
    """Feature 'official' sintetiche: piccole differenze + 2 casi patologici."""
    observed = {}
    for name in fc.FEATURES_6:
        value = float(original[name])
        observed[name] = value * OFFICIAL_STEP[name]
    if task_index == 3:
        observed["burst_width_mean"] = original["burst_width_mean"] * 3.0
    if task_index == 4:
        observed["burst_interval_cv"] = 0.0053  # originale vicino a zero
    return observed


def build_fixture(root, n_tasks=8, corrupt_task=None, missing_last=True):
    """Costruisce la fixture e restituisce percorsi e metadati."""
    root = Path(root)
    round_run = root / "round_mirato" / "fixture_run"
    reference_run = root / "nsf_ricostruzione" / "fixture_reference"
    for path in (round_run, reference_run):
        path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261003)

    reference_bursts = _bursts(10.0, 190.0, 12.5)
    reference_t, reference_rate = make_trace(reference_bursts, amplitude=520.0,
                                             noise=0.8, rng=rng)
    reference_peaks = np.asarray(reference_bursts, dtype=float)
    reference_heights = np.asarray([0.5] * len(reference_bursts), dtype=float)
    target = reference_run / "target"
    target.mkdir(parents=True, exist_ok=True)
    np.savez(target / "reference_trace.npz", t=reference_t, rate=reference_rate,
             burst_times=reference_peaks, burst_heights=reference_heights)
    reference_record = sf.compute_new_features(
        reference_t, reference_rate, reference_peaks, reference_heights, "riferimento")
    reference_flat = sf.flatten_new_features(reference_record)
    reference_official = {
        "burst_interval_mean": 12.5, "burst_interval_cv": 0.05,
        "burst_width_mean": 1.2, "burst_offset_time_mean": 0.9,
        "burst_mean_fr_mean": 0.62, "burst_numsubpeaks_mean": 1.4,
    }
    _write_json(target / "target.json", {"target": reference_official})
    _write_json(target / "quality_summary.json",
                {"summary": {"state": "qc_comparable"}})
    reference_features = dict(reference_record)
    reference_features["official"] = reference_official
    reference_features["official_source"] = FIXTURE_NOTE
    _write_json(round_run / "reference_features.json", reference_features)

    tasks, plan_tasks, manifest, shape_rows = [], [], [], []
    for index in range(1, n_tasks + 1):
        group = "training" if index <= n_tasks // 2 else "perturbazione"
        stratum = "with_subpeaks" if index % 2 else "without_subpeaks"
        task = ("tr_row%07d" % (1000 + index) if group == "training"
                else "pert_c05_s005_%04d" % index)
        original = {
            "burst_interval_mean": 12.5 + 0.4 * index,
            "burst_interval_cv": 0.0012 + 0.0004 * index,
            "burst_width_mean": 1.2 + 0.05 * index,
            "burst_offset_time_mean": 0.9 + 0.03 * index,
            "burst_mean_fr_mean": 0.62 - 0.01 * index,
            "burst_numsubpeaks_mean": float(index % 3),
        }
        if index == 3:
            original["burst_numsubpeaks_mean"] = 0.0
        theta = [round(0.05 + 0.001 * index * (position + 1), 6)
                 for position in range(fc.THETA_DIM)]
        plan_task = {
            "task": task, "group": group, "stratum": stratum, "row_id": 1000 + index,
            "split": "train" if index % 2 else "validation", "theta": theta,
            "random_seed": 100000 + index * 7, "batch_seed": 900000 + index * 13,
            "circuit": 1000 + index,
            "replicate": 0, "sigma": 0.05 if group == "perturbazione" else None,
            "center_rank": index if group == "perturbazione" else None,
        }
        if group == "training":
            # Come il piano reale: le feature originali esistono solo per il
            # training (le perturbazioni partono da theta, non da una riga).
            plan_task["features_csv"] = original
        else:
            plan_task["center_row_id"] = 800000 + index
            plan_task["center_task"] = "vicini_6feature_r%02d" % index
        plan_tasks.append(plan_task)
        task_dir = round_run / "tasks" / task
        task_dir.mkdir(parents=True, exist_ok=True)
        _write_json(task_dir / "task.json",
                    {"state": "prepared", "task": task, "group": group,
                     "row_id": plan_task["row_id"],
                     "seeds": {"random_seed": plan_task["random_seed"],
                               "batch_seed": plan_task["batch_seed"]},
                     "requested_duration_s": T_END,
                     "observed_duration_s": T_END,
                     "note": FIXTURE_NOTE})
        is_missing = missing_last and index == n_tasks
        if is_missing:
            _write_json(task_dir / "status.json",
                        {"state": "early_stopped", "task": task,
                         "early_stopped": True, "note": FIXTURE_NOTE})
            tasks.append(task)
            continue
        bursts = _bursts(8.0 + index, 188.0, 14.0 + 0.5 * index)
        t, rate = make_trace(bursts, amplitude=500.0 + 10.0 * index, noise=1.0,
                             rng=np.random.default_rng(1000 + index))
        peaks = np.asarray(bursts, dtype=float)
        heights = np.asarray([0.5] * len(bursts), dtype=float)
        trace_path = task_dir / "rate_trace.npz"
        np.savez(trace_path, t=t, rate=rate, burst_times=peaks, burst_heights=heights)
        digest = hashlib.sha256(trace_path.read_bytes()).hexdigest()
        manifest.append({"task": task, "kind": "rate_trace.npz",
                         "path": str(trace_path),
                         "bytes": trace_path.stat().st_size, "sha256": digest})
        if corrupt_task == task:
            # Il manifest dichiara l'hash del file SANO: il file corrotto viene
            # rilevato dal controllo di integrita' (caso di prova richiesto).
            trace_path.write_bytes(b"not an npz file")
        record = sf.compute_new_features(t, rate, peaks, heights, task)
        flat = sf.flatten_new_features(record)
        observed = _observe(original, index)
        screening = {}
        try:
            values = np.asarray([[observed[name] for name in fc.FEATURES_6]])
            target_values = np.asarray([reference_official[name]
                                        for name in fc.FEATURES_6])
            errors = np.asarray(fc.screening_error(values, list(fc.FEATURES_6),
                                                   target_values)).reshape(-1)
            screening = dict(zip(fc.FEATURES_6, errors.tolist()))
        except fc.ContractError:
            screening = {}
        features_payload = {
            "task": task, "group": group, "stratum": stratum,
            "row_id": plan_task["row_id"], "state": "analyzed",
            "random_seed": plan_task["random_seed"],
            "official": observed, "screening_error": screening,
            "worst_screening_error": (max(screening.values()) if screening else None),
            "flat": flat, "theta": theta, "note": FIXTURE_NOTE,
        }
        _write_json(round_run / "features" / (task + ".json"), features_payload)
        _write_json(task_dir / "status.json",
                    {"state": "analyzed", "task": task, "circuit": 1000 + index,
                     "replicate": 0, "random_seed": plan_task["random_seed"],
                     "early_stopped": False, "trace_saved": True,
                     "note": FIXTURE_NOTE})
        _write_json(task_dir / "analysis.json",
                    {"task": task, "label": task, "state": "analyzed",
                     "burst_count": len(bursts), "features": observed,
                     "random_seed": plan_task["random_seed"], "note": FIXTURE_NOTE})
        distance, _missing = _distance(flat, reference_flat)
        shape_rows.append({"task": task, "group": group, "excluded": False,
                           "missing_features": [], "shape_distance": distance})
        tasks.append(task)
    _write_json(round_run / "plan.json",
                {"protocol": "round_mirato_1_fixture", "tasks": plan_tasks,
                 "note": FIXTURE_NOTE})
    shape_rows.sort(key=lambda row: (row["shape_distance"], row["task"]))
    lines = ["excluded,group,missing_features,rank,shape_distance,task"]
    for rank, row in enumerate(shape_rows, start=1):
        lines.append("%s,%s,%s,%d,%s,%s" % (row["excluded"], row["group"],
                                            "|".join(row["missing_features"]), rank,
                                            row["shape_distance"], row["task"]))
    (round_run / "shape_ranking.csv").write_text("\n".join(lines) + "\n",
                                                 encoding="utf-8", newline="\n")
    _write_json(round_run / "manifest_paths.json",
                {"note": FIXTURE_NOTE, "entries": manifest})
    _write_json(round_run / "round_mirato_summary.json",
                _fixture_summary(tasks, plan_tasks, reference_official))
    _write_json(round_run / "run_status.json",
                {"state": "finished", "exit_code": 3, "partial": True,
                 "synthetic_fixture": True, "note": FIXTURE_NOTE})
    return {"round_run": round_run, "reference_run": reference_run,
            "tasks": tasks, "plan": plan_tasks, "manifest": manifest,
            "shape_rows": shape_rows,
            "reference_flat": reference_flat,
            "reference_official": reference_official}


def _distance(flat, reference_flat):
    terms, missing = [], []
    for key, scale in rp.DISTANCE["scales"].items():
        value = (flat or {}).get(key)
        reference = (reference_flat or {}).get(key)
        if value is None or reference is None or not np.isfinite(value) \
                or not np.isfinite(reference):
            missing.append(key)
            continue
        terms.append(abs(float(value) - float(reference)) / float(scale))
    if missing:
        return None, missing
    return (float(np.mean(terms)) if terms else None), []


def _fixture_summary(tasks, plan_tasks, reference_official):
    """Riassunto finto con la struttura del Job 1 (conteggi coerenti)."""
    temporal, exact, within = [], 0, 0
    for plan_task in plan_tasks:
        original = plan_task.get("features_csv")
        temporal.append(plan_task["task"])
        if not original:
            continue
        observed = _observe(original, plan_task["row_id"] - 1000)
        diffs = []
        for name in fc.FEATURES_6:
            value = float(original[name])
            scale = max(abs(value), 1e-9)
            diffs.append(abs(float(observed[name]) - value) / scale)
        exact += int(max(diffs) < 1e-6)
        within += int(max(diffs) < 0.05)
    return {
        "protocol": "round_mirato_1_fixture", "synthetic_fixture": True,
        "counts": {"total": len(plan_tasks), "training": sum(
            1 for task in plan_tasks if task["group"] == "training"),
            "perturbazione": sum(1 for task in plan_tasks
                                 if task["group"] == "perturbazione")},
        "reproduction": {"n_training_tasks": sum(
            1 for task in plan_tasks if task["group"] == "training"),
            "n_compared": sum(1 for task in plan_tasks
                              if task["group"] == "training"),
            "n_reproduced_exact": exact, "n_within_5pct": within,
            "note": FIXTURE_NOTE},
        "joint_check": {"thresholds": {"temporal": 1.0, "shape_distance": 1.0},
                        "tasks_temporally_compatible": temporal[:3],
                        "tasks_joint_compatible": [],
                        "n_evaluable": len(tasks), "n_excluded": 0,
                        "n_temporally_compatible": len(temporal[:3]),
                        "n_shape_close": 0, "n_joint_compatible": 0},
    }
