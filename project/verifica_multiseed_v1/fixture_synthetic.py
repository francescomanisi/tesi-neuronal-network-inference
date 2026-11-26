#!/usr/bin/env python3
"""Fixture SINTETICA per il collaudo locale della verifica multi-seme.

Costruisce (a) un piano sorgente finto con le 3 configurazioni per ID ESATTO piu'
due task civetta, (b) un run di riferimento finto con gli stessi file di
`target/` del Job 1 e (c) moduli `brian2`/`automind` finti da esporre ai
sottoprocessi via `PYTHONPATH`. Serve SOLO a esercitare la pipeline con il vero
`pool_runner`/`ppc_worker` e la vera analisi: i numeri della fixture NON sono mai
misure del run HPC reale e il rapporto lo dichiara (`synthetic_fixture = true`).
"""
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

import config_selection as cs
import feature_contract as fc
import round_protocol as rp
import shape_features as sf

T_END = 200.1
DT = 0.001
CONFIGS = ("pert_c05_s005_0013", "pert_c06_s010_0018", "tr_row0887497")
FIXTURE_NOTE = "fixture sintetica per il collaudo locale: non e' il run HPC reale"


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True,
                               allow_nan=False, default=str) + "\n",
                    encoding="utf-8", newline="\n")
    return path


def _theta(index, sigma_scale, factor=1.0):
    base = [0.7, 0.03, 0.08, 0.12, 0.17, 2.9, 1.6, 0.9, 10.0, 360.0, 30.0,
            -60.0, -42.0, -70.0, 4.2, 2.6, -7.0, 5.0, 12000.0, -82.0, 4.0,
            16.0, 11.0, 4.5, 2.8, 3.6, 8.0, 0.9]
    return [float(value) * factor *
            (1.0 + sigma_scale * (position % 3 - 1) * 0.01 * index)
            for position, value in enumerate(base)]


def source_plan_to_memory(reference_run=None):
    """Piano sorgente finto in memoria: con `reference_run` porta la provenance.

    Con `reference_run` il piano dichiara gli stessi campi del piano reale
    (`protocol_sha256`, `reference_run`, `reference_run_fingerprint_sha256`,
    `theta_names`) e l'hash ricostruito dal contenuto, cosi' la validazione della
    sorgente viene esercitata davvero anche nella fixture sintetica.
    """
    plan = {"protocol": "round_mirato_1_fixture", "tasks": _plan_tasks(),
            "note": FIXTURE_NOTE}
    if reference_run is not None:
        fingerprint = cs.round_reference_fingerprint(reference_run)
        plan.update({
            "protocol_sha256": hashlib.sha256(
                cs.canonical(rp.as_dict()).encode("utf-8")).hexdigest(),
            "reference_run": str(Path(reference_run).resolve()),
            "reference_run_fingerprint_sha256": fingerprint["sha256"],
            "theta_names": list(fc.THETA_NAMES)})
    plan["sha256"] = cs.plan_selfhash(plan)
    return plan


def _plan_tasks():
    return [
        {"task": "pert_c05_s005_0013", "group": "perturbazione",
         "stratum": "sigma_005", "row_id": None, "split": "train",
         "theta": _theta(13, 0.05, 0.80), "random_seed": 1173050653,
         "batch_seed": 1938797052, "sigma": 0.05, "center_rank": 5,
         "center_row_id": 804272, "center_task": "vicini_6feature_r05",
         "split_group_key": 804272, "circuit": 5, "replicate": 13,
         "proposal": "gaussian_unit_box_clipped", "clipped_fraction": 0.0,
         "n_clipped": 0, "features_csv": None},
        {"task": "pert_c06_s010_0018", "group": "perturbazione",
         "stratum": "sigma_010", "row_id": None, "split": "train",
         "theta": _theta(18, 0.10, 1.00), "random_seed": 161177840,
         "batch_seed": 1439034059, "sigma": 0.10, "center_rank": 6,
         "center_row_id": 550229, "center_task": "vicini_6feature_r06",
         "split_group_key": 550229, "circuit": 6, "replicate": 18,
         "proposal": "gaussian_unit_box_clipped", "clipped_fraction": 0.1428,
         "n_clipped": 4, "features_csv": None},
        {"task": "tr_row0887497", "group": "training", "stratum": "with_subpeaks",
         "row_id": 887497, "split": "train", "theta": _theta(7, 0.0, 1.25),
         "random_seed": 1251094, "batch_seed": 3613128, "sigma": None,
         "center_rank": None, "center_row_id": None, "split_group_key": 887497,
         "circuit": 887497, "replicate": 0, "proposal": None,
         "clipped_fraction": None, "n_clipped": None,
         "features_csv": {"burst_interval_mean": 27.31728571428572,
                          "burst_interval_cv": 0.1850935009115311,
                          "burst_width_mean": 1.603326161194214,
                          "burst_offset_time_mean": 1.3904523688617296,
                          "burst_mean_fr_mean": 0.8616700804459166,
                          "burst_numsubpeaks_mean": 0.125}},
        {"task": "pert_c05_s005_9999", "group": "perturbazione",
         "stratum": "sigma_005", "row_id": None, "split": "train",
         "theta": _theta(99, 0.05, 1.0), "random_seed": 1, "batch_seed": 2,
         "sigma": 0.05, "center_rank": 5, "center_row_id": 804272,
         "split_group_key": 804272, "circuit": 5, "replicate": 999,
         "proposal": "gaussian_unit_box_clipped", "features_csv": None},
        {"task": "tr_row0000001", "group": "training", "stratum": "with_subpeaks",
         "row_id": 1, "split": "train", "theta": _theta(1, 0.0, 1.0),
         "random_seed": 11, "batch_seed": 22, "circuit": 1, "replicate": 0,
         "split_group_key": 1,
         "features_csv": {"burst_interval_mean": 20.0, "burst_interval_cv": 0.2,
                          "burst_width_mean": 1.5, "burst_offset_time_mean": 1.4,
                          "burst_mean_fr_mean": 0.5,
                          "burst_numsubpeaks_mean": 0.4}},
    ]


def build_source_plan(root, reference_run=None):
    root = Path(root)
    plan = source_plan_to_memory(reference_run)
    path = _write_json(root / "plan.json", plan)
    return {"path": path, "plan": plan}


def _norm_profile(grid, bumps=(0.85, 1.29, 1.83), bump_amp=0.0):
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


def make_trace(burst_times, amplitude, rng, reverb=False):
    from legacy_core import GRID
    t = np.round(np.arange(0, 200101) * DT, 6)
    profile = _norm_profile(GRID, bump_amp=(0.30 if reverb else 0.0))
    rate = np.full(t.shape, 0.5)
    for peak in burst_times:
        absolute = peak + GRID
        inside = (absolute >= t[0]) & (absolute <= t[-1])
        if inside.any():
            rate += amplitude * np.interp(t, absolute, np.maximum(profile, 0.0),
                                          left=0.0, right=0.0)
    rate += rng.normal(0.0, max(0.4, amplitude * 0.002), size=rate.shape)
    return t, np.maximum(rate, 0.0)


def build_reference_run(root):
    root = Path(root)
    target = root / "target"
    target.mkdir(parents=True, exist_ok=True)
    bursts = [float(value) for value in np.arange(10.0, 190.0 + 1e-9, 20.0)]
    t, rate = make_trace(bursts, 400.0, np.random.default_rng(20261003),
                         reverb=True)
    peaks = np.asarray(bursts, dtype=float)
    heights = np.full(peaks.shape, 1.0)
    np.savez(target / "reference_trace.npz", t=t, rate=rate, burst_times=peaks,
             burst_heights=heights)
    record = sf.compute_new_features(t, rate, peaks, heights, "riferimento")
    flat = sf.flatten_new_features(record)
    official = {"burst_interval_mean": 20.0, "burst_interval_cv": 0.05,
                "burst_width_mean": 1.2, "burst_offset_time_mean": 0.9,
                "burst_mean_fr_mean": 0.62, "burst_numsubpeaks_mean": 1.4}
    _write_json(target / "target.json", {"target": official})
    _write_json(target / "quality_summary.json",
                {"summary": {"state": "qc_comparable"}})
    with (target / "analysis_options.pickle").open("wb") as handle:
        pickle.dump({"params_analysis": {"do_pca": False,
                                         "analysis_window": [0.0, T_END]}}, handle)
    with (target / "spikes_seconds_200p1.pickle").open("wb") as handle:
        pickle.dump({"t_end": T_END, "fixture": True}, handle)
    staged = root / "staged"
    staged.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        np.savez(staged / (split + ".npz"),
                 theta=np.zeros((2, len(fc.THETA_NAMES)), dtype=float),
                 features=np.zeros((2, len(fc.FEATURES_6)), dtype=float))
    profile_grid = np.arange(-1000, 3001, dtype=float) * DT
    np.savez(target / "quality_profiles.npz",
             normalized_median=np.asarray(_norm_profile(profile_grid,
                                                        bump_amp=0.30),
                                          dtype=float),
             normalized_q25=np.asarray(_norm_profile(profile_grid, bump_amp=0.30),
                                       dtype=float),
             normalized_q75=np.asarray(_norm_profile(profile_grid, bump_amp=0.30),
                                       dtype=float))
    return {"reference_run": root, "official": official, "flat": flat,
            "record": record}


def fixture_bounds():
    return np.tile(np.asarray([-1.0e6, 1.0e6], dtype=float), (28, 1))


FAKE_MODULES = {
    "brian2.py": '''"""Fixture: finto brian2 (nessuna simulazione reale)."""
second = 1.0


def start_scope():
    return None
''',
    "automind/__init__.py": '"""Fixture: finto pacchetto automind."""\n',
    "automind/sim/__init__.py": "",
    "automind/utils/__init__.py": "",
    "automind/sim/b2_interface.py": '''"""Fixture: cache Brian2 disattivata."""


def set_b2_cache(path, flag=True):
    return {"path": str(path), "flag": bool(flag)}
''',
    "automind/sim/runners.py": '''"""Fixture: simulatore sintetico a forma controllata."""
import os
from pathlib import Path

from automind.common import trace_for


def run_simulator(params):
    settings = params["params_settings"]
    target = os.environ.get("FIXTURE_FAIL_TASK")
    if target and Path.cwd().name == target:
        raise RuntimeError("fixture: guasto sintetico richiesto dal test")
    seed = int(settings.get("random_seed", 1)) + int(settings.get("batch_seed", 0) or 0)
    shape = float(settings.get("synthetic_shape", 0.9))
    t, rate, peaks, heights = trace_for(seed, shape)
    return params, {"exc_spikes": {0: peaks}, "inh_spikes": {},
                    "_fixture_trace": {"t": t, "rate": rate, "peaks": peaks,
                                       "heights": heights}}, None
''',
    "automind/utils/data_utils.py": '''"""Fixture: fill_params_dict finto (nessun prior reale)."""
from automind.common import fill_params


def fill_params_dict(params_sim, frame, prior_dict, n):
    return fill_params(params_sim, frame)
''',
    "automind/utils/analysis_utils.py": '''"""Fixture: compute_summary_features finta con la stessa interfaccia."""
import pandas as pd

from automind.common import features_from_trace


def compute_summary_features(spikes, options):
    trace = spikes["_fixture_trace"]
    features = features_from_trace(trace["t"], trace["rate"], trace["peaks"])
    return {"pop_rates": {"t_ds": trace["t"], "avgpop_rate": trace["rate"]},
            "summary_bursts": pd.DataFrame([features]),
            "summary_burst_stats": {"burst_times": trace["peaks"],
                                    "burst_heights": trace["heights"]}}
''',
    "automind/common.py": '''"""Fixture condivisa: traccia sintetica e feature finte."""
import numpy as np

DT = 0.001
T_END = 200.1
PEAKS = np.arange(10.0, 190.0 + 1e-9, 20.0)
GRID = np.arange(-1000, 3001, dtype=float) * DT


def _norm_profile(reverb):
    base = np.zeros_like(GRID)
    rise = (GRID >= -0.05) & (GRID < 0.0)
    base[rise] = (GRID[rise] + 0.05) / 0.05
    decay = (GRID >= 0.0) & (GRID < 0.6)
    base[decay] = 0.35 + 0.65 * np.exp(-GRID[decay] / 0.18)
    tail = GRID >= 0.6
    base[tail] = 0.35 * np.exp(-(GRID[tail] - 0.6) / 1.2)
    profile = base.copy()
    if reverb:
        for centre in (0.85, 1.29, 1.83):
            profile += 0.30 * np.exp(-((GRID - centre) / 0.045) ** 2)
    return profile


def trace_for(seed, shape=0.9):
    rng = np.random.default_rng(int(seed) % (2 ** 31 - 1))
    reverb = (int(seed) % 2 == 0)
    amplitude = (300.0 + float(int(seed) % 7) * 25.0) * (0.4 + 0.9 * abs(shape))
    peaks = PEAKS + rng.uniform(-0.9, 0.9, size=PEAKS.shape)
    t = np.round(np.arange(0, 200101) * DT, 6)
    profile = _norm_profile(reverb)
    rate = np.full(t.shape, 0.5)
    for peak in peaks:
        absolute = peak + GRID
        inside = (absolute >= t[0]) & (absolute <= t[-1])
        if inside.any():
            rate += amplitude * np.interp(t, absolute, np.maximum(profile, 0.0),
                                          left=0.0, right=0.0)
    rate += rng.normal(0.0, max(0.4, amplitude * 0.002), size=rate.shape)
    rate = np.maximum(rate, 0.0)
    heights = np.full(peaks.shape, 1.0)
    return t, rate, peaks, heights


def features_from_trace(t, rate, peaks):
    intervals = np.diff(peaks)
    width = float(np.mean(intervals)) * 0.06
    return {
        "burst_interval_mean": float(np.mean(intervals)),
        "burst_interval_cv": float(np.std(intervals) / max(np.mean(intervals), 1e-9)),
        "burst_width_mean": width,
        "burst_offset_time_mean": float(np.mean(intervals)) * 0.05,
        "burst_mean_fr_mean": float(np.median(rate)) / max(float(np.max(rate)), 1e-9),
        "burst_numsubpeaks_mean": 1.0,
    }


def fill_params(params_sim, frame):
    rows = []
    for _position, row in frame.iterrows():
        theta = [float(row[name]) for name in row.index]
        rows.append({
            "params_settings": {"sim_time": T_END, "random_seed": 1,
                                "batch_seed": 1, "synthetic_theta": theta,
                                "synthetic_shape": float(theta[0])},
            "params_analysis": {"do_pca": False,
                                "analysis_window": [0.0, T_END],
                                "early_stopped": False},
        })
    return rows[0] if len(rows) == 1 else rows
''',
}


def write_fake_modules(root):
    """Scrive i moduli finti; ritorna la cartella da mettere in PYTHONPATH."""
    root = Path(root)
    for relative, source in FAKE_MODULES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8", newline="\n")
    return root
