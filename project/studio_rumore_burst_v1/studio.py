#!/usr/bin/env python
"""Run the complete local numerical feasibility study.

No network, no package install, no external detector, no production data
rewrite.  The experiment is intentionally a bounded research prototype.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

import rumore_core as core
import rumore_plot as plots
import rumore_report as reports


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
OUTPUTS = WORKSPACE / "outputs" / "studio_rumore_burst_v1"
ZIP_PATH = WORKSPACE / "outputs" / "studio_rumore_burst_v1.zip"
CONFIG_PATH = HERE / "config.json"


def load_config():
    return json.loads(CONFIG_PATH.read_text("utf-8"))


def write_json(path, payload):
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _family_code(name):
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "big")


def _rng(root, group, family, index):
    seed_sequence = np.random.SeedSequence(
        [int(root), int(group), _family_code(family), int(index)]
    )
    return np.random.default_rng(seed_sequence)


def _raw_seed(root, group, family, index):
    seed_sequence = np.random.SeedSequence(
        [int(root), int(group), _family_code(family), int(index), 991]
    )
    return int(seed_sequence.generate_state(1, dtype=np.uint32)[0])


def _counts_for_family(config, family, rng, raw_seed, n_bins):
    if family in config["nuisance_spec"]:
        return core.nuisance_counts(
            family, rng, n_bins, config["nuisance_spec"][family], config["dt_s"]
        ), None, None
    if family in config["positive_spec"]:
        return core.positive_counts(
            family,
            rng,
            raw_seed,
            n_bins,
            config["positive_spec"][family],
            config["dt_s"],
        )
    raise ValueError("unknown family " + family)


def _batch_counts(config, family, root, group, indices, n_bins):
    counts = []
    intervals = []
    truths = []
    for index in indices:
        rng = _rng(root, group, family, index)
        raw_seed = _raw_seed(root, group, family, index)
        values, known, truth = _counts_for_family(
            config, family, rng, raw_seed, n_bins
        )
        counts.append(values.astype(float))
        intervals.append(known)
        truths.append(truth)
    return np.stack(counts), intervals, truths


def _scan_suite(config, counts):
    return {
        "poisson": core.scan_poisson(
            counts,
            widths_s=config["widths_s"],
            dt_s=config["dt_s"],
            flank_s=config["flank_s"],
            guard_s=config["guard_s"],
        ),
        "variance": core.scan_variance(
            counts,
            widths_s=config["widths_s"],
            dt_s=config["dt_s"],
            flank_s=config["flank_s"],
            guard_s=config["guard_s"],
            hac_bandwidth_s=config["variance"]["hac_bandwidth_s"],
        ),
    }


def calibrate_family(config, family, root, group, replicates):
    n_bins = int(round(config["duration_s"] / config["dt_s"]))
    poisson_scores = []
    variance_scores = []
    batch_size = int(config["batch_size"])
    for start in range(0, replicates, batch_size):
        indices = range(start, min(replicates, start + batch_size))
        counts, _, _ = _batch_counts(config, family, root, group, indices, n_bins)
        suite = _scan_suite(config, counts)
        poisson_scores.extend(suite["poisson"]["best_score"].tolist())
        variance_scores.extend(suite["variance"]["best_score"].tolist())
    return {
        "poisson": np.asarray(poisson_scores, float),
        "variance": np.asarray(variance_scores, float),
    }


def calibrate_method(config, method, families):
    if method == "poisson_baseline":
        root = config["seed_root"]["calibration"]
        group = 1
    else:
        root = config["seed_root"]["calibration_broad"]
        group = 2
    rows = []
    score_cache = {}
    cutoff = -math.inf
    n_total = 0
    for family in families:
        scores = calibrate_family(
            config, family, root, group, int(config["calibration_replicates"])
        )
        selected = scores["variance" if method == "variance_hac" else "poisson"]
        score_cache[family] = selected
        local_cutoff, rank = core.empirical_cutoff(selected, config["alpha"])
        cutoff = max(cutoff, local_cutoff)
        n_total += selected.size
        rows.append(
            {
                "family": family,
                "n": int(selected.size),
                "cutoff": local_cutoff,
                "rank_one_based": int(rank),
                "exceed_global_at_this_family": None,
            }
        )
    for row in rows:
        selected = score_cache[row["family"]]
        row["exceed_global_at_this_family"] = int(np.count_nonzero(selected > cutoff))
    return {
        "method": method,
        "families": rows,
        "n": int(n_total),
        "cutoff": float(cutoff),
        "alpha": config["alpha"],
    }


def evaluate_family(
    config,
    family,
    root,
    group,
    replicates,
    cutoff_poisson_baseline,
    cutoff_poisson_broad,
    cutoff_variance,
):
    n_bins = int(round(config["duration_s"] / config["dt_s"]))
    batch_size = int(config["batch_size"])
    scores_poisson = []
    scores_variance = []
    known_poisson = []
    known_variance = []
    known_total = 0
    for start in range(0, replicates, batch_size):
        indices = list(range(start, min(replicates, start + batch_size)))
        counts, intervals, _ = _batch_counts(config, family, root, group, indices, n_bins)
        suite = _scan_suite(config, counts)
        scores_poisson.extend(suite["poisson"]["best_score"].tolist())
        scores_variance.extend(suite["variance"]["best_score"].tolist())
        for row, row_intervals in enumerate(intervals):
            if not row_intervals:
                continue
            for start_s, end_s in row_intervals:
                start_bin = int(round(start_s / config["dt_s"]))
                width_bins = int(round((end_s - start_s) / config["dt_s"]))
                flank_bins = int(round(config["flank_s"] / config["dt_s"]))
                guard_bins = int(round(config["guard_s"] / config["dt_s"]))
                if (
                    start_bin < flank_bins + guard_bins
                    or start_bin + width_bins + guard_bins + flank_bins > n_bins
                ):
                    continue
                known_total += 1
                poisson_value = core.poisson_interval_score(
                    counts[row],
                    start_bin,
                    width_bins,
                    flank_bins,
                    guard_bins,
                )
                variance_value = core.variance_interval_score(
                    counts[row],
                    start_bin,
                    width_bins,
                    flank_bins,
                    guard_bins,
                    int(round(config["variance"]["hac_bandwidth_s"] / config["dt_s"])),
                )
                known_poisson.append(poisson_value)
                known_variance.append(variance_value)
    p = np.asarray(scores_poisson)
    v = np.asarray(scores_variance)
    rows = []
    for method, scores, cutoff, known in (
        ("poisson_baseline", p, cutoff_poisson_baseline, known_poisson),
        ("poisson_broad", p, cutoff_poisson_broad, known_poisson),
        ("variance_hac", v, cutoff_variance, known_variance),
    ):
        flags = int(np.count_nonzero(scores > cutoff))
        low, high = core.wilson_interval(flags, scores.size)
        rows.append(
            {
                "method": method,
                "family": family,
                "n": int(scores.size),
                "flags": flags,
                "proportion": flags / float(scores.size),
                "wilson95": [low, high],
                "known_total": int(len(known)),
                "known_pass": int(np.count_nonzero(np.asarray(known) > cutoff))
                if known
                else 0,
                "known_proportion": (
                    float(np.count_nonzero(np.asarray(known) > cutoff) / len(known))
                    if known
                    else None
                ),
                "cutoff": float(cutoff),
            }
        )
    return rows


def create_known_cases(config):
    n_bins = int(round(config["duration_s"] / config["dt_s"]))
    cases = []
    counts, intervals = core.old_control_counts(
        20261015, single=False, duration_s=config["duration_s"], dt_s=config["dt_s"]
    )
    cases.append(
        {
            "case": "tonico_precedente",
            "counts": counts.astype(float),
            "intervals": intervals,
            "source": "generatore grezzo congelato, seme 20261015",
            "subtitle": "60 canali Poisson a 3 Hz; nessun evento iniettato.",
        }
    )
    counts, intervals = core.old_control_counts(
        20261016, single=True, duration_s=config["duration_s"], dt_s=config["dt_s"]
    )
    cases.append(
        {
            "case": "raffiche_singolo_precedenti",
            "counts": counts.astype(float),
            "intervals": intervals,
            "source": "generatore grezzo congelato, seme 20261016",
            "subtitle": "Un canale con 100 spike per pacchetto da 0.5 s ogni 5 s.",
        }
    )
    counts, intervals = core.old_control_counts(
        20261031, single=True, duration_s=config["duration_s"], dt_s=config["dt_s"]
    )
    cases.append(
        {
            "case": "raffiche_A13_simile",
            "counts": counts.astype(float),
            "intervals": intervals,
            "source": "generatore grezzo congelato, seme 20261031",
            "subtitle": "Toy A13-like; non è una replica del file A13 grezzo.",
        }
    )
    known_root = config["seed_root"]["known_cases"]
    for family, title in (
        ("nb_high", "sola_varianza"),
        ("cox_high", "cox_correlato"),
        ("drift_high", "deriva_lineare"),
        ("step_high", "cambio_permanente"),
    ):
        rng = _rng(known_root, 4, family, 17)
        counts = core.nuisance_counts(
            family, rng, n_bins, config["nuisance_spec"][family], config["dt_s"]
        )
        cases.append(
            {
                "case": title,
                "counts": counts,
                "intervals": [],
                "source": "famiglia di disturbo sintetica, seme derivato 202610280",
                "subtitle": "Nessuna finestra transitoria nota; il cambio permanente non deve essere un burst.",
            }
        )
    rng = _rng(known_root, 4, "a11_like_plateau", 41)
    counts, intervals, _ = core.positive_counts(
        "a11_like_plateau",
        rng,
        _raw_seed(known_root, 4, "a11_like_plateau", 41),
        n_bins,
        config["positive_spec"]["a11_like_plateau"],
        config["dt_s"],
    )
    cases.append(
        {
            "case": "plateau_A11_like_toy",
            "counts": counts,
            "intervals": intervals,
            "source": "toy con parametri fissati; NON è A11 grezzo",
            "subtitle": "Plateau ripetuti da 0.8 s su fondo 18 conteggi/bin.",
        }
    )
    for family, title in (("triangular", "triangolo"), ("close_pairs", "coppie_vicine")):
        rng = _rng(known_root, 4, family, 43)
        counts, intervals, _ = core.positive_counts(
            family,
            rng,
            _raw_seed(known_root, 4, family, 43),
            n_bins,
            config["positive_spec"][family],
            config["dt_s"],
        )
        cases.append(
            {
                "case": title,
                "counts": counts.astype(float),
                "intervals": intervals,
                "source": "toy positivo con parametri fissati",
                "subtitle": "Eventi noti; l'acceptance non è una precisione finale.",
            }
        )
    return cases


def score_real_target(path, config):
    with np.load(path, allow_pickle=False) as archive:
        trains = [archive[key] for key in archive.files]
    full_counts = core.bin_spike_times(
        trains, 200.1, config["dt_s"]
    ).astype(float)
    n_bins = int(round(config["duration_s"] / config["dt_s"]))
    counts = full_counts[:n_bins]
    result_p = core.scan_poisson(
        counts[None, :],
        widths_s=config["widths_s"],
        dt_s=config["dt_s"],
        flank_s=config["flank_s"],
        guard_s=config["guard_s"],
        profile=True,
    )
    result_v = core.scan_variance(
        counts[None, :],
        widths_s=config["widths_s"],
        dt_s=config["dt_s"],
        flank_s=config["flank_s"],
        guard_s=config["guard_s"],
        hac_bandwidth_s=config["variance"]["hac_bandwidth_s"],
        profile=True,
    )
    return {
        "counts": counts,
        "full_counts": full_counts,
        "n_spikes": int(sum(np.asarray(train).size for train in trains)),
        "channels": len(trains),
        "scan_poisson": result_p,
        "scan_variance": result_v,
    }


def make_denoise_truth(name, spec, n_bins, dt_s):
    truth = np.full(n_bins, float(spec["base_mean"]))
    isolated = False
    if name in ("zero", "low_poisson"):
        return truth, isolated
    width_bins = int(round(float(spec["width_s"]) / dt_s))
    start_bin = int(round(float(spec["start_s"]) / dt_s))
    if name in ("weak_triangle", "strong_triangle"):
        shape = 1.0 - np.abs(np.linspace(-1.0, 1.0, width_bins))
        truth[start_bin : start_bin + width_bins] += float(spec["excess_peak"]) * shape
        isolated = True
    elif name == "plateau":
        truth[start_bin : start_bin + width_bins] += float(spec["excess_mean"])
    elif name == "close_pairs":
        gap_bins = int(round(float(spec["gap_s"]) / dt_s))
        truth[start_bin : start_bin + width_bins] += float(spec["excess_mean"])
        second = start_bin + width_bins + gap_bins
        truth[second : second + width_bins] += float(spec["excess_mean"])
    else:
        raise ValueError("unknown denoise scenario " + name)
    return truth, isolated


def run_denoise(config):
    n_bins = int(round(config["duration_s"] / config["dt_s"]))
    root = config["seed_root"]["denoise"]
    replicates = int(config["denoise_replicates"])
    scenarios = {}
    for name, spec in config["denoise_scenarios"].items():
        truth, isolated = make_denoise_truth(name, spec, n_bins, config["dt_s"])
        rows = {method: [] for method in ("raw", "moving_average", "anscombe_haar")}
        representative = None
        for index in range(replicates):
            rng = _rng(root, 5, name, index)
            counts = rng.poisson(truth).astype(float)
            moving = core.moving_average(
                counts, int(round(config["denoise"]["moving_average_s"] / config["dt_s"]))
            )
            denoised = core.denoise_anscombe_haar(
                counts,
                threshold=float(config["denoise"]["haar_threshold"]),
                levels=int(config["denoise"]["haar_levels"]),
                cycles=int(config["denoise"]["cycle_shifts"]),
            )
            estimates = {
                "raw": counts,
                "moving_average": moving,
                "anscombe_haar": denoised,
            }
            for method, estimate in estimates.items():
                rows[method].append(
                    core.intensity_metrics(
                        estimate,
                        truth,
                        float(spec["base_mean"]),
                        isolated_event=isolated,
                        dt_s=config["dt_s"],
                    )
                )
            if index == 0:
                representative = {
                    "counts": counts,
                    "moving_average": moving,
                    "anscombe_haar": denoised,
                }
        scenarios[name] = {
            "truth": truth.tolist(),
            "metrics": {
                method: core.summarize_metric_rows(values)
                for method, values in rows.items()
            },
            "representative": {
                key: value.tolist() for key, value in representative.items()
            },
            "isolated_event": isolated,
            "base_mean": float(spec["base_mean"]),
        }
    return {"replicates": replicates, "scenarios": scenarios}


def build_manifest(config):
    sources = {}
    for name, relative in config["sources"].items():
        path = WORKSPACE / relative
        sources[name] = {
            "path": relative,
            "exists": path.exists(),
            "sha256": core.sha256_file(path) if path.exists() else None,
        }
    a11_path = config["hpc"]["a11_raw_path"]
    sources["a11_raw_hpc"] = {
        "path": a11_path,
        "exists": Path(a11_path).exists(),
        "sha256_expected": config["hpc"]["a11_raw_sha256"],
        "status": "local_file_not_expected",
    }
    code = {}
    for path in sorted(HERE.rglob("*")):
        if not path.is_file() or path.suffix not in (".py", ".sh", ".slurm"):
            continue
        if "__pycache__" in str(path):
            continue
        code[path.relative_to(HERE).as_posix()] = core.sha256_file(path)
    return {
        "config_sha256": core.sha256_file(CONFIG_PATH),
        "code_sha256": code,
        "sources": sources,
        "python": sys.version,
        "numpy": np.__version__,
        "workspace": str(WORKSPACE),
    }


def write_csvs(out, results):
    calibration = results["calibration"]
    with (out / "calibration.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "method",
                "family",
                "n",
                "cutoff",
                "rank_one_based",
                "exceed_global_at_this_family",
            ]
        )
        for method, payload in calibration.items():
            for row in payload["families"]:
                writer.writerow(
                    [
                        method,
                        row["family"],
                        row["n"],
                        row["cutoff"],
                        row["rank_one_based"],
                        row["exceed_global_at_this_family"],
                    ]
                )
            writer.writerow(
                [method, "COMMON_CUTOFF", payload["n"], payload["cutoff"], "", ""]
            )
    with (out / "family_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "kind",
                "method",
                "family",
                "n",
                "flags",
                "proportion",
                "wilson_low",
                "wilson_high",
                "known_pass",
                "known_total",
            ]
        )
        for kind in ("null", "positive"):
            for row in results["tests"][kind]:
                writer.writerow(
                    [
                        kind,
                        row["method"],
                        row["family"],
                        row["n"],
                        row["flags"],
                        row["proportion"],
                        row["wilson95"][0],
                        row["wilson95"][1],
                        row["known_pass"],
                        row["known_total"],
                    ]
                )
    with (out / "denoise_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "scenario",
                "method",
                "metric",
                "n",
                "mean",
                "sd",
                "ci95_low",
                "ci95_high",
            ]
        )
        for scenario, payload in results["denoise"]["scenarios"].items():
            for method, metrics in payload["metrics"].items():
                for metric, summary in metrics.items():
                    interval = summary["ci95"] or [None, None]
                    writer.writerow(
                        [
                            scenario,
                            method,
                            metric,
                            summary["n"],
                            summary["mean"],
                            summary["sd"],
                            interval[0],
                            interval[1],
                        ]
                    )


def make_archive(out):
    staging_parent = WORKSPACE / "tmp"
    staging_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staging_parent) as temporary:
        stage = Path(temporary) / "studio_rumore_burst_v1"
        stage.mkdir()
        shutil.copytree(
            HERE,
            stage / "project" / "studio_rumore_burst_v1",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.zip"),
        )
        shutil.copytree(
            out,
            stage / "outputs" / "studio_rumore_burst_v1",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.zip"),
        )
        manifest = core.build_archive_manifest(stage)
        write_json(stage / "outputs" / "studio_rumore_burst_v1" / "ARCHIVE_MANIFEST.json", manifest)
        write_json(stage / "ARCHIVE_MANIFEST.json", manifest)
        write_json(out / "ARCHIVE_MANIFEST.json", manifest)
        core.write_archive(stage, ZIP_PATH, manifest)
        if not core.verify_archive(ZIP_PATH, manifest):
            raise RuntimeError("archive verification failed")
        return manifest


def write_hpc_readme(out, config):
    text = f"""# Replay A11 sull'HPC

Questo pacchetto contiene il codice locale e il launcher HPC. Il replay reale non
è stato eseguito e nessun risultato A11 è incluso.

Parametri bloccati:

```text
raw: {config['hpc']['a11_raw_path']}
sha256: {config['hpc']['a11_raw_sha256']}
popolazione: {config['hpc']['population']} (200 unità attese)
python: {config['hpc']['python']}
durata sorgente: {config['hpc']['expected_duration_s']} s
crop analitico: {config['hpc']['analysis_crop_s']} s
zoom target: {config['hpc']['target_zoom_s']} s
```

Comando dopo aver estratto il pacchetto (dal login node Slurm):

```bash
bash project/studio_rumore_burst_v1/hpc/run_a11.sh /scratch1/fmanisi/tesi_automind/env_automind/bin/python
```

Il launcher verifica `SOURCE_MANIFEST.json` e `HPC_THRESHOLDS.json`, invia
`job_a11.slurm` con 4 CPU, 16 GB e un'ora, e stampa job ID, directory unica e
percorso dell'archivio. Prima dell'invio il launcher salva e verifica una copia
di sorgente/config/soglie in una directory unica; il job la verifica di nuovo,
limita i thread
BLAS, esegue il replay e conserva log e archivio anche in caso di errore. Il
replay verifica path, hash, durata 200.1 s e 200 unità `exc_spikes` prima di
contare; non usa toy come sostituto. Il crop analitico è [80,200) s e il target
[160,180) s, con tempi assoluti nella figura e nel JSON. Nessun job è stato
inviato da questa macchina.
"""
    (out / "HPC_REPLAY.md").write_text(text, encoding="utf-8")


def make_hpc_crop_fixture(config, thresholds, out, figures_dir):
    """Build a clearly synthetic crop/zoom QA fixture; never an A11 claim."""
    rng = np.random.default_rng(202610299)
    source_duration = float(config["hpc"]["expected_duration_s"])
    n_source = int(round(source_duration / config["dt_s"]))
    full_counts = rng.poisson(18.0, n_source).astype(float)
    full_counts[1605:1610] += 40.0
    crop_start_s, crop_stop_s = [
        float(value) for value in config["hpc"]["analysis_crop_s"]
    ]
    target_zoom_s = tuple(float(value) for value in config["hpc"]["target_zoom_s"])
    crop_start = int(round(crop_start_s / config["dt_s"]))
    crop_stop = int(round(crop_stop_s / config["dt_s"]))
    counts = full_counts[crop_start:crop_stop]
    p = core.scan_poisson(
        counts[None, :],
        widths_s=config["widths_s"],
        dt_s=config["dt_s"],
        flank_s=config["flank_s"],
        guard_s=config["guard_s"],
        profile=True,
    )
    v = core.scan_variance(
        counts[None, :],
        widths_s=config["widths_s"],
        dt_s=config["dt_s"],
        flank_s=config["flank_s"],
        guard_s=config["guard_s"],
        hac_bandwidth_s=config["variance"]["hac_bandwidth_s"],
        profile=True,
    )
    moving = core.moving_average(
        counts,
        int(round(config["denoise"]["moving_average_s"] / config["dt_s"])),
    )
    denoised = core.denoise_anscombe_haar(
        counts,
        threshold=float(config["denoise"]["haar_threshold"]),
        levels=int(config["denoise"]["haar_levels"]),
        cycles=int(config["denoise"]["cycle_shifts"]),
    )
    best_p = dict(p["best_scores"][0])
    best_v = dict(v["best_scores"][0])
    best_p["source_start_s"] = best_p["start_s"] + crop_start_s
    best_p["source_end_s"] = best_p["end_s"] + crop_start_s
    best_v["source_start_s"] = best_v["start_s"] + crop_start_s
    best_v["source_end_s"] = best_v["end_s"] + crop_start_s
    payload = {
        "synthetic_fixture": True,
        "a11_claim": False,
        "source_duration_s": source_duration,
        "analysis_crop_s": [crop_start_s, crop_stop_s],
        "target_zoom_s": list(target_zoom_s),
        "full_source_bins": int(full_counts.size),
        "crop_bins": int(counts.size),
        "scan_time_offset_s": crop_start_s,
        "best_poisson_local": p["best_scores"][0],
        "best_poisson_source": best_p,
        "best_variance_local": v["best_scores"][0],
        "best_variance_source": best_v,
        "target_contains_best_poisson": (
            target_zoom_s[0] <= best_p["source_start_s"] < target_zoom_s[1]
            or target_zoom_s[0] < best_p["source_end_s"] <= target_zoom_s[1]
        ),
    }
    if counts.size != int(round((crop_stop_s - crop_start_s) / config["dt_s"])):
        raise RuntimeError("HPC fixture crop length mismatch")
    if not payload["target_contains_best_poisson"]:
        raise RuntimeError("HPC fixture did not map the target event into the crop")
    plots.hpc_crop_panel(
        figures_dir / "hpc_crop_synthetic_fixture.png",
        "FIXTURE SINTETICO (non A11): crop 80-200 s",
        counts,
        moving,
        denoised,
        p["profile"],
        v["profile"],
        poisson_baseline_cutoff=thresholds["poisson_baseline"],
        poisson_broad_cutoff=thresholds["poisson_broad"],
        variance_cutoff=thresholds["variance_hac"],
        best_poisson=p["best_scores"][0],
        best_variance=v["best_scores"][0],
        crop_start_s=crop_start_s,
        target_zoom_s=target_zoom_s,
        dt=config["dt_s"],
    )
    write_json(out / "HPC_CROP_FIXTURE.json", payload)
    return payload


def run(output=OUTPUTS):
    started = time.perf_counter()
    config = load_config()
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(
            "output directory is not empty; preserve the run or choose a new --output"
        )
    output.mkdir(parents=True, exist_ok=True)
    figures_dir = output / "figures"
    figures_dir.mkdir()
    manifest = build_manifest(config)
    write_json(output / "FROZEN_CONFIG.json", config)
    write_json(output / "SOURCE_MANIFEST.json", manifest)
    (output / "RUN_LOG.txt").write_text(
        "started\n"
        + "config_sha256="
        + manifest["config_sha256"]
        + "\n"
        + f"python={sys.version.splitlines()[0]}\n"
        + f"numpy={np.__version__}\n",
        encoding="utf-8",
    )
    n_bins = int(round(config["duration_s"] / config["dt_s"]))

    calibration = {}
    calibration["poisson_baseline"] = calibrate_method(
        config,
        "poisson_baseline",
        ["poisson_low", "poisson_high"],
    )
    calibration["poisson_broad"] = calibrate_method(
        config,
        "poisson_broad",
        config["calibration_families"],
    )
    calibration["variance_hac"] = calibrate_method(
        config,
        "variance_hac",
        config["calibration_families"],
    )
    cutoff_poisson_baseline = calibration["poisson_baseline"]["cutoff"]
    cutoff_poisson = calibration["poisson_broad"]["cutoff"]
    cutoff_variance = calibration["variance_hac"]["cutoff"]
    hpc_thresholds = {
        "config_sha256": manifest["config_sha256"],
        "poisson_baseline": cutoff_poisson_baseline,
        "poisson_broad": cutoff_poisson,
        "variance_hac": cutoff_variance,
        "alpha": config["alpha"],
        "guard_s": config["guard_s"],
        "analysis_crop_s": config["hpc"]["analysis_crop_s"],
        "target_zoom_s": config["hpc"]["target_zoom_s"],
    }
    write_json(output / "HPC_THRESHOLDS.json", hpc_thresholds)
    test_root = config["seed_root"]["test"]

    test_null = []
    for family in config["test_null_families"]:
        rows = evaluate_family(
            config,
            family,
            test_root,
            3,
            int(config["test_replicates"]),
            cutoff_poisson_baseline,
            cutoff_poisson,
            cutoff_variance,
        )
        for row in rows:
            row["kind"] = "null"
        test_null.extend(rows)
    test_positive = []
    for family in config["test_positive_families"]:
        rows = evaluate_family(
            config,
            family,
            test_root,
            3,
            int(config["test_replicates"]),
            cutoff_poisson_baseline,
            cutoff_poisson,
            cutoff_variance,
        )
        for row in rows:
            row["kind"] = "positive"
        test_positive.extend(rows)

    known_cases = create_known_cases(config)
    known_rows = []
    case_figures = []
    for case in known_cases:
        p = core.scan_poisson(
            case["counts"][None, :],
            widths_s=config["widths_s"],
            dt_s=config["dt_s"],
            flank_s=config["flank_s"],
            guard_s=config["guard_s"],
            profile=True,
        )
        v = core.scan_variance(
            case["counts"][None, :],
            widths_s=config["widths_s"],
            dt_s=config["dt_s"],
            flank_s=config["flank_s"],
            guard_s=config["guard_s"],
            hac_bandwidth_s=config["variance"]["hac_bandwidth_s"],
            profile=True,
        )
        best_p = p["best_scores"][0]
        best_v = v["best_scores"][0]
        row = {
            "case": case["case"],
            "source": case["source"],
            "subtitle": case["subtitle"],
            "known_windows": len(case["intervals"]),
            "max_poisson": float(p["best_score"][0]),
            "poisson_baseline_flag": bool(
                p["best_score"][0] > cutoff_poisson_baseline
            ),
            "poisson_broad_flag": bool(p["best_score"][0] > cutoff_poisson),
            "poisson_flag": bool(p["best_score"][0] > cutoff_poisson),
            "max_variance": float(v["best_score"][0]),
            "variance_flag": bool(v["best_score"][0] > cutoff_variance),
            "best_poisson": best_p,
            "best_variance": best_v,
        }
        known_rows.append(row)
        filename = "case_" + case["case"] + ".png"
        plots.case_panel(
            figures_dir / filename,
            case["case"],
            case["subtitle"],
            case["counts"],
            p["profile"],
            v["profile"],
            poisson_cutoff=cutoff_poisson,
            poisson_baseline_cutoff=cutoff_poisson_baseline,
            variance_cutoff=cutoff_variance,
            intervals=case["intervals"],
            dt=config["dt_s"],
        )
        case_figures.append((case["case"], "figures/" + filename, case["subtitle"]))

    real_rows = []
    real_figures = []
    for target, relative in (
        ("sara_glut", config["sources"]["sara"]),
        ("ipsc_div20", config["sources"]["ipsc"]),
    ):
        path = WORKSPACE / relative
        scored = score_real_target(path, config)
        best_p = scored["scan_poisson"]["best_scores"][0]
        best_v = scored["scan_variance"]["best_scores"][0]
        moving = core.moving_average(
            scored["counts"],
            int(round(config["denoise"]["moving_average_s"] / config["dt_s"])),
        )
        denoised = core.denoise_anscombe_haar(
            scored["counts"],
            threshold=float(config["denoise"]["haar_threshold"]),
            levels=int(config["denoise"]["haar_levels"]),
            cycles=int(config["denoise"]["cycle_shifts"]),
        )
        row = {
            "target": target,
            "source": relative,
            "sha256": core.sha256_file(path),
            "channels": scored["channels"],
            "n_spikes": scored["n_spikes"],
            "formal_duration_s": config["duration_s"],
            "full_window_s": 200.1,
            "max_poisson": float(scored["scan_poisson"]["best_score"][0]),
            "poisson_baseline_flag": bool(
                scored["scan_poisson"]["best_score"][0] > cutoff_poisson_baseline
            ),
            "poisson_broad_flag": bool(
                scored["scan_poisson"]["best_score"][0] > cutoff_poisson
            ),
            "poisson_flag": bool(
                scored["scan_poisson"]["best_score"][0] > cutoff_poisson
            ),
            "max_variance": float(scored["scan_variance"]["best_score"][0]),
            "variance_flag": bool(
                scored["scan_variance"]["best_score"][0] > cutoff_variance
            ),
            "best_poisson": best_p,
            "best_variance": best_v,
            "denoise": {
                "anscombe_min": float(denoised.min()),
                "anscombe_max": float(denoised.max()),
                "negative_fraction": float(np.mean(denoised < 0.0)),
                "moving_average_min": float(moving.min()),
                "moving_average_max": float(moving.max()),
            },
        }
        real_rows.append(row)
        filename = "real_" + target + ".png"
        plots.real_panel(
            figures_dir / filename,
            target,
            scored["counts"],
            moving,
            denoised,
            scored["scan_poisson"]["profile"],
            scored["scan_variance"]["profile"],
            poisson_cutoff=cutoff_poisson,
            poisson_baseline_cutoff=cutoff_poisson_baseline,
            variance_cutoff=cutoff_variance,
            best_poisson=best_p,
            best_variance=best_v,
            dt=config["dt_s"],
        )
        real_figures.append(
            (
                target,
                "figures/" + filename,
                "Primi 120 s della finestra da 200.1 s; nessuna verità latente.",
            )
        )

    denoise = run_denoise(config)
    denoise_figures = []
    for scenario, payload in denoise["scenarios"].items():
        rep = payload["representative"]
        if scenario in ("weak_triangle", "strong_triangle"):
            start, end = 58.0, 63.0
        elif scenario == "close_pairs":
            start, end = 48.0, 53.0
        elif scenario == "plateau":
            start, end = 38.0, 44.0
        else:
            start, end = 0.0, 20.0
        filename = "denoise_" + scenario + ".png"
        plots.denoise_panel(
            figures_dir / filename,
            scenario,
            payload["truth"],
            rep["counts"],
            rep["moving_average"],
            rep["anscombe_haar"],
            payload["metrics"],
            start,
            end,
            config["dt_s"],
        )
        denoise_figures.append(
            (
                scenario,
                "figures/" + filename,
                "Metriche aggregate su 100 replicati Poisson; un solo replicato è mostrato.",
            )
        )

    subtraction = core.subtraction_control(
        np.random.default_rng(config["seed_root"]["subtraction"]),
        mean=18.0,
        samples=200000,
    )
    plots.subtraction_panel(figures_dir / "controllo_sottrazione.png", subtraction)
    write_hpc_readme(output, config)
    hpc_fixture = make_hpc_crop_fixture(
        config, hpc_thresholds, output, figures_dir
    )

    results = {
        "experiment": "studio_rumore_burst_v1",
        "config": config,
        "freeze": {
            "config_sha256": manifest["config_sha256"],
            "source_manifest": "SOURCE_MANIFEST.json",
            "frozen_before_test_output": True,
        },
        "calibration": calibration,
        "tests": {"null": test_null, "positive": test_positive},
        "known_cases": known_rows,
        "real": real_rows,
        "denoise": denoise,
        "subtraction": subtraction,
        "hpc_thresholds": hpc_thresholds,
        "hpc_crop_fixture": hpc_fixture,
        "elapsed_s": time.perf_counter() - started,
        "limitations": [
            "Thresholds are calibrated for a complete 120 s recording.",
            "Known-window acceptance is not event precision/recall or segmentation.",
            "Cox and negative-binomial families are generative nuisance benchmarks.",
            "A11-like plateau toys are not an A11 replay.",
            "Real-data panels contain exploratory evidence, not latent-truth accuracy.",
        ],
    }
    write_csvs(output, results)
    figures = {
        "real": real_figures,
        "cases": case_figures,
        "denoise": denoise_figures,
        "subtraction": "figures/controllo_sottrazione.png",
        "hpc": (
            "HPC crop fixture (sintetica)",
            "figures/hpc_crop_synthetic_fixture.png",
            "Fixture sintetica: crop 80-200 s, zoom 160-180 s. NON è A11.",
        ),
    }
    reports.write_reports(output, results, figures)
    write_json(output / "RESULTS.json", results)
    elapsed = time.perf_counter() - started
    with (output / "RUN_LOG.txt").open("a", encoding="utf-8") as handle:
        handle.write(f"completed elapsed_s={elapsed:.3f}\n")
        handle.write(
            "cutoff_poisson=%.6f cutoff_variance=%.6f\n"
            % (cutoff_poisson, cutoff_variance)
        )
    make_archive(output)
    print(
        json.dumps(
            {
                "status": "complete",
                "output": str(output),
                "zip": str(ZIP_PATH),
                "cutoff_poisson": cutoff_poisson,
                "cutoff_variance": cutoff_variance,
                "elapsed_s": elapsed,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUTPUTS))
    parser.add_argument("--archive-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.archive_only:
        config = load_config()
        write_json(Path(arguments.output) / "SOURCE_MANIFEST.json", build_manifest(config))
        manifest = make_archive(Path(arguments.output))
        print(
            json.dumps(
                {
                    "status": "archive_complete",
                    "zip": str(ZIP_PATH),
                    "files": len(manifest["files"]),
                },
                indent=2,
            )
        )
        return
    run(Path(arguments.output))


if __name__ == "__main__":
    main()
