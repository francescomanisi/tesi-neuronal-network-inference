from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[1]
WORK = ROOT / "outputs"
RASTER_SEED = 20261126
FEATURES = (
    "burst_interval_mean",
    "burst_interval_cv",
    "burst_width_mean",
    "burst_offset_time_mean",
)
PLOT_STOP = 200.0
UNAVAILABLE = "non disponibile"
THESIS = Path("C:/Users/franc/OneDrive - Unimore/Desktop/Tesi Giugliano")


def source(path, line=None, **fields):
    value = str(path.resolve()) if isinstance(path, Path) else path
    return {"file": value, "line": line, **fields}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def select_by_time(t, values):
    keep = (t >= 0.0) & (t < PLOT_STOP)
    return values[keep]


def raster(path, prefix, n_units, *, fs=None):
    with np.load(path, allow_pickle=False) as archive:
        ids = sorted(int(key.removeprefix(prefix)) for key in archive.files)
        if len(ids) < n_units:
            raise ValueError(f"Not enough series in {path}")
        chosen = np.sort(np.random.default_rng(RASTER_SEED).choice(ids, n_units, replace=False))
        by_index = {int(key.removeprefix(prefix)): key for key in archive.files}
        times = []
        rows = []
        for index in chosen:
            train = archive[by_index[index]]
            if fs is not None:
                train = np.round(train * fs).astype(np.int64) / fs
            if train.ndim != 1 or not np.isfinite(train).all() or (np.diff(train) < 0).any():
                raise ValueError(f"Invalid spike train in {path}")
            cropped = select_by_time(train, train)
            times.append(cropped)
            rows.append(np.full(cropped.size, index, dtype=np.int64))
    return np.concatenate(times), np.concatenate(rows), chosen


def trace(path, t_key="t", rate_key="rate", peaks_key="burst_times"):
    with np.load(path, allow_pickle=False) as archive:
        t = archive[t_key]
        rate = archive[rate_key]
        peaks = archive[peaks_key]
    if t.ndim != 1 or rate.shape != t.shape or peaks.ndim != 1:
        raise ValueError(f"Unexpected trace shape in {path}")
    if not all(np.isfinite(values).all() for values in (t, rate, peaks)):
        raise ValueError(f"Non-finite trace in {path}")
    if (np.diff(peaks) <= 0).any():
        raise ValueError(f"Peaks out of order in {path}")
    return select_by_time(t, t), select_by_time(t, rate), select_by_time(peaks, peaks)


def assert_same_grid(a, b):
    if not np.array_equal(a, b) or a.size != 200_000:
        raise ValueError("Expected the same native 1 ms grid throughout [0, 200) s")
    np.testing.assert_allclose(a, np.arange(a.size) / 1000, rtol=0, atol=5e-14)


def relative(sim, rec):
    return {name: float((sim[name] / rec[name] - 1) * 100) for name in FEATURES}


def write(stem, arrays, metadata):
    metadata["array_keys"] = sorted(arrays)
    metadata["relative_difference_definition"] = "(sim / rec - 1) * 100"
    metadata["render_window_s"] = {"start": 0, "stop_exclusive": 200}
    metadata["units"] = {
        "t": "s",
        "spike_times": "s, relative to start of inference input",
        "rate": "AutoMIND mean spikes/s per included series",
        "statistics": dict(zip(FEATURES, ("s", "dimensionless", "s", "s"))),
    }
    np.savez_compressed(OUTPUT / f"{stem}.npz", **arrays)
    (OUTPUT / f"{stem}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def export_i23252():
    archive = WORK / "review_top10_layout_demo2/top10_layout_demo2_v1"
    group = archive / "targets/ipsc_div20"
    arm = group / "arms/originale"
    code = archive / "code"
    ranking = arm / "GALLERIA_TOP10/TUTTI_20_CANDIDATI.csv"
    rows = read_rows(ranking)
    best, = [r for r in rows if r["fit_rank"] == "1"]
    task = arm / "tasks" / best["task"]
    target_info = read_json(group / "real/source.json")["target"]
    target_stats = arm / "target/analysis.json"
    native_stats = task / "native_analysis.json"
    rec, sim = read_json(target_stats), read_json(native_stats)
    archived = read_json(task / "identity_report.json")
    identity = archived["raw_seeds"]
    sampling = arm / "sampling/sampling_report.json"
    report = read_json(sampling)
    reuse_job = WORK / "review_segnali_semplici_b71b41b1af/confronto_segnali_semplici_v1/LAUNCH_JOB_ID.txt"
    reuse = read_json(task / "reuse.json")
    reuse_command = reuse_job.parent / "LAUNCH_COMMAND.json"
    assert reuse["source_task"].startswith(read_json(reuse_command)[-1] + "/")
    rec_path = arm / "target/rate_trace.npz"
    sim_path = task / "native_rate_trace.npz"
    rec_raster = group / "real/spikes_window.npz"
    sim_raster = task / "spikes_native.npz"
    rec_t, rec_rate, rec_peaks = trace(rec_path)
    sim_t, sim_rate, sim_peaks = trace(sim_path)
    assert_same_grid(rec_t, sim_t)
    rec_spikes_t, rec_spikes_ch, rec_ids = raster(
        rec_raster, "channel_", 50, fs=target_info["fs_hz"])
    sim_spikes_t, sim_spikes_id, sim_ids = raster(sim_raster, "unit_", 200)
    assert len(rows) == report["selected_rows"] == 20
    assert all(rec["features"][k] == float(best[f"target_{k}"]) for k in FEATURES)
    assert all(sim["features"][k] == float(best[f"sim_{k}"]) for k in FEATURES)
    assert not rec["custom_detector_used"] and not sim["custom_detector_used"]
    assert archived["ok"] and identity["early_stopped"] is False
    assert best["candidate"] == "2" and best["state"] == "analyzed"
    assert len(rec_peaks) == rec["detected"] and len(sim_peaks) == sim["detected"]
    arrays = dict(
        rec_t=rec_t, rec_rate=rec_rate, rec_peaks=rec_peaks,
        rec_spikes_t=rec_spikes_t, rec_spikes_ch=rec_spikes_ch, rec_raster_channels=rec_ids,
        sim_t=sim_t, sim_rate=sim_rate, sim_peaks=sim_peaks,
        sim_spikes_t=sim_spikes_t, sim_spikes_id=sim_spikes_id, sim_raster_units=sim_ids,
    )
    write("i23252_div20", arrays, {
        "dataset": target_info["label"],
        "completeness": "complete",
        "registration": {
            "file": target_info["path"],
            "duration_s": target_info["recording_duration_s"],
            "inference_window_original_time_s": [370, 570.1],
            "window_displayed_original_time_s": [370, 570],
            "analysis_exposure_s": rec["duration_s"],
            "fs_hz": target_info["fs_hz"],
            "sources": [source(group / "real/source.json", 4), source(code / "confronto_semplici.py", 109)],
        },
        "run": {
            "slurm_job": int((archive / "LAUNCH_JOB_ID.txt").read_text().strip()),
            "arm": "originale",
            "source_slurm_job": int(reuse_job.read_text().strip()),
            "source_run_and_task": reuse["source_task"],
            "source_raw": read_json(task / "raw_provenance.json")["raw"],
            "sources": [source(archive / "LAUNCH_COMMAND.json", 9), source(task / "reuse.json", 2), source(reuse_job, 1)],
        },
        "selection": {
            "posterior": "official 5065886, original detector and checkpoint preprocessing",
            "proposals": report["cfg_algorithm"]["oversample_factor"] * report["selected_rows"],
            "simulated": len(rows),
            "reused": sum(row["source_reuse"] == "True" for row in rows),
            "scored": sum(bool(row["fit_rank"]) for row in rows),
            "criterion": "sum(abs(log10(sim[i]) - log10(rec[i]))) over the 4 conditioning features",
            "sources": [source(sampling, 54), source(code / "classic_inference.py", 65),
                        source(code / "top10_report.py", 24), source(ranking, 2)],
        },
        "analysis": {
            "configured_analysis_window_s": [5.1, None],
            "burst_threshold_search_window_s": [20, None],
            "burst_detection_trace_window_s": [0, rec["duration_s"]],
            "measurement_seed": rec["measurement_seed"],
            "note": "20 s is the start of the peak-threshold search, not a cutoff for detected peaks",
            "sources": [source(code / "author_measure.py", 22),
                        source(code / "PROTOCOLLO.json", 19),
                        source(WORK / "analisi_benchmark_demo2_20260920/report_hpc/provenance/params_loaded.txt", 51),
                        source(WORK / "analisi_benchmark_demo2_20260920/report_hpc/provenance/automind_utils_analysis_utils.py", 116),
                        source(WORK / "analisi_benchmark_demo2_20260920/report_hpc/provenance/automind_analysis_spikes_summary.py", 456)],
        },
        "recording_statistics": rec["features"],
        "candidates": [{
            "id": int(best["candidate"]), "rank": int(best["fit_rank"]), "task": best["task"],
            "state": best["state"], "early_stopped": identity["early_stopped"],
            "duration_s": sim["duration_s"], "random_seed": identity["random_seed"],
            "batch_seed": identity["batch_seed"], "distance_4d": float(best["score_own"]),
            "statistics": sim["features"], "relative_difference_percent": relative(sim["features"], rec["features"]),
            "sources": [source(ranking, 2), source(task / "identity_report.json", 24),
                        source(code / "top10_driver.py", 143)],
        }],
        "raster": {
            "seed": RASTER_SEED,
            "rule": "uniform no replacement; sorted source IDs; all spikes from the chosen series in the displayed window",
            "rec_ids": rec_ids.tolist(), "sim_ids": sim_ids.tolist(),
            "meaning_of_ids": "0-based ID within the archived channel/unit order",
            "sources": [source(Path(__file__), 44), source(code / "spiq_io.py", 98)],
        },
        "sources": {
            "rec_t,rec_rate,rec_peaks": [source(rec_path, keys=["t", "rate", "burst_times"]), source(code / "author_measure.py", 28)],
            "sim_t,sim_rate,sim_peaks": [source(sim_path, keys=["t", "rate", "burst_times"]), source(code / "author_measure.py", 28)],
            "rec_spikes_t,rec_spikes_ch": [source(rec_raster), source(code / "confronto_semplici.py", 114)],
            "sim_spikes_t,sim_spikes_id": [source(sim_raster), source(code / "top10_driver.py", 127)],
            "recording_statistics": [source(target_stats, 3), source(code / "author_measure.py", 42)],
            "simulation_statistics": [source(native_stats, 3), source(code / "author_measure.py", 42)],
        },
    })


def export_benchmark():
    report = WORK / "analisi_benchmark_demo2_20260920/report_hpc"
    onset = WORK / "morfologia_onset_tesi/aries_175790"
    original = report / "target/reference_check.json"
    status = report / "candidates/001/status.json"
    run = read_json(report / "submission.json")
    benchmark = report / "provenance/benchmark_script.py"
    original_plot = report / "provenance/automind_utils_plot_utils.py"
    morph_events = WORK / "analisi_morfologia_20260921/report_morfologia/events.csv"
    diagnostic_code = morph_events.parent / "code/diagnostica_burst.py"
    reanalysis_code = onset.parent / "rianalisi_archivi_aries.py"
    rec = read_json(original)
    sim = read_json(status)
    stats_rec = dict(zip(FEATURES, rec["raw"]))
    stats_sim = dict(zip(FEATURES, sim["raw_features"]))
    rec_t, rec_rate, rec_peaks_alt = trace(
        onset / "tracce_figure.npz", "reference__t", "reference__rate", "reference__peaks")
    sim_t, sim_rate, sim_peaks = trace(onset / "benchmark__001.npz", peaks_key="peaks")
    assert_same_grid(rec_t, sim_t)
    rec_peaks_full = np.asarray(rec["burst_times_s"], dtype=float)
    rec_peaks = select_by_time(rec_peaks_full, rec_peaks_full)
    peaks_saved = np.asarray([
        float(r["peak_time_s"]) for r in read_rows(morph_events)
        if r["dataset"] == "candidate_001" and r["branch"] == "saved"
    ])
    np.testing.assert_array_equal(sim_peaks[1:], peaks_saved)
    intervals = np.diff(sim_peaks)
    np.testing.assert_allclose(
        [intervals.mean(), intervals.std() / intervals.mean()], sim["raw_features"][:2], rtol=0, atol=1e-14)
    assert len(sim_peaks) == sim["detected_peaks"]
    assert not np.array_equal(rec_peaks, rec_peaks_alt)
    write("riferimento_demo2", dict(
        rec_t=rec_t, rec_rate_rianalisi=rec_rate, rec_peaks=rec_peaks,
        rec_peaks_rianalisi=rec_peaks_alt,
        sim_t=sim_t, sim_rate_rianalisi=sim_rate, sim_peaks=sim_peaks,
    ), {
        "dataset": rec["recording_name"],
        "completeness": "partial",
        "registration": {
            "duration_s": rec["duration_s"], "inference_window_s": [0, rec["duration_s"]],
            "sampling_hz": rec["fs"], "source": source(original, 2),
        },
        "run": run,
        "selection": {
            "proposals": 4000, "simulated": 20, "complete_and_scored": 7,
            "criterion": "Demo 2 sum of four absolute differences in log10 space",
            "sources": [source(benchmark, 359), source(benchmark, 496),
                        source(report / "tables/ranking_complete_simulations.json", 3),
                        source(report / "REPORT.md", 22)],
        },
        "analysis": {
            "recording_configured_window_s": [5.1, None],
            "simulation_configured_window_s": [0.1, None],
            "statistic_durations_s": {"recording": rec["duration_s"], "simulation": sim["actual_sim_time_s"]},
            "note": "Configured analysis_window applies to single-unit summaries. Rates are constructed from time zero.",
            "sources": [source(report / "provenance/params_loaded.txt", 51), source(benchmark, 392),
                        source(report / "provenance/automind_utils_analysis_utils.py", 106)],
        },
        "recording_statistics": stats_rec,
        "candidates": [{
            "id": 1, "rank": 1, "duration_s": sim["actual_sim_time_s"], "random_seed": sim["random_seed"],
            "batch_seed": read_json(report / "run_status.json")["batch_seed"],
            "state": sim["state"], "early_stopped": sim["early_stopped"],
            "distance_4d": sim["distance_demo_log_l1"], "statistics": stats_sim,
            "relative_difference_percent": relative(stats_sim, stats_rec),
            "sources": [source(status, 2), source(benchmark, 384), source(benchmark, 441)],
        }],
        "missing": dict.fromkeys(("rec_rate", "sim_rate", "rec_spikes_t", "rec_spikes_ch",
                                  "sim_spikes_t", "sim_spikes_id"), UNAVAILABLE),
        "raster": {
            "original_policy": {"recording_spike_stride": 50, "simulation_spike_stride": 200,
                                "simulation_includes_inhibitory_units": True, "sampling_seed": None},
            "sources": [source(benchmark, 257), source(original_plot, 285)],
        },
        "archived_files_to_retrieve": {
            "recording_spikes": f'{run["run_dir"]}/target/spikes_seconds.pickle',
            "recording_analysis": f'{run["run_dir"]}/target/analysis.pickle',
            "simulation_spikes": f'{run["run_dir"]}/candidates/001/simulation_raw.pickle',
            "simulation_analysis": f'{run["run_dir"]}/candidates/001/analysis.pickle',
            "sha256": source(diagnostic_code.parent.parent / "input_sha256.json", 4),
        },
        "sources": {
            "run": source(report / "submission.json", 2),
            "rec_peaks": [source(original, 30), source(benchmark, 335)],
            "sim_peaks": [source(onset / "benchmark__001.npz", keys=["peaks"]), source(morph_events, 16),
                          source(diagnostic_code, 274), source(benchmark, 444)],
            "rec_t,rec_rate_rianalisi,rec_peaks_rianalisi": [
                source(onset / "tracce_figure.npz", keys=["reference__t", "reference__rate", "reference__peaks"]),
                source(onset / "fonti_aries.json", 2), source(reanalysis_code, 170),
                source(ROOT / "project/nsf_ricostruzione_v1/target_recompute.py", 215)],
            "sim_t,sim_rate_rianalisi": [source(onset / "benchmark__001.npz", keys=["t", "rate"]),
                                       source(reanalysis_code, 78)],
            "recording_statistics": [source(original, 12), source(benchmark, 335)],
            "simulation_statistics": [source(status, 21), source(benchmark, 444)],
        },
    })


def export_utsa():
    baseline = THESIS / "demo2/Immagini_sara_latest120DIV picrovsbaselin/baseline"
    top_path = baseline / "Top_10_Parametri_Migliori.csv"
    full_path = baseline / "parametri_generati_IA.csv"
    ranking = read_rows(top_path, ";")
    draws = read_rows(full_path, ";")
    legacy = WORK / "handoff_automind/context/demo2_fornito.py"
    thesis_provenance = WORK / "tesi_methods_automind_iniziale/initial_automind.tex"
    inventory = THESIS.parent / "notte taranta/inventario_file_utsa.txt"
    ids = [int(row["Nome_Simulazione"].split("#")[-1]) for row in ranking[:2]]
    theta_names = [name for name in draws[0] if name.startswith("params_")]
    assert len(theta_names) == 28 and len(draws) == 20 and ids == [5, 4]
    assert {row["inference.type"] for row in draws} == {"demo_NPE_samples_prune_200"}
    candidates = []
    for line, (ident, row) in enumerate(zip(ids, ranking[:2]), 2):
        full = draws[ident - 1]
        np.testing.assert_allclose([float(full[key]) for key in theta_names],
                                   [float(row[key].replace(",", ".")) for key in theta_names],
                                   rtol=0, atol=5.01e-7)
        rank = int(row["Rango"])
        candidates.append({
            "id": ident, "rank": rank, "random_seed": int(row["params_settings.random_seed"]),
            "batch_seed": int(row["params_settings.batch_seed"]), "state": UNAVAILABLE,
            "duration_s": UNAVAILABLE, "statistics": dict.fromkeys(FEATURES, UNAVAILABLE),
            "relative_difference_percent": dict.fromkeys(FEATURES, UNAVAILABLE),
            "full_precision_theta": {key: float(full[key]) for key in theta_names},
            "posterior_log_probability": float(full["infer.log_prob"].replace(",", ".")),
            "figure": str(baseline / f"confronto_finale_rango_{rank}.png"),
            "sources": [source(top_path, line), source(full_path, ident + 1), source(legacy, 372)],
        })
    arrays = {
        "candidate_id": np.asarray(ids, dtype=np.int64),
        "candidate_rank": np.asarray([r["rank"] for r in candidates], dtype=np.int64),
        "candidate_random_seed": np.asarray([r["random_seed"] for r in candidates], dtype=np.int64),
        "candidate_batch_seed": np.asarray([r["batch_seed"] for r in candidates], dtype=np.int64),
        "theta_names": np.asarray(theta_names),
        "theta": np.asarray([[r["full_precision_theta"][key] for key in theta_names] for r in candidates]),
    }
    write("utsa_baseline", arrays, {
        "dataset": "UTSA baseline 120 DIV — historical gallery",
        "completeness": "provenance_and_parameters_only",
        "registration": {
            "file": UNAVAILABLE, "duration_s": UNAVAILABLE, "inference_window_s": UNAVAILABLE,
            "historical_input_path_without_identity_guarantee": "/scratch1/fmanisi/automind_sara_test/input_corrente_automind.npz",
            "notes": "The same input path was overwritten across historical runs. The inventory lists multiple baseline recordings at DIV120.",
            "sources": [source(legacy, 40), source(WORK / "handoff_automind/PROMPT_CONTINUITA_AUTOMIND.md", 109),
                        source(inventory, 14), source(inventory, 21), source(inventory, 22)],
        },
        "run": {"job_id": UNAVAILABLE, "exact_run_dir": UNAVAILABLE,
                "local_gallery": str(baseline), "script_snapshot": source(legacy, 14),
                "gallery_provenance": source(thesis_provenance, 3)},
        "selection": {
            "selected_for_simulation": len(draws), "gallery_count": len(ranking),
            "proposals_under_archived_recipe": 4000, "raw_proposals_logged": UNAVAILABLE,
            "proposal_source": "official checkpoint; all 20 exported draws are marked demo_NPE_samples_prune_200",
            "ranking_under_archived_recipe": "sum(abs(log10(sim[i]) - xo[i])) over the four features, after simulation",
            "ranking_scores_from_historical_run": UNAVAILABLE,
            "sources": [source(full_path, 2), source(legacy, 145), source(legacy, 275),
                        source(legacy, 286), source(legacy, 370)],
        },
        "analysis": {
            "executed_configured_window_s": UNAVAILABLE,
            "simulation_window_in_archived_script_s": [0.1, None],
            "sources": [source(legacy, 63), source(legacy, 235)],
        },
        "candidates": candidates,
        "recording_statistics": dict.fromkeys(FEATURES, UNAVAILABLE),
        "missing": dict.fromkeys(("rec_t", "rec_rate", "rec_peaks", "rec_spikes_t", "rec_spikes_ch",
                                  "sim_t", "sim_rate", "sim_peaks", "sim_spikes_t", "sim_spikes_id",
                                  "second_candidate_traces_and_spikes"), UNAVAILABLE),
        "recovery": "Identify the old run in its logs, using the printed recording name and the exact CSV. "
                    "Look for the contemporaneous input NPZ and saved simulator outputs before considering a replay. "
                    "The archived legacy script stores PNG/CSV and holds simulation results in memory.",
    })


if __name__ == "__main__":
    export_i23252()
    export_benchmark()
    export_utsa()

