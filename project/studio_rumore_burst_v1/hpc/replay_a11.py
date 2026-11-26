"""HPC-only replay of the pinned A11 raw simulation.

This script never falls back to synthetic data.  It checks the pinned SHA-256,
the raw simulator tuple, the 200 exciratory units, and the duration before
computing the same local evidence used by the local study.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
import traceback

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import rumore_core as core


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def fail(out, status, detail):
    payload = {"status": status, "detail": detail, "synthetic_substitution": False}
    out.mkdir(parents=True, exist_ok=True)
    (out / "A11_REPLAY.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    return 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--thresholds", required=True)
    arguments = parser.parse_args()
    raw = Path(arguments.raw)
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((PROJECT / "config.json").read_text("utf-8"))
    expected = config["hpc"]["a11_raw_sha256"]
    thresholds_path = Path(arguments.thresholds)
    if not thresholds_path.is_file():
        return fail(out, "thresholds_missing", str(thresholds_path))
    try:
        thresholds = json.loads(thresholds_path.read_text("utf-8"))
        if thresholds.get("config_sha256") != digest(PROJECT / "config.json"):
            return fail(out, "thresholds_config_mismatch", str(thresholds_path))
        cutoff_baseline = float(thresholds["poisson_baseline"])
        cutoff_broad = float(thresholds["poisson_broad"])
        cutoff_variance = float(thresholds["variance_hac"])
    except Exception as exc:
        return fail(out, "thresholds_invalid", repr(exc))
    if not raw.is_file():
        return fail(out, "missing_raw", str(raw))
    actual = digest(raw)
    if actual != expected:
        return fail(
            out,
            "hash_mismatch",
            {"path": str(raw), "expected": expected, "actual": actual},
        )
    try:
        with raw.open("rb") as handle:
            raw_payload = pickle.load(handle)
        if not isinstance(raw_payload, (tuple, list)) or len(raw_payload) != 3:
            return fail(out, "unexpected_raw_tuple", "expected (params, spikes, extra)")
        params, spikes, _ = raw_payload
        duration = float(params["params_settings"]["sim_time"])
        if not np.isclose(duration, config["hpc"]["expected_duration_s"], atol=1e-7):
            return fail(out, "duration_mismatch", duration)
        if not isinstance(spikes, dict):
            return fail(out, "spikes_not_dict", type(spikes).__name__)
        population = config["hpc"]["population"]
        if population not in spikes or len(spikes[population]) != 200:
            return fail(
                out,
                "exc_population_mismatch",
                {
                    "available": sorted(spikes),
                    "expected": population,
                    "units": len(spikes.get(population, {})),
                },
            )
        trains = [
            np.sort(np.asarray(train, dtype=float))
            for train in spikes[population].values()
        ]
        n_spikes = int(sum(train.size for train in trains))
        source_duration = float(config["hpc"]["expected_duration_s"])
        full_counts = core.bin_spike_times(
            trains, source_duration, config["dt_s"]
        ).astype(float)
        crop_start_s, crop_stop_s = [
            float(value) for value in config["hpc"]["analysis_crop_s"]
        ]
        target_start_s, target_stop_s = [
            float(value) for value in config["hpc"]["target_zoom_s"]
        ]
        crop_start_bin = int(round(crop_start_s / config["dt_s"]))
        crop_stop_bin = int(round(crop_stop_s / config["dt_s"]))
        counts = full_counts[crop_start_bin:crop_stop_bin]
        n_bins = int(round((crop_stop_s - crop_start_s) / config["dt_s"]))
        if counts.size != n_bins:
            return fail(
                out,
                "crop_mismatch",
                {"expected_bins": n_bins, "actual_bins": counts.size},
            )
        poisson = core.scan_poisson(
            counts[None, :],
            widths_s=config["widths_s"],
            dt_s=config["dt_s"],
            flank_s=config["flank_s"],
            guard_s=config["guard_s"],
            profile=True,
        )
        variance = core.scan_variance(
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
        payload = {
            "status": "running",
            "synthetic_substitution": False,
            "raw_path": str(raw),
            "raw_sha256": actual,
            "population": population,
            "units": len(trains),
            "n_spikes": n_spikes,
            "source_duration_s": duration,
            "analysis_crop_s": [crop_start_s, crop_stop_s],
            "target_zoom_s": [target_start_s, target_stop_s],
            "scan_time_offset_s": crop_start_s,
            "full_source_bins": int(full_counts.size),
            "max_poisson": float(poisson["best_score"][0]),
            "best_poisson_local": poisson["best_scores"][0],
            "max_variance": float(variance["best_score"][0]),
            "best_variance_local": variance["best_scores"][0],
            "denoise": {
                "min": float(denoised.min()),
                "max": float(denoised.max()),
                "negative_fraction": float(np.mean(denoised < 0.0)),
            },
        }
        best_p = dict(poisson["best_scores"][0])
        best_v = dict(variance["best_scores"][0])
        best_p["source_start_s"] = best_p["start_s"] + crop_start_s
        best_p["source_end_s"] = best_p["end_s"] + crop_start_s
        best_v["source_start_s"] = best_v["start_s"] + crop_start_s
        best_v["source_end_s"] = best_v["end_s"] + crop_start_s
        payload["best_poisson"] = best_p
        payload["best_variance"] = best_v
        payload["target_window_contains_best_poisson"] = (
            target_start_s <= best_p["source_start_s"] < target_stop_s
            or target_start_s < best_p["source_end_s"] <= target_stop_s
        )
        try:
            import rumore_plot as plots

            plots.hpc_crop_panel(
                out / "A11_reale.png",
                "A11 reale: osservazione nativa eccitatoria",
                counts,
                moving,
                denoised,
                poisson["profile"],
                variance["profile"],
                poisson_baseline_cutoff=cutoff_baseline,
                poisson_broad_cutoff=cutoff_broad,
                variance_cutoff=cutoff_variance,
                best_poisson=poisson["best_scores"][0],
                best_variance=variance["best_scores"][0],
                crop_start_s=crop_start_s,
                target_zoom_s=(target_start_s, target_stop_s),
                dt=config["dt_s"],
            )
        except Exception as exc:
            payload["status"] = "partial"
            payload["figure_error"] = repr(exc)
            (out / "A11_REPLAY.json").write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
            print(json.dumps(payload, indent=2))
            return 1
        payload["status"] = "complete"
        payload["figure"] = "A11_reale.png"
        (out / "A11_REPLAY.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(payload, indent=2))
        return 0
    except Exception:
        detail = traceback.format_exc()
        return fail(out, "exception", detail)


if __name__ == "__main__":
    raise SystemExit(main())
