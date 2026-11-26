"""Compare locally measurable reference features without extending saved epochs."""
import argparse
import json
from pathlib import Path

import numpy as np

from onset_analysis import GRID, corrected_epoch, estimate_onset, finite, load_smoothed, qc
from run_audit import clean

METRICS = ("baseline_rate", "amplitude_above_baseline", "rise_10_90_s", "decay_90_10_s",
           "late_area_fraction", "occupancy80_first_second")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as archive:
        times = archive["time_relative_s"]
        epochs = archive["raw_epochs"][archive["accepted_indices"]]
    details, old_profiles, quiet_profiles = [], [], []
    for epoch in epochs:
        original, old_profile = qc.epoch_metrics(epoch)
        estimate, reason = estimate_onset(times, epoch, load_smoothed(epoch), 0., -np.inf, times[0])
        if estimate is None:
            raise ValueError(reason)
        peak = float(epoch[np.argmin(abs(times))])
        quiet, quiet_profile, error = corrected_epoch(epoch, 0., peak, estimate)
        if quiet is None:
            raise ValueError(error)
        onset = estimate["onset_s"]
        shifted = np.interp(GRID + onset, times, epoch, left=np.nan, right=np.nan)
        # Only the unsupported pre-onset tail is missing. Post-onset windows
        # must be fully observed and crossing results must be finite.
        if not np.isfinite(shifted[GRID >= 0]).all():
            raise ValueError("unobserved post-onset samples")
        early, _, error = corrected_epoch(shifted, -onset, peak, estimate)
        if early is None:
            raise ValueError(error)
        result = {"peak_to_onset_s": -onset,
                  "full_onset_epoch_available": bool(np.isfinite(shifted).all())}
        for mode, metrics in zip(("historical", "peak_quiet", "onset_measurable_features"),
                                 (original, quiet, early)):
            result[mode] = {k: metrics[k] if finite(metrics.get(k)) else None for k in METRICS}
        details.append(result)
        old_profiles.append(old_profile)
        quiet_profiles.append(quiet_profile)

    def medians(mode):
        result = {}
        for key in METRICS:
            x = [r[mode][key] for r in details if finite(r[mode][key])]
            result[key] = {"median": float(np.median(x)) if x else None, "n": len(x)}
        return result

    data = {"input": str(args.input.resolve()), "epochs": len(details),
            "full_onset_epochs_available": sum(r["full_onset_epoch_available"] for r in details),
            "note": "No value extrapolated. Only complete post-onset metrics and observed crossings reported. Full onset profiles, S and spectral features require continuous rate.",
            "onset_to_peak_s_min_median_max": np.quantile([r["peak_to_onset_s"] for r in details], [0,.5,1]).tolist(),
            "historical": medians("historical"),
            "peak_quiet": medians("peak_quiet"),
            "onset_measurable_features": medians("onset_measurable_features"),
            "RMSE_between_peak_aligned_median_profiles": float(np.sqrt(np.mean(
                (np.median(old_profiles, axis=0) - np.median(quiet_profiles, axis=0))**2))),
            "event_details": details}
    content = json.dumps(clean(data), indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(content + "\n")


if __name__ == "__main__":
    main()
