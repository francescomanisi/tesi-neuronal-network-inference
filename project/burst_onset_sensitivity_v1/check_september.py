"""Audit the original September epoch files and preserve their denominators."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from onset_analysis import estimate_onset, load_smoothed
from run_audit import clean


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workspace", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    output_root = (args.workspace / "outputs").resolve()
    sources = [output_root / ("analisi_" + kind + "_20260921") for kind in ("mirata", "rianalisi")]
    out = args.out.resolve()
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in sources):
        cli.error("output must be disjoint from source files")
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for source in sources:
        for path in sorted(source.rglob("epochs.npz")):
            with np.load(path, allow_pickle=False) as z:
                epochs, grid, accepted = z["raw_epochs"], z["time_relative_s"], z["accepted_indices"]
            reference = "target" in path.relative_to(source).parts
            event_path = path.with_name("events.json")
            events = json.loads(event_path.read_text(encoding="utf-8"))
            events = {r["saved_epoch_index"]: r for r in events if "saved_epoch_index" in r}
            if set(events) != set(range(len(epochs))):
                raise ValueError("saved epoch index mismatch: " + str(path))
            selected = set(accepted)
            bmask = (grid >= -1) & (grid <= -.5)
            for idx, epoch in enumerate(epochs):
                peak = float(epoch[np.argmin(abs(grid))])
                baseline_mean, baseline_median = float(np.mean(epoch[bmask])), float(np.median(epoch[bmask]))
                historical = events[idx]["baseline_rate"]
                if not np.isclose(baseline_median, historical, rtol=1e-11, atol=1e-11):
                    raise ValueError("stored baseline does not match median: " + str(path))
                estimated, reason = estimate_onset(grid, epoch, load_smoothed(epoch), 0.0, -np.inf, -1.0)
                records.append({"dataset": source.name, "role": "reference" if reference else "simulation",
                                "phase": "target" if reference else path.parent.parent.name, "file": str(path),
                                "epoch_index": idx, "peak_time_s": events[idx]["peak_time_s"],
                                "epoch_sha256": hashlib.sha256(epoch.tobytes()).hexdigest(),
                                "accepted": idx in selected, "peak_rate": peak,
                                "mean_baseline": baseline_mean, "median_baseline": baseline_median,
                                "mean_fraction": baseline_mean / peak if peak > 0 else None,
                                "median_fraction": baseline_median / peak if peak > 0 else None,
                                "rise_measured_original": events[idx].get("rise_10_90_s") is not None,
                                "clipped_lookup_delay_s": estimated["delay_s"] if estimated else None,
                                "clipped_lookup_reason": reason})
    fields = list(records[0])
    with (out / "september_epochs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    def counts(rows):
        result = {"epoch_count": len(rows), "simulations_with_epochs": len({r["file"] for r in rows})}
        for stat in ("mean", "median"):
            key = stat + "_fraction"
            with_peak = [r for r in rows if r[key] is not None]
            high = [r for r in with_peak if r[key] > .2]
            den = Counter(r["file"] for r in with_peak)
            numerator = Counter(r["file"] for r in high)
            result[stat] = {"n": len(with_peak), "baseline_over_20pct": len(high),
                            "fraction": len(high) / len(with_peak) if with_peak else None,
                            "strict_majority_simulations": sum(2 * numerator[p] > den[p] for p in den),
                            "exactly_half_simulations": sum(2 * numerator[p] == den[p] for p in den)}
        d = [r["clipped_lookup_delay_s"] for r in rows if r["clipped_lookup_delay_s"] is not None]
        result["left_censored_lookup"] = {"n": len(d), "unresolved": len(rows) - len(d),
                                         "delay_s_q25_q50_q75_q90": np.quantile(d, [.25, .5, .75, .9]).tolist() if d else None}
        return result

    simulated = [r for r in records if r["role"] == "simulation"]
    reference = [r for r in records if r["role"] == "reference"]
    data = {"note": "Lookup in cropped epochs cannot diagnose earlier onsets or replace the continuous trace.",
            "all_saved_simulation_epochs": counts(simulated),
            "only_qc_accepted_simulation_epochs": counts([r for r in simulated if r["accepted"]]),
            "by_dataset": {p.name: counts([r for r in simulated if p.name == r["dataset"]]) for p in sources},
            "reference_copies": {p: counts([r for r in reference if r["file"] == p])
                                 for p in sorted({r["file"] for r in reference})},
            "distinct_simulation_epoch_arrays": len({r["epoch_sha256"] for r in simulated}),
            "distinct_reference_epoch_arrays": len({r["epoch_sha256"] for r in reference})}
    (out / "september_summary.json").write_text(json.dumps(clean(data), indent=2) + "\n", encoding="utf-8")
    print(out / "september_summary.json")


if __name__ == "__main__":
    main()
