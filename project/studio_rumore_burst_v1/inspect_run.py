"""Read-only compact inspection of the completed run."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
payload = json.loads(
    (ROOT / "outputs" / "studio_rumore_burst_v1" / "RESULTS.json").read_text("utf-8")
)
print("elapsed_s", payload["elapsed_s"])
for method, row in payload["calibration"].items():
    print("CAL", method, row["n"], row["cutoff"])
print("\nNULL")
for row in payload["tests"]["null"]:
    print(
        row["method"],
        row["family"],
        row["flags"],
        "/",
        row["n"],
        "wilson",
        [round(value, 4) for value in row["wilson95"]],
    )
print("\nPOSITIVE")
for row in payload["tests"]["positive"]:
    print(
        row["method"],
        row["family"],
        row["flags"],
        "/",
        row["n"],
        "known",
        row["known_pass"],
        "/",
        row["known_total"],
    )
print("\nKNOWN")
for row in payload["known_cases"]:
    print(
        row["case"],
        "P",
        round(row["max_poisson"], 3),
        "base",
        row["poisson_baseline_flag"],
        "broad",
        row["poisson_broad_flag"],
        "V",
        round(row["max_variance"], 3),
        row["variance_flag"],
    )
print("\nREAL")
for row in payload["real"]:
    print(
        row["target"],
        row["n_spikes"],
        "P",
        round(row["max_poisson"], 3),
        "base",
        row["poisson_baseline_flag"],
        "broad",
        row["poisson_broad_flag"],
        "V",
        round(row["max_variance"], 3),
        row["variance_flag"],
        row["best_poisson"],
    )
print("\nDENOISE")
for scenario, value in payload["denoise"]["scenarios"].items():
    print(scenario)
    for method, metrics in value["metrics"].items():
        print(
            " ",
            method,
            {key: round(metrics[key]["mean"], 4) if metrics[key]["mean"] is not None else None
             for key in ("rmse", "bias", "peak_ratio", "integrated_excess_ratio", "duration_error_s", "leading_edge_shift_s")},
        )
print("\nSUBTRACTION", payload["subtraction"])
