"""Read existing run directories; write a new audit directory and nothing else."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from onset_analysis import MODES, analyze, finite, shape_distance, temporal_distance

HISTORY = {
    "round_mirato": ("round_mirato/20261002T154651Z_round_mirato1", 2000),
    "multiseed": ("verifica_multiseed/20261003T172326Z_multiseed", 33),
    "round_locale": ("round_locale_0018/20261004T180436Z_locale0018", 187),
    "adattamento": ("verifica_adattamento/20261006T140039Z_adattamento", 133),
}
PPC = ("posterior_4plus3/20261005T172313Z_jYQWdu", 96)
NSF = Path("nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o")
REFERENCE = NSF / "target"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return clean(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write_json(path, data):
    path.write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def collect_tasks(label, root):
    def from_file(filename, key=None):
        path = root / filename
        if not path.is_file():
            return []
        value = read_json(path)
        return value[key] if key is not None else value

    if label in ("round_mirato", "multiseed"):
        return [(x, root / "tasks", None) for x in from_file("plan.json", "tasks")]
    if label in ("round_locale", "adattamento"):
        return ([(x, root / "tasks", "screening") for x in from_file("plan.json", "screening_tasks")]
                + [(x, root / "tasks", "validation") for x in from_file("validation_plan.json", "tasks")])
    if label == "ppc_4plus3":
        return [(x, root / "ppc", None) for x in from_file("ppc_plan.json")]
    # Explicit extra compatible run. Include task metadata even when trace
    # retention failed. Additional datasets never enter the historical total.
    result = []
    seen = set()
    for directory in (root / "tasks", root / "ppc", root / "ppc" / "candidates", root / "candidates", root):
        if directory.is_dir():
            for folder in sorted(directory.iterdir()):
                if folder.resolve() not in seen and folder.is_dir() and any(
                    (folder / n).is_file() for n in ("analysis.json", "rate_trace.npz", "status.json")
                ):
                    result.append(({"task": folder.name}, directory, None))
                    seen.add(folder.resolve())
    return result


def excluded_replay(label, task, stage):
    return ((label == "multiseed" and task.get("label") != "new")
            or (label == "adattamento" and stage == "screening" and task.get("config_id") == "center_0018"))


def archived_scores(label, root):
    if label == "round_mirato":
        original = {r["task"]: r for r in read_csv(root / "per_task_new_features.csv")}
        return {r["task"]: {**original.get(r["task"], {}), **r} for r in read_csv(root / "shape_ranking.csv")}
    paths = {"multiseed": ["per_task_multiseed.csv"],
             "round_locale": ["per_task_screening.csv", "per_task_validation.csv"],
             "adattamento": ["per_task_screening.csv", "per_task_validation.csv"]}
    return {r["task"]: r for name in paths.get(label, []) for r in read_csv(root / name)}


def as_number(value):
    try:
        x = float(value)
    except (ValueError, TypeError):
        return None
    return x if np.isfinite(x) else None


def trace(path, target=False):
    with np.load(path, allow_pickle=False) as archive:
        t, rate, peaks = (np.asarray(archive[k], dtype=float) for k in ("t", "rate", "burst_times"))
    if target and not len(peaks):
        raise ValueError("reference contains no saved peaks")
    return t, rate, peaks


def diagnosis(events):
    eligible = [e for e in events if e["legacy_window_available"]]
    ratios = [e["historical_baseline_over_peak"] for e in eligible if finite(e["historical_baseline_over_peak"])]
    categories = Counter(e["baseline_relative_to_onset"] or "unresolved" for e in eligible)
    delays = [e["delay_s"] for e in eligible if e["baseline_relative_to_onset"] is not None]
    quantiles = np.quantile(delays, [.25, .5, .75, .9]).tolist() if delays else None
    known = len(delays)
    return {"detected_peaks": len(events), "window_available": len(eligible), "onset_resolved": known,
            "baseline_full": categories["full"], "baseline_partial": categories["partial"],
            "baseline_outside": categories["outside"], "baseline_onset_unresolved": categories["unresolved"],
            "fraction_any_overlap_of_resolved": (categories["full"] + categories["partial"]) / known if known else None,
            "delay_s_q25_q50_q75_q90": quantiles, "baseline_over_peak_n": len(ratios),
            "baseline_over_20pct": sum(r > .2 for r in ratios)}


def counts(rows, mode):
    complete = [r for r in rows if finite(r.get("T")) and finite(r[mode].get("S"))]
    return {"n": len(complete), "T_lt_1": sum(r["T"] < 1 for r in complete),
            "S_lt_1": sum(r[mode]["S"] < 1 for r in complete),
            "both_lt_1": sum(r["T"] < 1 and r[mode]["S"] < 1 for r in complete)}


def comparison(rows):
    complete = {mode: counts(rows, mode) for mode in MODES}
    for mode in MODES[1:]:
        paired = [r for r in rows if finite(r["historical"].get("S")) and finite(r[mode].get("S"))]
        complete["paired_" + mode] = {"historical": counts(paired, "historical"), mode: counts(paired, mode)}
    return complete


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="new directory outside every source run")
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--override", action="append", default=[], metavar="DATASET=PATH")
    ap.add_argument("--extra", action="append", default=[], metavar="DATASET=PATH")
    ap.add_argument("--inventory-only", action="store_true")
    args = ap.parse_args()
    base, out = args.base.resolve(), args.out.resolve()
    reference = (args.reference or base / REFERENCE).resolve()
    config = {k: (base / path, n) for k, (path, n) in {
        **HISTORY, "ppc_4plus3": PPC, "ppc_nsf": (NSF / "ppc", None),
        "esplorazione_morfologia": (NSF / "esplorazione_morfologia_v1", None),
    }.items()}
    for item in args.override:
        k, v = item.split("=", 1)
        if k not in config:
            ap.error("unknown override " + k)
        config[k] = (Path(v), config[k][1])
    for item in args.extra:
        k, v = item.split("=", 1)
        if k in config or not k or k == "reference":
            ap.error("extra label collides with existing label")
        config[k] = (Path(v), None)
    sources = [reference] + [p.resolve() for p,n in config.values()]
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in sources):
        ap.error("output must be disjoint from all source runs")
    out.mkdir(parents=True, exist_ok=False)
    datasets, inventory = {}, {}
    for label, (root, planned) in config.items():
        root = root.resolve()
        tasks = collect_tasks(label, root)
        kept = [(t, d, s) for t, d, s in tasks if not excluded_replay(label, t, s)]
        inventory[label] = {"source": str(root), "planned": planned, "manifest_tasks": len(tasks),
                            "replays_excluded": len(tasks) - len(kept),
                            "eligible_tasks": len(kept),
                            "files_present": sum((d / t["task"] / "rate_trace.npz").is_file() for t,d,s in kept)}
        datasets[label] = (root, kept)
    inventory["reference"] = {"source": str(reference), "files_present": int((reference / "reference_trace.npz").is_file())}
    write_json(out / "inventory.json", inventory)
    if args.inventory_only or not inventory["reference"]["files_present"]:
        print("Inventory:", out / "inventory.json", flush=True)
        if not args.inventory_only:
            print("Missing historical reference_trace.npz", flush=True)
            return 2
        return 0
    ref, ref_profiles, ref_events, extra = analyze(*trace(reference / "reference_trace.npz", target=True), "reference")
    target = read_json(reference / "target.json")["target"]
    write_json(out / "reference.json", {"source": str(reference), "source_temporal": target, **extra,
                                         "diagnosis": diagnosis(ref_events), "branches": ref})
    np.savez_compressed(out / "reference_profiles.npz",
                        **{mode: p for mode,p in ref_profiles.items() if p is not None})
    results, historical_rows, audit_archived = {}, [], []
    with (out / "epochs.jsonl").open("w", encoding="utf-8") as epoch_file, (out / "tasks.jsonl").open("w", encoding="utf-8") as task_file:
        def emit(file, data):
            file.write(json.dumps(clean(data), allow_nan=False) + "\n")
        for event in ref_events:
            emit(epoch_file, {"dataset": "reference", **event})
        for label, (root, tasks) in datasets.items():
            old_scores = archived_scores(label, root)
            all_events, rows, failures = [], [], Counter()
            for task, parent, stage in tasks:
                name = task["task"]
                folder = (parent / name).resolve()
                if not folder.is_relative_to(parent.resolve()):
                    raise ValueError("task path outside source directory")
                source = folder / "rate_trace.npz"
                recorded = old_scores.get(name, {})
                arch_t = as_number(recorded.get("temporal_max"))
                if arch_t is None and recorded:
                    arch_t = temporal_distance({k: recorded.get("official_" + k) for k in target}, target)
                archived = {"T": arch_t, "S": as_number(recorded.get("shape_distance"))}
                if label in HISTORY:
                    audit_archived.append({"T": archived["T"], "historical": {"S": archived["S"]}})
                try:
                    summary, profiles, events, details = analyze(*trace(source), name)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    reason = "missing_trace" if not source.is_file() else "invalid_trace"
                    failures[reason] += 1
                    emit(task_file, {"dataset": label, "task": name, "source": str(source), "state": reason,
                                     "reason": str(exc), "archived_scores": archived})
                    continue
                all_events.extend(events)
                for epoch in events:
                    emit(epoch_file, {"dataset": label, "task": name, **epoch})
                analysis_file = folder / "analysis.json"
                try:
                    a = read_json(analysis_file) if analysis_file.is_file() else {}
                except (OSError, ValueError) as exc:
                    failures["invalid_analysis_json"] += 1
                    details["analysis_json_error"] = str(exc)
                    a = {}
                calculated_t = temporal_distance(a.get("features", {}), target)
                t_score = archived["T"] if finite(archived["T"]) else calculated_t
                row = {"dataset": label, "task": name, "source": str(source), "stage": stage,
                       "T": t_score, "T_recomputed": calculated_t, "archived_scores": archived,
                       "diagnosis": diagnosis(events), **details}
                for mode in MODES:
                    branch = summary[mode]
                    branch["S"] = shape_distance(branch["flat"], ref[mode]["flat"])
                    p, q = profiles[mode], ref_profiles[mode]
                    branch["profile_rmse"] = float(np.sqrt(np.mean((p - q)**2))) if (
                        p is not None and q is not None and branch["epochs_used"] >= 3 and ref[mode]["epochs_used"] >= 3) else None
                    row[mode] = branch
                rows.append(row)
                emit(task_file, row)
            if label in HISTORY:
                historical_rows.extend(rows)
            results[label] = {"readable_traces": len(rows), "trace_failures": dict(failures),
                              "diagnosis": diagnosis(all_events), "comparison": comparison(rows)}
            print(label, len(rows), "readable traces", flush=True)
    # Compare only the original jointly evaluable cohort for the headline
    # sensitivity. A task can also be newly evaluable; show that separately.
    original = [r for r in historical_rows if finite(r["archived_scores"]["T"]) and finite(r["archived_scores"]["S"])]
    archived_summary = counts(audit_archived, "historical")
    historic_reproduction = sum(finite(r["historical"]["S"]) and
                               abs(r["historical"]["S"] - r["archived_scores"]["S"]) <= 1e-8 for r in original)
    write_json(out / "summary.json", {"datasets": results, "historical_all_readable": comparison(historical_rows),
                                      "archived_cohort": archived_summary,
                                      "documented_archived_cohort": {"n": 1771, "T_lt_1": 5, "S_lt_1": 0, "both_lt_1": 0},
                                      "archived_cohort_matches_documented": archived_summary == {
                                          "n": 1771, "T_lt_1": 5, "S_lt_1": 0, "both_lt_1": 0},
                                      "archived_cohort_readable_traces": len(original),
                                      "archived_S_reproduced_on_readable_traces": historic_reproduction,
                                      "archived_cohort_sensitivity": comparison(original)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
