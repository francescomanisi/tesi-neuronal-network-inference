"""Orchestrate the v4.2 recovery pilot with per-case processes and resumability."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import html
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
NAME = PROJECT.name
for path in (PROJECT / "src", PROJECT / "frozen", PROJECT / "hpc"):
    sys.path.insert(0, str(path))


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except Exception:
        return default


def write_json(path, value):
    def safe(item):
        if isinstance(item, dict):
            return {str(k): safe(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(v) for v in item]
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        return item
    Path(path).write_text(json.dumps(safe(value), indent=2, ensure_ascii=True,
                                     allow_nan=False) + "\n", encoding="utf-8")


def make_tasks():
    fresh = read_json(PROJECT / "data/FRESH_COHORT.json")
    development = read_json(PROJECT / "data/development_manifest.json")
    config = read_json(PROJECT / "config/CONFIG.json")
    tasks = []
    for row in fresh["cases"]:
        tasks.append(dict(
            id=row["id"], kind="fresh", family=row["family"],
            group=row["group"], replicate=row["replicate"],
            fixture=row["fixture"], truth_hash=row["truth_hash"],
            fixture_sha256=row["fixture_sha256"]))
    for row in development["cases"]:
        tasks.append(dict(
            id="DEV_" + row["id"], kind="development",
            family=row["family"], group=row["group"],
            replicate=row["replicate"],
            fixture="data/development_cases/%s.npz" % row["id"],
            truth_hash=row["truth_hash"]))
    legacy = config["legacy"]
    cached = {
        "LEGACY_NULL_tonic": read_json(PROJECT / "data/legacy/NULL_tonic.json"),
        "LEGACY_NULL_single": read_json(
            PROJECT / "data/legacy/NULL_single_channel.json"),
        "LEGACY_A13": read_json(PROJECT / "data/legacy/A13.json"),
    }

    def cached_frames(payload):
        full = payload.get("full_recording_frames", {})
        frames = payload.get("frames", {})
        v42 = full.get("v42", frames.get("v42", {}))
        official = full.get("official", full.get(
            "official80", frames.get("official80", {})))
        hybrid = frames.get("hybrid_drop80", {})
        return dict(
            v42_n_peaks=v42.get("n_peaks"),
            v42_peaks_s=v42.get("peaks_s", []),
            official_n_peaks=official.get("n_peaks"),
            official_peaks_s=official.get("peaks_s", []),
            hybrid_n_peaks=hybrid.get("n_peaks"),
            hybrid_peaks_s=hybrid.get("peaks_s", []))

    null_frames = cached_frames(cached["LEGACY_NULL_tonic"])
    single_frames = cached_frames(cached["LEGACY_NULL_single"])
    a13_frames = cached_frames(cached["LEGACY_A13"])
    tasks.extend([
        dict(id="LEGACY_NULL_tonic", kind="legacy", family="legacy",
             group="development", replicate=None,
             seed=legacy["NULL_tonic"]["seed"],
             single_channel=False, legacy_expected_v42=0,
             legacy_expected_official=null_frames["official_n_peaks"],
             legacy_expected_hybrid=null_frames["hybrid_n_peaks"],
             legacy_cached_official_peaks=null_frames["official_peaks_s"],
             legacy_cached_hybrid_peaks=null_frames["hybrid_peaks_s"]),
        dict(id="LEGACY_NULL_single", kind="legacy", family="legacy",
             group="development", replicate=None,
             seed=legacy["NULL_single_channel"]["seed"],
             single_channel=True, legacy_expected_v42=0,
             legacy_expected_official=single_frames["official_n_peaks"],
             legacy_expected_hybrid=single_frames["hybrid_n_peaks"],
             legacy_cached_official_peaks=single_frames["official_peaks_s"],
             legacy_cached_hybrid_peaks=single_frames["hybrid_peaks_s"]),
        dict(id="LEGACY_A13", kind="legacy", family="legacy",
             group="development", replicate=None,
             seed=legacy["A13"]["seed"], single_channel=True,
             legacy_expected_v42=1,
             legacy_expected_official=a13_frames["official_n_peaks"],
             legacy_expected_hybrid=None,
             legacy_cached_official_peaks=a13_frames["official_peaks_s"],
             legacy_cached_hybrid_peaks=[]),
    ])
    tasks.extend([
        dict(id="SARA_GLUT", kind="real_npz", family="real",
             group="real", replicate=None,
             fixture=config["real_inputs"]["sara_glut"]["fixture"]),
        dict(id="IPSC_DIV20", kind="real_npz", family="real",
             group="real", replicate=None,
             fixture=config["real_inputs"]["ipsc_div20"]["fixture"]),
        dict(id="A11_CROP80_200", kind="a11", family="a11",
             group="real", replicate=None,
             raw_path=config["real_inputs"]["a11"]["raw_path"],
             expected_sha256=config["real_inputs"]["a11"][
                 "expected_sha256"],
             population=config["real_inputs"]["a11"]["population"],
             crop_s=config["real_inputs"]["a11"]["crop_s"]),
        dict(id="UTSA_A02_PROF20", kind="utsa", family="utsa",
             group="real", replicate=None,
             source=config["real_inputs"]["utsa_a02"]["source"],
             analysis_window_s=config["real_inputs"]["utsa_a02"][
                 "analysis_window_s"]),
        dict(id="DEMO2", kind="demo2", family="demo2",
             group="real", replicate=None,
             spikes_path=config["real_inputs"]["demo2"]["spikes_path"],
             spikes_sha256=config["real_inputs"]["demo2"]["spikes_sha256"]),
    ])
    return tasks


def calibration_check():
    import prior_benchmark_core as prior
    import robust_score as rs
    config = read_json(PROJECT / "config/CONFIG.json")
    pinned = read_json(PROJECT / "data/CALIBRATION.json")
    maxima_path = PROJECT / "data/calibration_maxima.npz"
    if digest(maxima_path) != pinned["maxima_sha256"]:
        raise AssertionError("calibration maxima hash mismatch")
    prior.SEED_ROOT = int(config["calibration"]["seed_root"])
    check = {}
    for family_id in config["calibration"]["family_ids"]:
        family = prior.FAMILIES[int(family_id) - 1]
        values = []
        for replicate in range(int(config["calibration"][
                "replicates_per_family"])):
            case, _, _ = prior.generate_case(family["key"], replicate)
            values.append(rs.scan_robust(case["counts"])["max_r"])
        check[family["key"]] = np.asarray(values, float)
    threshold = rs.calibration_threshold(check)
    pinned_max = np.load(maxima_path)
    differences = {
        key: float(np.max(np.abs(check[key] - pinned_max[key])))
        for key in check
    }
    status = ("ok" if all(value <= 1e-12 for value in differences.values())
              and abs(threshold["q"] - pinned["q"]) <= 1e-12
              else "failed")
    return dict(status=status, q=threshold["q"], pinned_q=pinned["q"],
                differences=differences)


def identity(project_manifest, tasks_hash, calibration):
    versions = {}
    for name in ("scipy", "brian2"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(
        manifest_sha256=digest(PROJECT / "PROJECT_MANIFEST.json"),
        tasks_sha256=tasks_hash,
        calibration_q=calibration["q"],
        calibration_sha256=digest(PROJECT / "data/CALIBRATION.json"),
        python=sys.version,
        numpy=np.__version__,
        backend_versions=versions,
    )


def run_one(worker, task_json, task_id, out, mk1, q, timeout):
    case_dir = out / "cases" / task_id
    case_dir.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        environment[key] = "1"
    command = [sys.executable, "-B", str(worker),
               "--task", str(task_json), "--out", str(case_dir),
               "--mk1", str(mk1), "--q", repr(float(q))]
    started = time.time()
    with (case_dir / "worker.log").open("w", encoding="utf-8") as log:
        log.write("command=%r\n" % command)
        log.flush()
        try:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=timeout, env=environment)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
    status = read_json(case_dir / "status.json", {})
    if code == 124:
        status = dict(state="error", reason="worker_timeout")
        write_json(case_dir / "status.json", status)
    elif not status or status.get("state") == "running":
        status = dict(state="error", reason="worker_exit_%d" % code)
        write_json(case_dir / "status.json", status)
    return dict(case=task_id, exit_code=code,
                state=status.get("state", "error"),
                reason=status.get("reason"),
                runtime_s=time.time() - started)


def gallery(out, results):
    import gallery as g
    import metrics
    selected = []
    fresh_manifest = read_json(PROJECT / "data/FRESH_COHORT.json")
    for family in fresh_manifest["families"]:
        row = next((item for item in results
                    if item.get("kind") == "fresh"
                    and item.get("family") == family["key"]
                    and item.get("replicate") == 0), None)
        if row:
            selected.append(row)
    selected.extend(row for row in results
                    if row.get("kind") in ("legacy", "real_npz", "a11",
                                           "utsa", "demo2"))
    directory = out / "gallery"
    directory.mkdir(exist_ok=True)
    for row in selected:
        case_dir = out / "cases" / row["id"]
        arrays_path = case_dir / "arrays.npz"
        result_path = case_dir / "result.json"
        if not arrays_path.is_file() or not result_path.is_file():
            continue
        arrays = np.load(arrays_path)
        result = read_json(result_path)
        rows = []
        for method in metrics.METHODS:
            arm = result["methods"].get(method, {})
            if arm.get("status") == "complete":
                rows.append(dict(
                    method=method, status="complete",
                    times=[float(event["peak_s"])
                           for event in arm.get("events", [])]))
            else:
                rows.append(dict(method=method, status=arm.get(
                    "status", "unavailable"), reason=arm.get("reason", "")))
        if row.get("kind") == "legacy":
            task = read_json(out / "tasks" / row["id"] / "input.json", {})
            if task.get("legacy_cached_official_peaks"):
                rows.append(dict(method="official80", status="reference",
                                 label="ufficiale cache",
                                 times=task["legacy_cached_official_peaks"]))
            if task.get("legacy_cached_hybrid_peaks"):
                rows.append(dict(method="hybrid_drop80", status="reference",
                                 label="ibrido cache",
                                 times=task["legacy_cached_hybrid_peaks"]))
        truth = [(float(w["start_s"]), float(w["end_s"]))
                 for w in result.get("truth", [])]
        eligible = [(a, b) for a, b in truth if a >= 8 and b <= 112]
        center = (85.0 if row.get("kind") == "a11" else
                  0.5 * (eligible[0][0] + eligible[0][1]) if eligible else 60.0)
        for suffix, lo, hi, detail in (
            ("intera", 0.0, 120.0, False),
            ("dettaglio", max(0.0, center - 5.0),
             min(120.0, center + 20.0), True)):
            g.render_case(
                directory / ("%s_%s.png" % (row["id"], suffix)),
                "%s | %s" % (row["id"], suffix),
                "HPC computed; q=%.6f" % result["q"],
                arrays["aggregate_counts"], arrays["per_channel_counts"],
                dict(counts=arrays["aggregate_counts"],
                     widths=[dict(width_s=0.2, centers_s=np.arange(
                         arrays["aggregate_counts"].size) * .1,
                         r=arrays["robust_profile"])]),
                dict(counts=arrays["aggregate_counts"],
                     widths=[dict(width_s=0.2,
                                  centers_s=np.arange(
                                      arrays["aggregate_counts"].size) * .1,
                                  poisson=arrays["poisson_profile"])]),
                result["q"], rows, truth, lo, hi, detail=detail,
                footer_note="Grigio=bordi non testabili; ancore e picchi "
                            "fisici restano viste distinte.")
    for name, lines in (
        ("A11_CROP80_200", ["raw A11 non disponibile o non valido",
                             "SHA e crop sono nel task; nessun toy substitute"]),
        ("UTSA_A02_PROF20", ["UTSA opzionale non disponibile",
                              "finestra [1050,1170) s; pending esplicito"]),
        ("DEMO2", ["Demo2 raw non disponibile o non valido",
                   "path/SHA congelati; nessuna ricostruzione da PNG"]),
    ):
        result_path = out / "cases" / name / "result.json"
        if not (out / "cases" / name / "arrays.npz").is_file():
            reason = read_json(result_path, {}).get("reason", "")
            lines = lines + [reason] if reason else lines
            g.render_pending(directory / (name + "_pending.png"),
                             name + " pending", lines)
    page = ["<!doctype html><html lang='it'><meta charset='utf-8'>",
            "<title>Confronto HPC v4.2 e recupero</title>",
            "<style>body{font:16px system-ui;max-width:1500px;margin:auto}"
            "img{max-width:100%}section{margin:2em 0}</style>",
            "<h1>Confronto HPC v4.2 e recupero</h1>",
            "<p><a href='../SUMMARY.json'>Stato ed errori</a> | "
            "<a href='../HPC_METRICS.csv'>Metriche dei casi nuovi</a></p>",
            "<p>A11: simulazione, crop sorgente 80-200 s. Il dettaglio locale "
            "80-100 s corrisponde a 160-180 s della sorgente. "
            "Poisson base usa centri di evidenza, non picchi fisici.</p>"]
    for png in sorted(directory.glob('*.png')):
        if '_intera' in png.stem:
            page.append('<p><a href="%s">%s</a></p>' % (
                html.escape(png.name, quote=True), html.escape(png.stem)))
        else:
            page.append('<section><h2>%s</h2><img loading="lazy" src="%s"></section>' % (
                html.escape(png.stem), html.escape(png.name, quote=True)))
    (directory / 'APRI_QUI.html').write_text('\n'.join(page), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--case-timeout", type=float, default=3600)
    parser.add_argument("--mk1", default=(
        "/scratch1/fmanisi/automind_sara_test/demo2_data/"
        "5065886_MK1_params_dict_analysis_updated.pickle"))
    parser.add_argument("--skip-calibration-recompute", action="store_true")
    parser.add_argument("--limit", type=int, default=0,
                        help="local dry-run limiter; Slurm uses 0 (all tasks)")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE))
    from verify_bundle import verify
    verification = verify(Path(args.bundle).resolve())
    write_json(out / "VERIFY_BEFORE.json", verification)
    if verification["status"] != "ok":
        write_json(out / "SUMMARY.json", dict(state="error",
                                              verification=verification))
        return 4
    if args.skip_calibration_recompute:
        calibration_verify = dict(status="skipped_in_local_dry_run")
    else:
        calibration_verify = calibration_check()
    write_json(out / "CALIBRATION_VERIFY.json", calibration_verify)
    if calibration_verify.get("status") == "failed":
        write_json(out / "SUMMARY.json", dict(
            state="error", reason="calibration_recompute_failed",
            calibration=calibration_verify))
        return 5
    calibration = read_json(PROJECT / "data/CALIBRATION.json")
    tasks = make_tasks()
    if args.limit:
        tasks = tasks[:int(args.limit)]
    task_root = out / "tasks"
    task_root.mkdir(exist_ok=True)
    for task in tasks:
        task_dir = task_root / task["id"]
        task_dir.mkdir(exist_ok=True)
        write_json(task_dir / "input.json", task)
    tasks_hash = hashlib.sha256(
        json.dumps(tasks, sort_keys=True).encode("utf-8")).hexdigest()
    write_json(out / "TASK_PLAN.json", tasks)
    current_identity = identity(None, tasks_hash, calibration)
    identity_path = out / "RUN_IDENTITY.json"
    if identity_path.is_file() and read_json(identity_path) != current_identity:
        write_json(out / "SUMMARY.json", dict(
            state="error", reason="identity_mismatch"))
        return 6
    write_json(identity_path, current_identity)

    task_json_paths = [task_root / task["id"] / "input.json" for task in tasks]
    results, run_log = [], []
    workers = max(1, min(4, int(args.workers)))
    started = time.time()

    def one(task_json):
        task_id = task_json.parent.name
        case_dir = out / "cases" / task_id
        status = read_json(case_dir / "status.json", {})
        if status.get("state") == "complete" and (
                case_dir / "result.json").is_file():
            return dict(case=task_id, exit_code=0,
                        state="complete", skipped=True, reason=None,
                        runtime_s=0.0)
        return run_one(HERE / "worker.py", task_json, task_id, out, args.mk1,
                       calibration["q"], args.case_timeout)

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, task) for task in task_json_paths]
        for done, future in enumerate(cf.as_completed(futures), 1):
            try:
                item = future.result()
            except Exception as error:
                item = dict(case="unknown", exit_code=None, state="error",
                            reason="orchestrator:" + type(error).__name__,
                            runtime_s=time.time() - started)
            run_log.append(item)
            result = read_json(out / "cases" / item["case"] / "result.json", {})
            if result:
                results.append(result)
            write_json(out / "progress.json", dict(
                done=done, total=len(tasks),
                complete=sum(row["state"] == "complete" for row in run_log),
                partial=sum(row["state"] == "partial" for row in run_log),
                pending=sum(row["state"] == "pending" for row in run_log),
                error=sum(row["state"] == "error" for row in run_log),
                elapsed_s=time.time() - started))

    # Metrics for fresh and development cases.
    import metrics
    metric_rows = []
    for family in read_json(PROJECT / "data/FRESH_COHORT.json")["families"]:
        family_cases = [row for row in results
                        if row.get("kind") == "fresh"
                        and row.get("family") == family["key"]]
        for method in metrics.METHODS:
            rows = [metrics.metric_case_row(row.get("methods", {}).get(
                method, {"status": "unavailable"}))
                for row in family_cases]
            if rows:
                metric_rows.append(metrics.summarise_family(
                    family, method, rows))
    write_json(out / "HPC_METRICS.json", dict(
        coverage=metrics.coverage_block(), q=calibration["q"],
        families=metric_rows,
        note="fresh cases only; development/regression kept separate"))
    with (out / "HPC_METRICS.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["family", "method", "status", "tp", "fp", "fn",
                         "precision", "recall", "f1", "any_flag_cases",
                         "any_flag_total", "fp_per_min_common",
                         "cases_complete", "cases_pending", "cases_error"])
        for row in metric_rows:
            writer.writerow([row["family"], row["method"], row["status"],
                             row.get("tp"), row.get("fp"), row.get("fn"),
                             row.get("precision"), row.get("recall"),
                             row.get("f1"), row.get("any_flag_cases"),
                             row.get("any_flag_total"),
                             row.get("fp_per_min_common"),
                             row["cases_complete"], row["cases_pending"],
                             row["cases_error"]])
    legacy_regression = []
    for result in results:
        if result.get("kind") == "legacy":
            legacy_regression.append(dict(
                id=result["id"], regression=result.get("legacy_regression")))
    try:
        gallery(out, results)
        gallery_state = "complete"
    except Exception as error:
        gallery_state = "error:" + repr(error)
    states = {}
    for task in tasks:
        status = read_json(out / "cases" / task["id"] / "status.json", {})
        states[task["id"]] = status.get("state", "error")
    required = [task["id"] for task in tasks if task["id"] not in (
        "UTSA_A02_PROF20", "DEMO2")]
    required_complete = all(states[case] == "complete" for case in required)
    any_complete = any(states[case] in ("complete", "partial")
                       for case in required)
    regression_fail = any(
        (row.get("regression") or {}).get("count_match") is False
        or any(item.get("match") is False for item in
               (row.get("regression") or {}).get("external", {}).values())
        for row in legacy_regression)
    overall = ("error" if regression_fail or gallery_state != "complete"
               else "complete" if required_complete
               else "partial" if any_complete else "error")
    if overall == "complete" and (args.limit or args.skip_calibration_recompute):
        overall = "partial"
    write_json(out / "SUMMARY.json", dict(
        state=overall, required=len(required), required_complete=sum(
            states[case] == "complete" for case in required),
        state_counts={state: sum(value == state for value in states.values())
                      for state in ("complete", "partial", "pending", "error")},
        legacy_regression=legacy_regression,
        regression_failures=[row for row in legacy_regression
                             if (row.get("regression") or {}).get(
                                 "count_match") is False],
        gallery=gallery_state, errors=[row for row in run_log
                                       if row["state"] == "error"],
        runtime_s=time.time() - started, errors_are_zero=False))
    print(json.dumps(dict(state=overall,
                          required_complete=sum(states[case] == "complete"
                                                for case in required),
                          required=len(required)), indent=2))
    return 0 if overall == "complete" else (3 if overall == "partial" else 7)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise

