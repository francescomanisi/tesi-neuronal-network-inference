"""Run the v4.2 background/recovery pilot locally with real NumPy detectors."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(PROJECT / "frozen") not in sys.path:
    sys.path.insert(0, str(PROJECT / "frozen"))

import arms
import gallery
import metrics
import prior_benchmark_core as prior
import robust_score as rs
import rumore_core
import v42_diagnostics


def _safe_json(value):
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).write_text(
        json.dumps(_safe_json(value), indent=2, ensure_ascii=True,
                   allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def config_hash(config):
    text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def wilson(k, n):
    return metrics.wilson_interval(k, n)


def save_fixture(path, case, trains, matrix):
    payload = {
        "aggregate_counts": np.asarray(case["counts"], dtype=np.int32),
        "per_channel_counts": np.asarray(matrix, dtype=np.int16),
        "truth_start_s": np.asarray([w["start_s"] for w in case["truth"]],
                                    dtype=np.float64),
        "truth_end_s": np.asarray([w["end_s"] for w in case["truth"]],
                                  dtype=np.float64),
        "truth_label": np.asarray([w["label"] for w in case["truth"]],
                                  dtype="U40"),
        "duration_s": np.asarray(case["duration_s"]),
        "dt_s": np.asarray(case["dt_s"]),
    }
    for index, train in enumerate(trains):
        payload["channel_%03d" % index] = np.asarray(train, dtype=np.float64)
    np.savez_compressed(path, **payload)


def load_fixture(path):
    payload = np.load(path, allow_pickle=False)
    trains = []
    index = 0
    while "channel_%03d" % index in payload.files:
        trains.append(np.asarray(payload["channel_%03d" % index], float))
        index += 1
    if "aggregate_counts" not in payload.files:
        trains = [np.sort(t[(t >= 0.) & (t < 120.)]) for t in trains]
        matrix = prior.per_channel_counts(trains)
        return matrix.sum(axis=0), matrix, [], trains
    truth = [dict(start_s=float(a), end_s=float(b), label=str(label))
             for a, b, label in zip(payload["truth_start_s"],
                                    payload["truth_end_s"],
                                    payload["truth_label"])]
    return (np.asarray(payload["aggregate_counts"], np.int64),
            np.asarray(payload["per_channel_counts"], np.int64),
            truth, trains)


def source_manifest():
    previous = PROJECT.parent / "benchmark_rilevatori_20261020_v1"
    files = {}
    for name in ("detector_v2.py", "detector_v4.py", "detector_v41.py",
                 "detector_v42.py", "hybrid.py", "backend.py",
                 "spikes_summary_official.py", "analysis_utils_official.py",
                 "coherence.py", "core.py", "procedura.py", "spiq_io.py",
                 "rumore_core.py", "rumore_plot.py", "LICENSE_AUTOMIND.txt"):
        local = PROJECT / "frozen" / name
        original = previous / "frozen" / name
        files[name] = dict(
            sha256=digest(local),
            previous_sha256=digest(original) if original.is_file() else None,
            identical=(digest(local) == digest(original)
                       if original.is_file() else False),
        )
        if original.is_file() and not files[name]["identical"]:
            raise AssertionError("frozen source changed: " + name)
    files["prior_benchmark_core.py"] = dict(
        sha256=digest(PROJECT / "frozen/prior_benchmark_core.py"),
        origin="project/benchmark_rilevatori_20261020_v1/src/benchmark_core.py",
        role="exact generator rules",
    )
    return files


def baseline(workspace):
    previous_zip = workspace / "outputs/benchmark_rilevatori_20261020_v1.zip"
    paths = {
        "previous_zip": previous_zip,
        "prior_generator": (workspace
                            / "project/benchmark_rilevatori_20261020_v1/src/benchmark_core.py"),
        "previous_manifest": (workspace
                              / "project/benchmark_rilevatori_20261020_v1/PROJECT_MANIFEST.json"),
        "sara_npz": (workspace
                     / "project/benchmark_rilevatori_20261020_v1/data/fixtures/sara_glut_spikes_window.npz"),
        "ipsc_npz": (workspace
                     / "project/benchmark_rilevatori_20261020_v1/data/fixtures/ipsc_div20_spikes_window.npz"),
        "A13_result": (workspace
                       / "outputs/review_audit_rilevatori_20261016/tasks/A13/result.json"),
        "A09_result": (workspace
                       / "outputs/review_audit_rilevatori_20261016/tasks/A09/result.json"),
        "A11_replay": (workspace
                       / "outputs/review_a11_replay_09e6703147/result/A11_REPLAY.json"),
    }
    return dict(
        git_repository=False,
        git_evidence="git rev-parse -> fatal: not a git repository",
        previous_zip_expected_sha256=(
            "5008e70d0703354b8aa1ed571ea61aaba7dbe4f353b40bcf11e54c002d021b31"),
        previous_zip_sha256=(digest(previous_zip)
                            if previous_zip.is_file() else None),
        previous_zip_identity_ok=(previous_zip.is_file() and digest(previous_zip)
                                  == "5008e70d0703354b8aa1ed571ea61aaba7dbe4f353b40bcf11e54c002d021b31"),
        inputs={name: dict(exists=path.is_file(),
                           sha256=digest(path) if path.is_file() else None)
                for name, path in paths.items()},
    )


def calibrate(config, out):
    calibration = config["calibration"]
    prior.SEED_ROOT = int(calibration["seed_root"])
    maxima = {}
    details = {}
    started = time.time()
    for family_id in calibration["family_ids"]:
        family = prior.FAMILIES[int(family_id) - 1]
        values = []
        cases = []
        for replicate in range(int(calibration["replicates_per_family"])):
            case, trains, matrix = prior.generate_case(family["key"], replicate)
            scan = rs.scan_robust(case["counts"])
            values.append(float(scan["max_r"]))
            cases.append(dict(
                replicate=replicate, entropy=case["seed_entropy"],
                counts_sha256=hashlib.sha256(
                    np.asarray(case["counts"], dtype=np.int64).tobytes()
                ).hexdigest(),
                trains_hash=case["trains_hash"], max_r=float(scan["max_r"]),
                best_width_s=float(scan["best_window"]["width_s"]),
            ))
        maxima[family["key"]] = np.asarray(values, dtype=float)
        details[family["key"]] = cases
        print("calibration %s: %.6f..%.6f" % (
            family["key"], min(values), max(values)), flush=True)
    threshold = rs.calibration_threshold(maxima)
    maximum_path = PROJECT / "data/calibration_maxima.npz"
    np.savez_compressed(maximum_path,
                        **{key: value for key, value in maxima.items()})
    in_sample = {}
    for key, values in maxima.items():
        exceeded = int((values > threshold["q"]).sum())
        low, high = wilson(exceeded, values.size)
        in_sample[key] = dict(
            exceeded=exceeded, total=int(values.size),
            probability=float(exceeded / values.size),
            wilson95=[low, high])
    payload = dict(
        status="frozen",
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        family_ids=calibration["family_ids"],
        replicates_per_family=calibration["replicates_per_family"],
        seed_root=calibration["seed_root"],
        alpha=threshold["alpha"], one_based_rank=threshold["one_based_rank"],
        zero_based_index=threshold["zero_based_index"],
        q_by_family=threshold["q_by_family"], q=threshold["q"],
        maxima_sha256=digest(maximum_path),
        calibration_config_sha256=config_hash(config["calibration"]),
        seeds=details,
        in_sample_exceedance=in_sample,
        note=("q is frozen before fresh evaluation; no evaluation truth was "
              "used to choose or adjust it"),
    )
    write_json(PROJECT / "data/CALIBRATION.json", payload)
    print("frozen q=%.9f in %.1fs" % (threshold["q"], time.time() - started),
          flush=True)
    return threshold, payload


def load_frozen_calibration(config):
    path = PROJECT / "data/CALIBRATION.json"
    maximum_path = PROJECT / "data/calibration_maxima.npz"
    if not path.is_file() or not maximum_path.is_file():
        raise FileNotFoundError("frozen calibration files missing")
    payload = json.loads(path.read_text("utf-8"))
    if payload.get("status") != "frozen":
        raise AssertionError("calibration is not frozen")
    if payload.get("calibration_config_sha256") != config_hash(
            config["calibration"]):
        raise AssertionError("calibration config changed")
    if payload.get("maxima_sha256") != digest(maximum_path):
        raise AssertionError("calibration maxima changed")
    threshold = dict(
        alpha=payload["alpha"], n_per_family=payload["replicates_per_family"],
        one_based_rank=payload["one_based_rank"],
        zero_based_index=payload["zero_based_index"],
        q_by_family=payload["q_by_family"], q=payload["q"],
        strict_rule="R > q", family_q_is_max=True)
    return threshold, payload


def generate_fresh(config):
    evaluation = config["evaluation"]
    prior.SEED_ROOT = int(evaluation["seed_root"])
    cases = []
    payload = {}
    for family in prior.FAMILIES:
        for replicate in range(int(evaluation["replicates_per_family"])):
            case, trains, matrix = prior.generate_case(family["key"], replicate)
            fixture = PROJECT / "data/fresh_cases" / (case["id"] + ".npz")
            save_fixture(fixture, case, trains, matrix)
            item = dict(
                id=case["id"], family=family["key"], family_id=family["id"],
                group=family["group"], title=family["title"],
                note=family["note"], replicate=replicate,
                seed_entropy=case["seed_entropy"], truth=case["truth"],
                truth_hash=case["truth_hash"], trains_hash=case["trains_hash"],
                counts_total=case["counts_total"],
                generator_parameters=case["generator_parameters"],
                fixture="data/fresh_cases/%s.npz" % case["id"],
                fixture_sha256=digest(fixture),
            )
            cases.append(item)
            payload[case["id"]] = (case, trains, matrix)
    subset = [row["id"] for row in cases if row["replicate"] in
              set(evaluation["local_v42_replicates"])]
    manifest = dict(
        seed_root=evaluation["seed_root"],
        replicates_per_family=evaluation["replicates_per_family"],
        families=[dict(id=f["id"], key=f["key"], group=f["group"],
                       title=f["title"], note=f["note"])
                  for f in prior.FAMILIES],
        cases=cases,
        local_v42_subset=subset,
        pre_evaluation_manifest=True,
    )
    manifest_path = PROJECT / "data/FRESH_COHORT.json"
    write_json(manifest_path, manifest)
    return cases, payload, manifest, digest(manifest_path)


def run_new_case(case, matrix, qrep, threshold, config, out):
    aggregate = np.asarray(case["counts"], dtype=np.int64)
    scan = rs.scan_robust(aggregate)
    recovery = rs.recover_short(
        aggregate, q=threshold["q"], per_channel_counts=matrix,
        poisson_core=rumore_core)
    np.savez_compressed(
        out / "arrays" / (case["id"] + ".npz"),
        aggregate_counts=aggregate,
        per_channel_counts=matrix,
        robust_profile=_profile(scan, "r"),
        poisson_profile=_profile(recovery["scan"], "poisson"),
    )
    return scan, recovery


def _profile(scan, key):
    profile = np.zeros(scan["counts"].size)
    for row in scan["widths"]:
        if key not in row:
            continue
        indices = np.clip(np.round(row["centers_s"] / 0.1).astype(int),
                          0, profile.size - 1)
        np.maximum.at(profile, indices, row[key])
    return profile


def event_rows(method_result):
    if method_result.get("status") != "complete":
        return None
    return [float(event["peak_s"]) for event in method_result.get("events", [])]


def add_matching(rows, truth):
    for method, row in rows.items():
        if row.get("status") == "complete":
            row["matching"] = metrics.match_events(
                event_rows(row), truth, common=(8.0, 112.0))


def gallery_rows(result, cached=None):
    rows = []
    for method in metrics.METHODS:
        row = result["methods"][method]
        if row.get("status") == "complete":
            rows.append(dict(method=method, status="complete",
                             times=event_rows(row)))
        else:
            rows.append(dict(method=method, status=row.get("status"),
                             reason=row.get("reason", "")))
    if cached:
        for method, label in (("official80", "ufficiale cache"),
                              ("hybrid_drop80", "ibrido cache")):
            if method in cached:
                rows.append(dict(method=method, status="reference",
                                 times=cached[method],
                                 label=label))
    return rows


def write_gallery(case, result, scan, recovery, out, detail_center=None,
                  cached=None, footer="", matrix=None):
    aggregate = np.asarray(case["counts"], float)
    if matrix is None and case.get("per_channel_counts") is not None:
        matrix = case["per_channel_counts"]
    matrix = None if matrix is None else np.asarray(matrix, int)
    truth = [(float(w["start_s"]), float(w["end_s"]))
             for w in case.get("truth", [])]
    if detail_center is None:
        eligible = [(a, b) for a, b in truth if a >= 8.0 and b <= 112.0]
        if eligible:
            detail_center = 0.5 * (eligible[0][0] + eligible[0][1])
        else:
            detail_center = 60.0
    for suffix, lo, hi, detail in (
        ("intera", 0.0, 120.0, False),
        ("dettaglio", max(0.0, detail_center - 5.0),
         min(120.0, detail_center + 20.0), True)):
        gallery.render_case(
            out / "gallery" / ("%s_%s.png" % (case["id"], suffix)),
            "%s | %s" % (case["title"], suffix),
            "Caso %s; seme %s; dati/hash nel manifest." % (
                case["id"], case["seed_entropy"]),
            aggregate, matrix, scan, recovery["scan"], result["q"],
            gallery_rows(result, cached), truth, lo, hi, detail=detail,
            footer_note=footer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reuse-calibration", action="store_true")
    parser.add_argument("--reuse-base", action="store_true")
    args = parser.parse_args()
    started = time.time()
    workspace = Path(args.workspace).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases").mkdir(exist_ok=True)
    (out / "base").mkdir(exist_ok=True)
    (out / "arrays").mkdir(exist_ok=True)
    (out / "gallery").mkdir(exist_ok=True)
    config = json.loads((PROJECT / "config/CONFIG.json").read_text("utf-8"))
    baseline_info = baseline(workspace)
    if not baseline_info["previous_zip_identity_ok"]:
        raise AssertionError("previous benchmark ZIP SHA mismatch")
    write_json(out / "BASELINE.json", baseline_info)
    source = source_manifest()
    write_json(out / "SOURCE_MANIFEST.json", dict(
        config_sha256=digest(PROJECT / "config/CONFIG.json"),
        sources=source,
        previous_zip_sha256=baseline_info["previous_zip_sha256"],
        python=sys.version, numpy=np.__version__))
    print("previous ZIP and frozen sources verified", flush=True)

    if args.reuse_calibration:
        threshold, calibration = load_frozen_calibration(config)
        print("reused frozen calibration q=%.9f" % threshold["q"], flush=True)
    else:
        threshold, calibration = calibrate(config, out)
    write_json(out / "CALIBRATION.json", calibration)
    print("calibration frozen before fresh evaluation", flush=True)

    cases, payload, manifest, fresh_hash = generate_fresh(config)
    write_json(out / "FRESH_COHORT_HASH.json", dict(
        manifest="data/FRESH_COHORT.json", sha256=fresh_hash,
        cases=len(cases), subset=len(manifest["local_v42_subset"])))
    print("fresh cohort generated before detector evaluation", flush=True)

    results = {}
    for number, case_meta in enumerate(cases, 1):
        case, trains, matrix = payload[case_meta["id"]]
        scan, recovery = run_new_case(case, matrix, None, threshold,
                                      config, out)
        results[case_meta["id"]] = dict(
            meta=case_meta, scan=scan, recovery=recovery,
            case=case, matrix=matrix)
        if number % 24 == 0:
            print("new scan/recovery %d/192" % number, flush=True)

    # Direct base only on the predeclared balanced subset.
    subset = set(manifest["local_v42_subset"])
    base_results = {}
    base_manifest_file = out / "base" / "BASE_MANIFEST.json"
    reuse_base = False
    if args.reuse_base and base_manifest_file.is_file():
        base_identity = json.loads(base_manifest_file.read_text("utf-8"))
        reuse_base = base_identity.get("fresh_manifest_sha256") == fresh_hash
    for number, case_meta in enumerate(cases, 1):
        if case_meta["id"] not in subset:
            continue
        case, trains, matrix = payload[case_meta["id"]]
        base_path = out / "base" / (case_meta["id"] + ".json")
        if reuse_base and base_path.is_file():
            diagnostics = json.loads(base_path.read_text("utf-8"))
        else:
            diagnostics = v42_diagnostics.diagnose(matrix, 120.0)
            write_json(base_path, diagnostics)
        base_results[case_meta["id"]] = diagnostics
    if not reuse_base:
        write_json(base_manifest_file, dict(
            fresh_manifest_sha256=fresh_hash,
            cases=sorted(base_results),
            source="direct frozen v41/v42 NumPy"))

    # Legacy controls and A13; these are actual direct count runs.
    legacy = {}
    for name, seed, single, path in (
        ("NULL_tonic", 20261015, False, PROJECT / "data/legacy/NULL_tonic.json"),
        ("NULL_single_channel", 20261016, True,
         PROJECT / "data/legacy/NULL_single_channel.json"),
        ("A13", 20261031, True, PROJECT / "data/legacy/A13.json"),
    ):
        trains, windows = prior.legacy_control_trains(seed, single)
        matrix = prior.per_channel_counts(trains)
        diagnostics = v42_diagnostics.diagnose(matrix, 120.0)
        cached = json.loads(path.read_text("utf-8"))
        full = cached.get("full_recording_frames", {})
        frames = cached.get("frames", {})
        v42_frame = full.get("v42", frames.get("v42", {}))
        official_frame = full.get("official", full.get(
            "official80", frames.get("official80", {})))
        hybrid_frame = frames.get("hybrid_drop80", {})
        legacy[name] = dict(
            name=name, seed=seed, single_channel=single,
            windows=windows, diagnostics=diagnostics,
            cached_audit=dict(
                v42_n_peaks=v42_frame.get("n_peaks"),
                v42_peaks_s=v42_frame.get("peaks_s", []),
                official_n_peaks=official_frame.get("n_peaks"),
                official_peaks_s=official_frame.get("peaks_s", []),
                hybrid_n_peaks=hybrid_frame.get("n_peaks"),
                hybrid_peaks_s=hybrid_frame.get("peaks_s", []),
            ),
            direct_v42_count=diagnostics["v42"]["n_events"],
            direct_v42_peaks=[event["peak_s"]
                              for event in diagnostics["v42"]["events"]],
            v41_count=diagnostics["v41"]["n_events"],
        )
        write_json(out / "base" / (name + ".json"), diagnostics)
    legacy_regression = {
        name: dict(
            seed=row["seed"], direct_v42_count=row["direct_v42_count"],
            expected_v42_count=row["cached_audit"]["v42_n_peaks"],
            count_match=(row["direct_v42_count"]
                         == row["cached_audit"]["v42_n_peaks"]),
            direct_peaks_s=row["direct_v42_peaks"],
            anchored_cached_peaks_s=row["cached_audit"]["v42_peaks_s"],
            note=("direct count peak and anchored author frame are separate "
                  "views; count equality is the regression"),
        ) for name, row in legacy.items()
    }
    write_json(out / "LEGACY_REGRESSION.json", legacy_regression)

    # Build arms and case results for fresh cases.
    case_results = []
    for case_meta in cases:
        case_id = case_meta["id"]
        case, trains, matrix = payload[case_id]
        scan = results[case_id]["scan"]
        recovery = results[case_id]["recovery"]
        diagnostics = base_results.get(case_id)
        rows = arms.build_arms(diagnostics, scan, recovery, threshold["q"])
        add_matching(rows, case["truth"])
        result = dict(
            id=case_id, family=case_meta["family"], group=case_meta["group"],
            family_id=case_meta["family_id"], replicate=case_meta["replicate"],
            title=case_meta["title"], truth=case["truth"],
            seed_entropy=case_meta["seed_entropy"],
            counts_total=case["counts_total"], methods=rows,
            q=threshold["q"],
            max_r=float(scan["max_r"]),
            robust_flag=bool(scan["max_r"] > threshold["q"]),
            recovery_any=bool(recovery["groups"]),
            base_available=case_id in base_results,
            execution=("computed_base" if case_id in base_results
                       else "new_scan_only_base_pending"),
        )
        write_json(out / "cases" / (case_id + ".json"), result)
        case_results.append(result)

    write_json(out / "RESULTS.json", dict(
        status="complete_local_bounded_base_and_full_new_scans",
        calibration_q=threshold["q"],
        fresh_manifest_sha256=fresh_hash,
        cases=case_results,
        legacy=legacy_regression,
    ))

    # Family metrics for fresh cases: full new arms, bounded frozen arms.
    family_rows = []
    for family in prior.FAMILIES:
        family_cases = [row for row in case_results
                        if row["family"] == family["key"]]
        for method in metrics.METHODS:
            rows = [metrics.metric_case_row(row["methods"][method])
                    for row in family_cases]
            family_rows.append(metrics.summarise_family(family, method, rows))
    holdout = {}
    for family in prior.FAMILIES[:5]:
        family_cases = [row for row in case_results
                        if row["family"] == family["key"]]
        robust_flags = sum(row["robust_flag"] for row in family_cases)
        recovery_flags = sum(row["recovery_any"] for row in family_cases)
        holdout[family["key"]] = dict(
            robust_score_any_flag=dict(
                flagged=int(robust_flags), total=len(family_cases),
                probability=robust_flags / len(family_cases),
                wilson95=list(wilson(robust_flags, len(family_cases)))),
            standalone_recovery_any_flag=dict(
                flagged=int(recovery_flags), total=len(family_cases),
                probability=recovery_flags / len(family_cases),
                wilson95=list(wilson(recovery_flags, len(family_cases)))),
        )
    write_json(out / "CALIBRATION_HOLDOUT.json", dict(
        q=threshold["q"],
        fresh_nuisance_cases_per_family=16,
        held_out_families=holdout,
        note=("fresh evaluation only; no evaluation truth was used for q. "
              "These are finite-sample model diagnostics."),
    ))
    write_json(out / "FAMILY_METRICS.json", dict(
        coverage=metrics.coverage_block(),
        q=threshold["q"],
        calibration=calibration,
        families=family_rows,
        development_note=("prior192 cases are development/regression only and "
                          "are not pooled into these fresh metrics"),
        operating_points=dict(
            v42="frozen detector false-peak budget",
            new_rule="empirical finite-sample robust scan threshold q",
            warning="neither is a universal 5% guarantee",
        ),
    ))
    with (out / "FAMILY_METRICS.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["family", "group", "method", "status", "tp", "fp",
                         "fn", "precision", "recall", "f1", "any_flag_cases",
                         "any_flag_total", "fp_per_min_common", "cases_complete",
                         "cases_pending", "cases_error"])
        for row in family_rows:
            writer.writerow([row["family"], row["group"], row["method"],
                             row["status"], row.get("tp"), row.get("fp"),
                             row.get("fn"), row.get("precision"),
                             row.get("recall"), row.get("f1"),
                             row.get("any_flag_cases"),
                             row.get("any_flag_total"),
                             row.get("fp_per_min_common"),
                             row["cases_complete"], row["cases_pending"],
                             row["cases_error"]])
    with (out / "EVENTI.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "family", "method", "peak_s", "status"])
        for row in case_results:
            for method, arm in row["methods"].items():
                if arm.get("status") != "complete":
                    continue
                for event in arm.get("events", []):
                    writer.writerow([row["id"], row["family"], method,
                                     event["peak_s"], "complete"])

    # Development new scans only (never fresh validation).
    dev = []
    prior.SEED_ROOT = 2026112000
    dev_manifest = json.loads(
        (PROJECT / "data/development_manifest.json").read_text("utf-8"))
    for item in dev_manifest["cases"]:
        fixture = PROJECT / "data/development_cases" / (
            item["id"] + ".npz")
        aggregate, matrix, truth, trains = load_fixture(fixture)
        scan = rs.scan_robust(aggregate)
        recovery = rs.recover_short(aggregate, q=threshold["q"],
                                    per_channel_counts=matrix,
                                    poisson_core=rumore_core)
        dev.append(dict(
            id=item["id"], family=item["family"], group=item["group"],
            replicate=item["replicate"], max_r=scan["max_r"],
            recovery_groups=len(recovery["groups"]),
            label="development_only_not_fresh_validation"))
    write_json(out / "DEVELOPMENT_RESULTS.json", dict(
        status="development_only", cases=dev))

    # Real NPZ local direct count detector and new scans.
    real_results = []
    for name, fixture, channels in (
        ("SARA_GLUT", PROJECT / "data/fixtures/sara_glut_spikes_window.npz", 60),
        ("IPSC_DIV20", PROJECT / "data/fixtures/ipsc_div20_spikes_window.npz", 120),
    ):
        payload_npz = np.load(fixture, allow_pickle=False)
        trains = []
        for key in sorted(k for k in payload_npz.files
                          if k.startswith("channel_")):
            values = np.asarray(payload_npz[key], float)
            trains.append(np.sort(values[(values >= 0) & (values < 120.0)]))
        matrix = prior.per_channel_counts(trains)
        aggregate = matrix.sum(axis=0)
        scan = rs.scan_robust(aggregate)
        recovery = rs.recover_short(aggregate, q=threshold["q"],
                                    per_channel_counts=matrix,
                                    poisson_core=rumore_core)
        diagnostics = v42_diagnostics.diagnose(matrix, 120.0)
        rows = arms.build_arms(diagnostics, scan, recovery, threshold["q"])
        real_results.append(dict(
            id=name, channels=channels, source_sha256=digest(fixture),
            window_s=[0.0, 120.0], v41_count=diagnostics["v41"]["n_events"],
            v42_count=diagnostics["v42"]["n_events"],
            v42_events=diagnostics["v42"]["events"],
            max_r=scan["max_r"], recovery_groups=len(recovery["groups"]),
            methods=rows, label="real_no_accuracy_label",
        ))
    write_json(out / "REAL_RESULTS.json", dict(
        status="real_proxy_no_annotation", cases=real_results,
        pending=dict(
            A11="missing raw on local machine; SHA pinned for HPC",
            UTSA="raw optional; pending if unavailable",
            DEMO2="source spikes path pinned; pending if unavailable")))

    # Galleries: fresh family representatives, legacy, A13, real.
    for family in prior.FAMILIES:
        meta = next(row for row in cases
                    if row["family"] == family["key"] and row["replicate"] == 0)
        case, trains, matrix = payload[meta["id"]]
        result = next(row for row in case_results if row["id"] == meta["id"])
        write_gallery(case, result, results[meta["id"]]["scan"],
                      results[meta["id"]]["recovery"], out,
                      footer=family["note"], matrix=matrix)
    for name in ("NULL_tonic", "NULL_single_channel", "A13"):
        row = legacy[name]
        case = dict(
            id=name, counts=row["diagnostics"]["aggregate_counts"],
            per_channel_counts=prior.per_channel_counts(
                prior.legacy_control_trains(row["seed"],
                                            row["single_channel"])[0]),
            truth=row["windows"], title=name, seed_entropy=[row["seed"]],
        )
        scan = rs.scan_robust(case["counts"])
        recovery = rs.recover_short(case["counts"], q=threshold["q"],
                                    per_channel_counts=case[
                                        "per_channel_counts"],
                                    poisson_core=rumore_core)
        rows = arms.build_arms(row["diagnostics"], scan, recovery,
                               threshold["q"])
        cached = {
            "official80": row["cached_audit"]["official_peaks_s"],
            "hybrid_drop80": row["cached_audit"]["hybrid_peaks_s"],
        }
        result = dict(q=threshold["q"], methods=rows)
        write_gallery(case, result, scan, recovery, out,
                      detail_center=50.0, cached=cached,
                      footer=("Controllo/regressione di sviluppo; le ancore "
                              "ufficiali cache sono mostrate separate."),
                      matrix=case["per_channel_counts"])
    for row in real_results:
        case = dict(
            id=row["id"], counts=np.asarray(
                [0] * 1200), per_channel_counts=None, truth=[],
            title=row["id"], seed_entropy=["real"],
        )
        # Reload the fixture synchronously for the gallery.
        fixture = (PROJECT / "data/fixtures/sara_glut_spikes_window.npz"
                   if row["id"] == "SARA_GLUT"
                   else PROJECT / "data/fixtures/ipsc_div20_spikes_window.npz")
        payload_npz = np.load(fixture, allow_pickle=False)
        trains = [np.asarray(payload_npz[k], float)
                  for k in sorted(payload_npz.files) if k.startswith("channel_")]
        trains = [t[(t >= 0) & (t < 120.0)] for t in trains]
        matrix = prior.per_channel_counts(trains)
        case["counts"] = matrix.sum(axis=0)
        case["per_channel_counts"] = matrix
        scan = rs.scan_robust(case["counts"])
        recovery = rs.recover_short(case["counts"], q=threshold["q"],
                                    per_channel_counts=matrix,
                                    poisson_core=rumore_core)
        result = dict(q=threshold["q"], methods=row["methods"])
        write_gallery(case, result, scan, recovery, out,
                      detail_center=60.0,
                      footer="Dato reale senza etichetta di accuratezza.",
                      matrix=matrix)

    write_diagnosis(out, legacy, case_results, threshold)
    write_readme(out, threshold, calibration, family_rows, legacy_regression)
    write_protocol(out, config, threshold, calibration, fresh_hash, source,
                   baseline_info, case_results)
    write_html(out, family_rows, holdout, threshold, calibration,
               case_results, real_results, legacy_regression)
    for name, lines in (
        ("A11_pending", [
            "A11 raw non disponibile localmente.",
            "Percorso e SHA sono congelati nel manifest; crop nativo [80,200) s.",
            "Nessun toy substitute e nessun conteggio cache 13/70 riusato."]),
        ("UTSA_pending", [
            "UTSA A02 opzionale non presente localmente.",
            "Finestra 120 s centrata sulla prima vista A02 1100-1120 s: [1050,1170) s.",
            "Se il raw manca sul nodo, lo stato resta pending."]),
        ("DEMO2_pending", [
            "Demo2: provenance e spikes path sono fissati; il raw non e locale.",
            "SHA spikes 0bf57c20...; nessuna figura fake ricostruita da PNG."]),
    ):
        gallery.render_pending(out / "gallery" / (name + ".png"),
                               name.replace("_", " "), lines)
    status = dict(
        state="complete_local_bounded_pilot",
        legacy_regression_all_match=all(
            row["count_match"] for row in legacy_regression.values()),
        q=threshold["q"], fresh_cases=len(cases),
        local_base_cases=len(base_results),
        local_subset_rule="replicate 0/1 per family (24 fresh)",
        local_pending={
            "v41/v42/composite": "only the predeclared 24-case subset",
            "hybrid/official": "true backend unavailable locally",
            "A11/UTSA/DEMO2": "raw sources not local; pinned for HPC",
        },
        runtime_s=time.time() - started,
    )
    write_json(out / "STATUS.json", status)
    print("local pilot complete; q=%.6f" % threshold["q"], flush=True)
    return 0


def write_protocol(out, config, threshold, calibration, fresh_hash, source,
                   baseline_info, case_results):
    payload = dict(
        version=config["version"],
        prior_dependency=config["prior_dependency"],
        previous_zip=baseline_info,
        config_sha256=digest(PROJECT / "config/CONFIG.json"),
        fresh_manifest_sha256=fresh_hash,
        calibration=dict(
            q=threshold["q"],
            q_by_family=threshold["q_by_family"],
            one_based_rank=threshold["one_based_rank"],
            n_per_family=128,
            seed_root=config["calibration"]["seed_root"],
            maxima_sha256=calibration["maxima_sha256"],
            frozen_before_evaluation=True,
            in_sample_exceedance=calibration["in_sample_exceedance"],
        ),
        robust_score=config["robust_score"],
        recovery=config["recovery"],
        common_range_s=config["common_range_s"],
        matching=metrics.coverage_block(),
        arms=list(metrics.METHODS),
        local_status=dict(
            fresh_total=len(case_results),
            base_subset=24,
            base_subset_rule="replicate 0/1 per family",
            full_new_scan=192,
            hybrid_official="pending without true backend",
            a11="pending; raw SHA pinned for HPC",
            utsa="optional pending if unavailable",
            demo2="pending; source path/SHA pinned",
            a13="computed direct synthetic null",
        ),
        source=source,
        edge_rules=dict(
            robust_strict="R > q",
            poisson_same_window="P > 16.74731110491667",
            reset="raw counts below b+0.2*smaller_excess for >=0.2 s",
            tie="highest R, shorter width, earlier center, earlier start",
            split="only exclusive children under one base support; "
                  "ambiguous multi-parent children are not duplicated",
        ),
        status_rules=dict(
            pending="missing dependency/input; never zero",
            error="explicit failure; never zero",
            partial="some required cases completed; not a full result",
            base_not_available="composite arms remain pending",
        ),
    )
    write_json(out / "PROTOCOL.json", payload)


def write_html(out, family_rows, holdout, threshold, calibration,
               case_results, real_results, legacy):
    lines = [
        "<!doctype html><html lang='it'><meta charset='utf-8'>",
        "<base href='../'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>v4.2 fondo e recupero breve</title>",
        "<style>body{font:16px/1.55 system-ui;max-width:1500px;margin:auto;"
        "background:#eef2f6;color:#22303a}section{background:white;padding:20px;"
        "margin:18px 0;border-radius:8px}img{width:100%;border:1px solid #dce3e8}"
        "table{border-collapse:collapse;width:100%;font-size:14px}"
        "td,th{border-bottom:1px solid #dce3e8;padding:7px;text-align:left}"
        ".warn{border-left:5px solid #be7b23;padding-left:14px}"
        "code{background:#eef2f6;padding:1px 4px}</style>",
        "<h1>v4.2, fondo robusto e recupero di pacchetti brevi</h1>",
        "<section><p><b>Calibrazione congelata prima della valutazione:</b> "
        "q = <code>%.9f</code>, 128 registrazioni/famiglia, seed root "
        "<code>%s</code>. La coorte fresca usa seed root <code>2026122100</code>, "
        "192 casi; i 192 casi precedenti sono solo sviluppo.</p>" % (
            threshold["q"], calibration["seed_root"]),
        "<p class='warn'>R e una statistica studentizzata empirica su un "
        "massimo di scansione, non un p-value Universale ne una garanzia "
        "del 5% su dati reali. AutoMIND/ibrido restano pending senza backend.</p>",
        "<p>La base v4.1/v4.2 e calcolata direttamente in NumPy sui due "
        "controlli legacy, A13 e 24 casi freschi predeclarati (2/famiglia). "
        "Il nuovo scan/recovery isolato copre tutti i 192 casi freschi.</p>",
        "<p class='warn'>Pilota di sviluppo: le correzioni di implementazione "
        "della revisione sono documentate in REVISIONE_FINALE.md. "
        "Nessuna soglia ritarata; serve una successiva validazione indipendente. "
        "Poisson base usa centri di evidenza, non picchi fisici.</p></section>",
        "<section><h2>Riepilogo familiare</h2><table><tr><th>Famiglia</th><th>Braccio</th>"
        "<th>Stato/casi</th><th>Misura</th></tr>",
    ]
    for family in prior.FAMILIES:
        for method in metrics.METHODS:
            row = next(item for item in family_rows
                       if item["family"] == family["key"]
                       and item["method"] == method)
            if row["group"] == "nuisance":
                measure = ("%s/%s any-flag" % (
                    row.get("any_flag_cases"), row.get("any_flag_total"))
                    if row.get("any_flag_total") else
                    "nessun caso completo")
            else:
                measure = ("TP %s FP %s FN %s" % (
                    row.get("tp"), row.get("fp"), row.get("fn"))
                    if row.get("tp") is not None else "nessun caso completo")
            lines.append("<tr><td>%s</td><td>%s</td><td>%s (%s/%s)</td>"
                         "<td>%s</td></tr>" % (
                             family["title"], row["label"], row["status"],
                             row["cases_complete"], row["cases_total"],
                             measure))
    lines.append("</table></section>")
    lines.append("<section><h2>Failure rate held-out nelle nuisance fresche</h2>"
                 "<table><tr><th>Famiglia</th><th>R any-flag</th>"
                 "<th>Recovery any-flag</th></tr>")
    for key, row in holdout.items():
        lines.append("<tr><td>%s</td><td>%d/%d (Wilson %.3f-%.3f)</td>"
                     "<td>%d/%d (Wilson %.3f-%.3f)</td></tr>" % (
                         key,
                         row["robust_score_any_flag"]["flagged"],
                         row["robust_score_any_flag"]["total"],
                         row["robust_score_any_flag"]["wilson95"][0],
                         row["robust_score_any_flag"]["wilson95"][1],
                         row["standalone_recovery_any_flag"]["flagged"],
                         row["standalone_recovery_any_flag"]["total"],
                         row["standalone_recovery_any_flag"]["wilson95"][0],
                         row["standalone_recovery_any_flag"]["wilson95"][1]))
    lines.append("</table><p>La calibrazione in-sample aveva q per famiglia "
                 "in `CALIBRATION.json`; i valori qui sono valutazione fresca.</p></section>")
    lines.append("<section><h2>Galleria</h2>")
    for family in prior.FAMILIES:
        case_id = "%s__r000" % family["key"]
        lines.append("<h3>%s</h3><p><a href='gallery/%s_intera.png'>intera</a> "
                     "· <a href='gallery/%s_dettaglio.png'>dettaglio</a></p>" % (
                         family["title"], case_id, case_id))
        lines.append("<img loading='lazy' src='gallery/%s_dettaglio.png'>" % case_id)
    for name in ("NULL_tonic", "NULL_single_channel", "A13"):
        lines.append("<h3>%s</h3><img src='gallery/%s_dettaglio.png'>" % (
            name, name))
    for row in real_results:
        lines.append("<h3>%s</h3><img src='gallery/%s_dettaglio.png'>" % (
            row["id"], row["id"]))
    lines.append("<p><a href='DIAGNOSI.md'>DIAGNOSI.md</a> · "
                 "<a href='FAMILY_METRICS.json'>metriche</a> · "
                 "<a href='LEGACY_REGRESSION.json'>regressione legacy</a> · "
                 "<a href='CALIBRATION.json'>calibrazione</a></p></section>")
    lines.append("<section><h2>Pending espliciti</h2>"
                 "<p>A11, UTSA e Demo2 restano pending se i raw non sono "
                 "presenti; vedi le figure pending e i manifest. Non sono "
                 "stati ricostruiti da PNG.</p></section></main></html>")
    (out / "gallery/APRI_QUI.html").write_text("\n".join(lines),
                                               encoding="utf-8")


def write_diagnosis(out, legacy, case_results, threshold):
    single = legacy["NULL_single_channel"]["diagnostics"]
    a13 = legacy["A13"]
    close_cases = [row for row in case_results
                   if row["family"] == "close_pairs" and row["base_available"]]
    close_base_tp = sum(row["methods"]["v42"]["matching"]["tp"]
                        for row in close_cases)
    close_base_fp = sum(row["methods"]["v42"]["matching"]["fp"]
                        for row in close_cases)
    close_base_fn = sum(row["methods"]["v42"]["matching"]["fn"]
                        for row in close_cases)
    close_recovery_tp = sum(row["methods"]["standalone_recovery"]["matching"]["tp"]
                            for row in case_results
                            if row["family"] == "close_pairs")
    close_recovery_fp = sum(row["methods"]["standalone_recovery"]["matching"]["fp"]
                            for row in case_results
                            if row["family"] == "close_pairs")
    double_split_fp = sum(row["methods"]["v42_guard_recover_split"].get(
        "matching", {}).get("fp", 0) for row in case_results
        if row["family"] == "double_peak_episode"
        and row["methods"]["v42_guard_recover_split"].get("status") == "complete")
    text = """# DIAGNOSI: v4.1/v4.2, monocanale e refractory

## Evidenza di codice

`frozen/detector_v42.py` chiama `detector_v41.detect_counts` sulla scala breve
con `CONFIG['short']`, poi aggiunge solo eventi lunghi non sovrapposti. Non
rimuove eventi brevi. Il wrapper `src/v42_diagnostics.py` verifica l'uguaglianza
dei picchi/start/end brevi e la containment per ogni caso eseguito.

`frozen/detector_v41.py` usa `minimum_support_channels=2` su occupazione
binaria, non su ampiezza dei conteggi: un pacchetto monocanale forte ha
occupancy=1 e viene rifiutato dal gate attivita (`insufficient_channel_activity`).
Questo non e di per se un refractory. Il refractory di separazione breve e
0.4 s; `group()` unisce supporti sovrapposti se l'inviluppo non ritorna sotto
la soglia. La scala lunga v4.2 ha separazione 3 s solo nel ramo aggiunto.

## Misure locali

- NULL_single_channel (seed 20261016): v4.1=%d, v4.2=%d; local maxima
  pre-distance (dedup 0.1 s)=%d, after 0.4 s separation=%d, selected=%d,
  gate rejections=%d, below surrogate=%d.
- A13 (seed 20261031): v4.1=%d, v4.2=%d; il confronto con l'ancora ufficiale
  cache resta separato (picco diretto %.3f s, ancora cache %s).
- close_pairs: i casi con base locale sono %d nella subset; il gruppo recupera
  pacchetti adiacenti separati da reset raw sostenuto. Base v42 sulla subset:
  TP=%d FP=%d FN=%d; recovery isolato su tutti i casi close_pairs:
  TP=%d FP=%d. I dettagli per caso sono in `cases/*.json` e `base/*.json`.
- double_peak_episode: lo split e esposto separatamente; FP totali nel braccio split nella
  subset locale=%d. La verita operativa resta un episodio per finestra, quindi
  uno split non e automaticamente un miglioramento.

## Interpretazione

I pacchetti monocanale mancanti nei controlli non sono spiegati dal solo
refractory. Sono separabili in: compressione occupazionale/gate a 2 canali,
soglia surrogate per registrazione, e solo per eventi vicini il grouping.
Il nuovo arm `v42_guard_recover_split` isola il cambio di split da quello di
recupero semplice. L'R score e la deviance Poisson sono test esplorativi
specifici, non p-value universali. Le intensita Haar non entrano mai nei test.

L'ancora AutoMIND e il picco fisico del detector di conteggio sono viste
distinte: A13 mostra una differenza di ~0.03 s tra il picco diretto e l'ancora
cache; non vengono fusi.
""" % (
        single["v41"]["n_events"], single["v42"]["n_events"],
        single["pre_distance_maxima"], single["pre_maxima"],
        len(single["selected_maxima"]),
        len(single["gate_rejections"]),
        len(single["below_surrogate_threshold"]),
        a13["diagnostics"]["v41"]["n_events"],
        a13["diagnostics"]["v42"]["n_events"],
        a13["direct_v42_peaks"][0] if a13["direct_v42_peaks"] else float("nan"),
        a13["cached_audit"]["v42_peaks_s"], len(close_cases),
        close_base_tp, close_base_fp, close_base_fn,
        close_recovery_tp, close_recovery_fp, double_split_fp)
    (out / "DIAGNOSI.md").write_text(text + "\n", encoding="utf-8")


def write_readme(out, threshold, calibration, family_rows, legacy):
    lines = [
        "# v4.2 background verification and short-packet recovery",
        "",
        "Frozen contract: `docs/agent-work/v42_fondo_recupero_20261020/PLAN.md`.",
        "Direct v4.1/v4.2 is NumPy-only; the author/hybrid backend is not required",
        "for those count detectors.",
        "",
        "Calibration q = `%.9f` from %d recordings/family, seed root `%s`." % (
            threshold["q"], calibration["replicates_per_family"],
            calibration["seed_root"]),
        "Calibration was frozen in `CALIBRATION.json` before the fresh cohort was",
        "evaluated. Fresh cohort seed root is `2026122100`; prior192 cases are",
        "development/regression only.",
        "",
        "Local frozen direct base runs cover the two legacy controls, A13, and",
        "the predeclared 24-case subset (2/family). The new standalone scan and",
        "short recovery cover all192 fresh cases. Official/hybrid fresh runs",
        "remain pending because their true backend is not local.",
        "",
        "See `DIAGNOSI.md`, `FAMILY_METRICS.json`, `cases/*.json`,",
        "`LEGACY_REGRESSION.json`, `PROTOCOL.json` and",
        "`gallery/APRI_QUI.html`.",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise

