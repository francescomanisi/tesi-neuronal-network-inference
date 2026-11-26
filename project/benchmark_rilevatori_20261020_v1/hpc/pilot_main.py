"""Orchestrate the self-contained Slurm pilot with resumable, explicit statuses."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import html
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_NAME = "benchmark_rilevatori_20261020_v1"


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=True,
                                     allow_nan=False) + "\n", encoding="utf-8")


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except Exception:
        return default


def sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def has_module(name):
    try:
        module = __import__(name)
        return getattr(module, "__version__", "present")
    except Exception as error:
        return "missing:%s" % type(error).__name__


def identity(bundle, project, case_manifest_path):
    manifest_path = bundle / project / "PROJECT_MANIFEST.json"
    payload = read_json(case_manifest_path, {})
    return dict(
        manifest_sha256=sha256_file(manifest_path),
        case_manifest_sha256=sha256_file(case_manifest_path),
        methods=["v42", "hybrid_drop80", "poisson_baseline", "poisson_broad",
                 "variance_hac", "official80"],
        author_options_expected=payload.get("author_options", {}).get(
            "expected_sha256"),
        python=sys.version,
        numpy=has_module("numpy"),
        scipy=has_module("scipy"),
        brian2=has_module("brian2"),
    )


def gallery(bundle, project, out, results, metrics_rows):
    sys.path.insert(0, str(bundle / project / "src"))
    sys.path.insert(0, str(bundle / project / "frozen"))
    import benchmark_core as core
    import benchmark_gallery as render
    import numpy as np

    directory = out / "gallery"
    directory.mkdir(parents=True, exist_ok=True)
    thresholds = read_json(bundle / project / "config/HPC_THRESHOLDS.json")
    selected = []
    for family in core.FAMILIES:
        candidate = next((row for row in results
                          if row.get("family") == family["key"]
                          and row.get("replicate") == 0), None)
        if candidate:
            selected.append(candidate)
    selected.extend(row for row in results if row.get("kind") in
                    ("real_npz", "real_a11", "real_utsa"))
    sections = []
    for row in selected:
        case_dir = out / "cases" / row["id"]
        arrays_path = case_dir / "arrays.npz"
        if not arrays_path.is_file():
            continue
        arrays = np.load(arrays_path)
        counts = arrays["aggregate_counts"]
        denoised = arrays["denoised"]
        poisson_profile = arrays["poisson_profile"]
        hac_profile = arrays["hac_profile"]
        occupancy = arrays["per_channel_counts"]
        truth = [(float(w["start_s"]), float(w["end_s"]))
                 for w in row.get("truth", [])]
        eligible = [(a, b) for a, b in truth if a >= 5.25 and b <= 114.75]
        if eligible:
            centre = 0.5 * (eligible[0][0] + eligible[0][1])
            lo = max(0.0, centre - 5.0)
            hi = min(120.0, centre + 20.0)
        elif row["id"] == "A11_CROP80_200":
            lo, hi = 80.0, 100.0
        else:
            lo, hi = 40.0, 70.0
        rows = []
        for method in core.METHODS:
            method_row = row.get("methods", {}).get(method, {})
            if method_row.get("status") == "complete":
                rows.append(dict(
                    method=method, label=core.METHOD_LABELS[method],
                    status="complete",
                    times=[float(event["representative_s"]
                                 if "representative_s" in event
                                 else event["peak_s"])
                           for event in method_row.get("candidates", [])]))
            else:
                rows.append(dict(
                    method=method, label=core.METHOD_LABELS[method],
                    status=method_row.get("status", "unavailable"),
                    reason=method_row.get("reason", "")))
        provenance = ("%s | HPC computed, manifest %s | %s"
                      % (row["id"], read_json(
                          out / "RUN_IDENTITY.json", {}).get(
                              "manifest_sha256", "?")[:16], row.get("source")))
        if row.get("kind") == "real_a11":
            detail_note = ("A11: simulatore, non Sara; crop nativo 80-200 s; "
                           "dettaglio 80-100 s del crop = 160-180 s sorgente; "
                           "nessun trasporto promesso del 5% fuori calibrazione.")
        elif row.get("kind") == "real_npz":
            detail_note = ("Dati reali senza etichette di accuratezza; "
                           "primi 120 s identici per tutti i metodi.")
        elif row.get("kind") == "real_utsa":
            detail_note = ("Finestra UTSA derivata dalla vista A02; "
                           "nessuna riannotazione.")
        elif row.get("family") == "double_peak_episode":
            detail_note = ("Convenzione: UN episodio per lobo doppio; "
                           "riportato separatamente.")
        else:
            detail_note = ""
        for suffix, a, b, detail in (("intera", 0.0, 120.0, False),
                                     ("dettaglio", lo, hi, True)):
            render.render_case(
                directory / ("%s_%s.png" % (row["id"], suffix)),
                "%s | %s" % (row.get("family", row["id"]), suffix),
                provenance, counts, denoised, poisson_profile, hac_profile,
                thresholds, rows, truth, a, b,
                occupancy=occupancy if detail else None, detail=detail,
                footer_note=detail_note)
        sections.append(dict(case=row["id"], family=row.get("family", row["id"]),
                             detail=[lo, hi],
                             rows={m: (len(row["methods"][m].get(
                                 "candidates", []))
                                 if row["methods"].get(m, {}).get("status")
                                 == "complete" else None)
                                 for m in core.METHODS}))
    table_lines = []
    for family in core.FAMILIES:
        cells = []
        for method in core.METHODS:
            row = next((item for item in metrics_rows
                        if item["family"] == family["key"]
                        and item["method"] == method), {})
            if row.get("status") in ("pending", None):
                cells.append("<td>PENDENTE</td>")
            elif row.get("status") in ("error", "unavailable"):
                cells.append("<td>ERRORE</td>")
            elif family["group"] == "nuisance":
                cells.append("<td>%d/%d any-flag; %.2f/min</td>" % (
                    row.get("any_flag_cases", 0),
                    row.get("any_flag_total", 0),
                    row.get("fp_per_min_common", 0.0)))
            else:
                cells.append("<td>TP %s FP %s FN %s</td>" % (
                    row.get("tp"), row.get("fp"), row.get("fn")))
        table_lines.append("<tr><td>%s</td>%s</tr>" % (
            html.escape(family["title"]), "".join(cells)))
    table_rows = "".join(table_lines)
    page = [
        "<!doctype html><meta charset='utf-8'><title>Benchmark HPC</title>",
        "<style>body{font:16px system-ui;max-width:1500px;margin:auto;"
        "background:#eef2f6;color:#22303a}section{background:white;padding:18px;"
        "margin:16px 0}img{width:100%;border:1px solid #d8e0e6}"
        "table{border-collapse:collapse;width:100%}td,th{padding:6px;"
        "border-bottom:1px solid #dce3e8;text-align:left}</style>",
        "<h1>Benchmark rilevatori: esecuzione HPC</h1>",
        "<section><p>Sei righe reali: v4.2, ibrido, tre metodi NumPy e "
        "AutoMIND 80% di riferimento. Nessun conteggio pendente e zero.</p>",
        "<p>v4.2 e Poisson hanno budget nominali diversi; nessuna potenza "
        "a specificita uguale e nessuna nuova taratura.</p></section>",
        "<section><h2>Famiglie</h2><table><tr><th>Famiglia</th>",
        "".join("<th>%s</th>" % html.escape(core.METHOD_LABELS[m])
                for m in core.METHODS),
        "</tr>" + table_rows + "</table></section>",
    ]
    for section in sections:
        page.append("<section><h2>%s</h2><p>%s</p>" % (
            html.escape(section["case"]),
            html.escape(json.dumps(section["rows"]))))
        for suffix in ("intera", "dettaglio"):
            name = "%s_%s.png" % (section["case"], suffix)
            page.append("<p><img loading='lazy' src='gallery/%s'></p>"
                        % html.escape(name))
        page.append("</section>")
    (directory / "APRI_QUI.html").write_text("\n".join(page),
                                             encoding="utf-8")
    return sections


def run_case(worker, bundle, project, out, case_id, mk1, timeout):
    case_dir = out / "cases" / case_id
    for attempt in range(3):
        try:
            case_dir.mkdir(parents=True, exist_ok=True)
            break
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(0.05)
    environment = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        environment[key] = "1"
    command = [sys.executable, "-B", str(worker),
               "--bundle", str(bundle), "--project", project,
               "--out", str(case_dir), "--case-id", case_id, "--mk1", mk1]
    started = time.time()
    with (case_dir / "worker.log").open("w", encoding="utf-8") as log:
        log.write("command=%r\n" % command)
        log.flush()
        try:
            completed = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT,
                timeout=timeout, env=environment)
            code = completed.returncode
            reason = None
        except subprocess.TimeoutExpired:
            code = 124
            reason = "worker_timeout"
    status = read_json(case_dir / "status.json", {})
    if reason:
        status = dict(case_id=case_id, state="error", reason=reason,
                      runtime_s=time.time() - started)
        write_json(case_dir / "status.json", status)
    elif not status:
        status = dict(case_id=case_id, state="error",
                      reason="worker_exit_%d" % code,
                      runtime_s=time.time() - started)
        write_json(case_dir / "status.json", status)
    return dict(case_id=case_id, exit_code=code, runtime_s=time.time() - started,
                state=status.get("state", "error"),
                reason=status.get("reason"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--project", default=(
        "project/" + PROJECT_NAME))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--case-timeout", type=float, default=3600.0)
    parser.add_argument("--mk1", default=(
        "/scratch1/fmanisi/automind_sara_test/demo2_data/"
        "5065886_MK1_params_dict_analysis_updated.pickle"))
    arguments = parser.parse_args()
    bundle = Path(arguments.bundle).resolve()
    out = Path(arguments.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    project = arguments.project
    sys.path.insert(0, str(bundle / project / "hpc"))
    from verify_bundle import verify

    verification = verify(bundle)
    write_json(out / "VERIFY_BEFORE.json", verification)
    if verification["status"] != "ok":
        write_json(out / "SUMMARY.json", dict(state="error",
                                              verification=verification))
        return 4
    case_manifest_path = bundle / project / "data/case_manifest.json"
    manifest = read_json(case_manifest_path)
    identity_now = identity(bundle, project, case_manifest_path)
    sys.path.insert(0, str(bundle / project / "src"))
    import benchmark_core as core
    identity_path = out / "RUN_IDENTITY.json"
    if identity_path.is_file():
        previous = read_json(identity_path, {})
        if previous != identity_now:
            write_json(out / "IDENTITY_MISMATCH.json",
                       dict(previous=previous, current=identity_now))
            write_json(out / "SUMMARY.json", dict(
                state="error", reason="identity_mismatch",
                detail="use a new run directory; refusing to reuse results"))
            return 5
    else:
        write_json(identity_path, identity_now)

    tasks = []
    for row in manifest["cases"]:
        tasks.append(dict(id=row["id"], required=True, kind="synthetic"))
    for row in manifest.get("other_cases", []):
        tasks.append(dict(id=row["id"],
                          required=row["id"] != "UTSA_A02_PROF20",
                          kind=row["kind"]))
    for row in manifest.get("legacy_controls", []):
        tasks.append(dict(id=row["id"], required=True,
                          kind="legacy_control"))
    write_json(out / "TASK_PLAN.json", tasks)
    results, run_log = [], []
    total = len(tasks)
    workers = max(1, min(4, int(arguments.workers)))
    pending_skip = []

    def one(task):
        try:
            case_dir = out / "cases" / task["id"]
            saved_identity = read_json(identity_path, None)
            status = read_json(case_dir / "status.json", {})
            if (core.resume_allowed(saved_identity, identity_now,
                                    status.get("state"))
                    and (case_dir / "result.json").is_file()):
                return task, dict(skipped=True, state="complete")
            return task, run_case(HERE / "pilot_worker.py", bundle, project,
                                  out, task["id"], arguments.mk1,
                                  arguments.case_timeout)
        except Exception as error:
            detail = traceback.format_exc()
            case_dir = out / "cases" / task["id"]
            try:
                case_dir.mkdir(parents=True, exist_ok=True)
                write_json(case_dir / "status.json", dict(
                    case_id=task["id"], state="error",
                    reason="orchestrator_exception:%s" % type(error).__name__,
                    detail=detail))
            except Exception:
                pass
            return task, dict(state="error",
                              reason="orchestrator_exception:%s"
                                     % type(error).__name__,
                              detail=detail)

    startup = time.time()
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, task) for task in tasks]
        done = 0
        for future in cf.as_completed(futures):
            task, outcome = future.result()
            done += 1
            run_log.append(dict(task=task["id"], **outcome))
            result = read_json(out / "cases" / task["id"] / "result.json", {})
            if result:
                results.append(result)
            write_json(out / "progress.json", dict(
                done=done, total=total,
                complete=sum(1 for row in run_log if row["state"] == "complete"),
                pending=sum(1 for row in run_log if row["state"] == "pending"),
                error=sum(1 for row in run_log if row["state"] == "error"),
                elapsed_s=time.time() - startup))

    results.sort(key=lambda row: row["id"])
    required = {task["id"]: task["required"] for task in tasks}
    states = {}
    for task in tasks:
        status = read_json(out / "cases" / task["id"] / "status.json", {})
        states[task["id"]] = status.get("state", "error")
        if task["id"] == "UTSA_A02_PROF20" and status.get("state") == "pending":
            pending_skip.append(dict(case=task["id"],
                                     reason=status.get("reason")))
    required_complete = all(states.get(case) == "complete"
                            for case, is_required in required.items()
                            if is_required)
    any_required_complete = any(states.get(case) == "complete"
                                for case, is_required in required.items()
                                if is_required)
    legacy_regressions = []
    for case in [row["id"] for row in manifest.get("legacy_controls", [])]:
        result = read_json(out / "cases" / case / "result.json", {})
        legacy_regressions.append(dict(
            case=case, state=states.get(case),
            regression=result.get("regression")))
    regression_failures = [
        row for row in legacy_regressions
        if (row.get("regression") or {}).get("status") != "pass"]
    overall = ("error" if regression_failures else
               "complete" if required_complete else
               "partial" if any_required_complete else "error")

    import benchmark_metrics as metrics

    metric_rows = []
    synthetic = [row for row in results if row.get("kind") == "synthetic"]
    for family in core.FAMILIES:
        family_cases = [row for row in synthetic
                        if row.get("family") == family["key"]]
        for method in core.METHODS:
            rows = [metrics.metric_case_row(row.get("methods", {}).get(
                method, dict(status="unavailable")))
                for row in family_cases]
            if rows:
                metric_rows.append(metrics.summarise_family(
                    family, method, rows))
    write_json(out / "HPC_METRICS.json", dict(
        coverage=metrics.coverage_block(), families=metric_rows,
        operating_points=dict(
            v42="nominal false peaks per minute (short 0.1 + long 0.025)",
            poisson="ANY-flag alpha 0.05 per 120 s",
            statement=("different quantities and operating points; no "
                       "matched-specificity power claim, no tuning"),
        )))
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
    try:
        gallery(bundle, project, out, results, metric_rows)
        gallery_state = "complete"
    except Exception as error:
        gallery_state = "error: %s" % error
        if overall == "complete":
            overall = "partial"
    summary = dict(
        state=overall,
        required_cases=sum(1 for value in required.values() if value),
        required_complete=sum(1 for case, value in required.items()
                              if value and states.get(case) == "complete"),
        state_counts=dict(
            complete=sum(1 for value in states.values() if value == "complete"),
            partial=sum(1 for value in states.values() if value == "partial"),
            pending=sum(1 for value in states.values() if value == "pending"),
            error=sum(1 for value in states.values() if value == "error"),
        ),
        optional_pending=pending_skip,
        pending=[
            dict(case=case, required=required[case],
                 reason=read_json(out / "cases" / case / "status.json", {}
                                  ).get("reason"))
            for case, state in sorted(states.items()) if state == "pending"
        ],
        cases={case: state for case, state in sorted(states.items())},
        legacy_regression=legacy_regressions,
        regression_failures=regression_failures,
        errors=[row for row in run_log if row["state"] == "error"],
        run_log=run_log,
        gallery=gallery_state,
        runtime_s=time.time() - startup,
        errors_are_zero=False,
    )
    write_json(out / "SUMMARY.json", summary)
    print(json.dumps(dict(state=overall, required_complete=summary[
        "required_complete"], runtime_s=summary["runtime_s"]), indent=2))
    return 0 if overall == "complete" else (3 if overall == "partial" else 6)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise

