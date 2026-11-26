"""Run the local part of the frozen detector comparison pilot."""
from __future__ import annotations

import argparse
import csv
import html
import json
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

import benchmark_core as core
import benchmark_gallery as gallery
import benchmark_metrics as metrics
import rumore_core as rumore


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=True,
                                     allow_nan=False) + "\n", encoding="utf-8")


def load_contract():
    config = json.loads((PROJECT / "config/studio_config.json").read_text("utf-8"))
    thresholds = json.loads((PROJECT / "config/HPC_THRESHOLDS.json").read_text("utf-8"))
    if thresholds["config_sha256"] != core.sha256_file(
            PROJECT / "config/studio_config.json"):
        raise ValueError("thresholds/config identity mismatch")
    if float(thresholds["poisson_baseline"]) != core.CUTOFF_POISSON_BASELINE:
        raise ValueError("poisson baseline cutoff changed")
    if float(thresholds["poisson_broad"]) != core.CUTOFF_POISSON_BROAD:
        raise ValueError("poisson broad cutoff changed")
    if float(thresholds["variance_hac"]) != core.CUTOFF_VARIANCE_HAC:
        raise ValueError("variance HAC cutoff changed")
    if tuple(config["widths_s"]) != core.WIDTHS_S:
        raise ValueError("width list changed")
    return config, thresholds


def frozen_manifest(workspace):
    archive = workspace / "outputs/review_ibrido_fix_20261016/code"
    files = {}
    for name in ("detector_v2.py", "detector_v4.py", "detector_v41.py",
                 "detector_v42.py", "hybrid.py", "backend.py",
                 "spikes_summary_official.py", "analysis_utils_official.py",
                 "coherence.py", "core.py", "procedura.py", "spiq_io.py"):
        local = PROJECT / "frozen" / name
        files[name] = dict(
            sha256=core.sha256_file(local),
            archived_sha256=core.sha256_file(archive / name),
            origin="outputs/review_ibrido_fix_20261016/code/" + name,
            identical=core.sha256_file(local) == core.sha256_file(archive / name),
        )
        if not files[name]["identical"]:
            raise AssertionError("frozen source differs: " + name)
    for name, origin in (
        ("rumore_core.py", "project/studio_rumore_burst_v1/rumore_core.py"),
        ("rumore_plot.py", "project/studio_rumore_burst_v1/rumore_plot.py"),
    ):
        local = PROJECT / "frozen" / name
        original = workspace / origin
        files[name] = dict(
            sha256=core.sha256_file(local),
            archived_sha256=core.sha256_file(original),
            origin=origin,
            identical=core.sha256_file(local) == core.sha256_file(original),
        )
        if not files[name]["identical"]:
            raise AssertionError("frozen source differs: " + name)
    files["LICENSE_AUTOMIND.txt"] = dict(
        sha256=core.sha256_file(PROJECT / "frozen/LICENSE_AUTOMIND.txt"),
        origin="outputs/review_ibrido_fix_20261016/code/LICENSE_AUTOMIND.txt",
    )
    return files


def input_baseline(workspace, out_paths):
    tracked = [
        "outputs/review_ibrido_fix_20261016/code/detector_v2.py",
        "outputs/review_ibrido_fix_20261016/code/detector_v4.py",
        "outputs/review_ibrido_fix_20261016/code/detector_v41.py",
        "outputs/review_ibrido_fix_20261016/code/detector_v42.py",
        "outputs/review_ibrido_fix_20261016/code/hybrid.py",
        "outputs/review_ibrido_fix_20261016/code/backend.py",
        "outputs/review_ibrido_fix_20261016/code/spikes_summary_official.py",
        "outputs/review_ibrido_fix_20261016/code/analysis_utils_official.py",
        "outputs/review_ibrido_fix_20261016/code/coherence.py",
        "outputs/review_ibrido_fix_20261016/code/core.py",
        "outputs/review_ibrido_fix_20261016/code/procedura.py",
        "outputs/review_ibrido_fix_20261016/code/spiq_io.py",
        "outputs/review_ibrido_fix_20261016/code/FROZEN_SOURCES.json",
        "outputs/review_ibrido_fix_20261016/code/LICENSE_AUTOMIND.txt",
        "project/studio_rumore_burst_v1/rumore_core.py",
        "project/studio_rumore_burst_v1/rumore_plot.py",
        "project/studio_rumore_burst_v1/config.json",
        "outputs/studio_rumore_burst_v1/HPC_THRESHOLDS.json",
        "outputs/studio_rumore_burst_v1/SOURCE_MANIFEST.json",
        "outputs/prova_due_tracce_poisson_20261020/esegui_prova.py",
        "outputs/prova_due_tracce_poisson_20261020/RISULTATI.json",
        "outputs/review_segnali_semplici_b71b41b1af/confronto_segnali_semplici_v1/targets/sara_glut/real/spikes_window.npz",
        "outputs/review_segnali_semplici_b71b41b1af/confronto_segnali_semplici_v1/targets/ipsc_div20/real/spikes_window.npz",
        "outputs/review_a11_replay_09e6703147/result/A11_REPLAY.json",
        "outputs/review_audit_rilevatori_20261016/tasks/A02/input.json",
        "outputs/review_ibrido_fix_20261016/tasks/NULL_tonic/null/result.json",
        "outputs/review_ibrido_fix_20261016/tasks/NULL_single_channel/null/result.json",
    ]
    hashes = {}
    for relative in tracked:
        path = workspace / relative
        hashes[relative] = dict(exists=path.is_file(),
                                sha256=core.sha256_file(path)
                                if path.is_file() else None)
    pre_run_path = workspace / "tmp/pre_run_baseline.json"
    pre_run = (json.loads(pre_run_path.read_text("utf-8"))
               if pre_run_path.is_file() else {})
    mismatches = []
    for relative, expected in pre_run.get("inputs", {}).items():
        current = hashes.get(relative)
        if current is None:
            mismatches.append(dict(path=relative, reason="not_tracked_now"))
        elif current.get("sha256") != expected.get("sha256"):
            mismatches.append(dict(path=relative, reason="hash_changed"))
    return dict(
        git_repository=False,
        git_note="git rev-parse reported: fatal: not a git repository",
        workspace=str(workspace),
        captured_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        outputs_absent_before_run=pre_run.get(
            "new_paths_absent_before_task",
            {name: not Path(path).exists() for name, path in out_paths.items()}),
        paths_absent_at_this_invocation={
            name: not Path(path).exists() for name, path in out_paths.items()},
        new_paths_absent_before_task=pre_run.get(
            "new_paths_absent_before_task"),
        pre_run_capture=dict(path=str(pre_run_path),
                             available=pre_run_path.is_file(),
                             note=pre_run.get("note"),
                             evidence=pre_run.get("evidence")),
        pre_run_hash_mismatches=mismatches,
        inputs=hashes,
    )


def save_case_fixture(path, case, trains, matrix):
    payload = {
        "aggregate_counts": np.asarray(case["counts"], dtype=np.int32),
        "per_channel_counts": np.asarray(matrix, dtype=np.int16),
        "truth_start_s": np.asarray([w["start_s"] for w in case["truth"]],
                                    dtype=np.float64),
        "truth_end_s": np.asarray([w["end_s"] for w in case["truth"]],
                                  dtype=np.float64),
        "truth_label": np.asarray([w["label"] for w in case["truth"]],
                                  dtype="U32"),
        "duration_s": np.asarray(case["duration_s"]),
        "dt_s": np.asarray(case["dt_s"]),
    }
    for index, train in enumerate(trains):
        payload["channel_%03d" % index] = np.asarray(train, dtype=np.float64)
    np.savez_compressed(path, **payload)


def legacy_smoke(workspace, config, thresholds):
    checks = []
    expected_new = {
        "NULL_tonic": dict(poisson_baseline=0, poisson_broad=0, variance_hac=0),
        "NULL_single_channel": dict(poisson_baseline=22, poisson_broad=0,
                                    variance_hac=0),
    }
    expected_historical = {
        "NULL_tonic": dict(official80=19, v42=0, hybrid_drop80=19),
        "NULL_single_channel": dict(official80=11, v42=0, hybrid_drop80=9),
    }
    seeds = {"NULL_tonic": (20261015, False),
             "NULL_single_channel": (20261016, True)}
    rows = []
    for task, (seed, single) in seeds.items():
        path = (workspace / "outputs/review_ibrido_fix_20261016/tasks"
                / task / "null/result.json")
        legacy = json.loads(path.read_text("utf-8"))
        backend = legacy["provenance"]["backend"]
        identity_problems = legacy_identity_problems(
            legacy, seed,
            core.sha256_file(PROJECT / "frozen/spikes_summary_official.py"))
        if identity_problems:
            raise AssertionError(task + ": " + ",".join(identity_problems))
        counts, intervals = rumore.old_control_counts(seed, single=single)
        generated_trains, generated_windows = core.legacy_control_trains(
            seed, single)
        if not np.array_equal(core.bin_times(generated_trains), counts):
            raise AssertionError(task + ": legacy trains/counts mismatch")
        if [(w["start_s"], w["end_s"]) for w in generated_windows] != [
                (float(a), float(b)) for a, b in intervals]:
            raise AssertionError(task + ": legacy interval mismatch")
        methods = core.run_new_methods(counts, rumore, thresholds, config)
        measured = {name: len(methods[name]["candidates"])
                    for name in core.LOCAL_NUMPY_METHODS}
        historical = {name: int(legacy["frames"][name]["n_peaks"])
                      for name in ("official80", "v42", "hybrid_drop80")}
        if measured != expected_new[task]:
            raise AssertionError(task + ": new-method regression " + repr(measured))
        if historical != expected_historical[task]:
            raise AssertionError(task + ": historical regression " + repr(historical))
        rows.append(dict(
            task=task, seed=seed, duration_s=120.0,
            counts_sha256=hashlib_hex(counts),
            trains_sha256=core.trains_hash(generated_trains),
            intervals=[[float(a), float(b)] for a, b in intervals],
            new_methods=measured,
            new_max_scores={name: methods[name]["max_score"]
                            for name in core.LOCAL_NUMPY_METHODS},
            historical_frames=historical,
            reference_sha256=core.sha256_file(path),
            identity_checks=dict(options_sha256=backend["options_sha256"],
                                 official_source_sha256=backend["source_sha256"]),
        ))
        checks.append(dict(task=task, poisson_max=methods["poisson_baseline"]["max_score"]))
    return dict(
        status="complete",
        provenance="cached_development_control_only",
        pooled_with_fresh_test=False,
        warning=("These two previously viewed seeds are development regression "
                 "controls. They are not part of the 192 fresh test metrics."),
        expected=dict(new_methods=expected_new, historical=expected_historical),
        cases=rows,
        note=("Expected legacy diagnostic only. Poisson base 22/0 (single/tonic), "
              "broad and HAC 0/0; historical v4.2 0/0, hybrid 9/19, "
              "official 11/19."),
        threshold_fragility=checks,
    )


def legacy_identity_problems(legacy, seed, official_sha,
                             options_sha=(
                                 "fed9705649ad395e495491f534a94977368fdbc775"
                                 "9495f318f13bc83420f38f")):
    problems = []
    if legacy.get("provenance", {}).get("seed") != seed:
        problems.append("seed_changed")
    if float(legacy.get("duration_s", -1.0)) != 120.0:
        problems.append("duration_changed")
    backend = legacy.get("provenance", {}).get("backend", {})
    if backend.get("options_sha256") != options_sha:
        problems.append("options_changed")
    if backend.get("source_sha256") != official_sha:
        problems.append("official_source_changed")
    return problems


def hashlib_hex(array):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def chart_rows(case_result):
    reasons = {
        "v42": "SciPy/Brian2 assenti in locale; v4.2 fresco previsto nel job HPC",
        "hybrid_drop80": "dipende dal backend ufficiale (SciPy/Brian2); solo HPC",
        "official80": "backend autore SciPy/Brian2; solo HPC",
    }
    rows = []
    for method in core.METHODS:
        row = case_result["methods"].get(method)
        if row and row.get("status") == "complete":
            rows.append(dict(method=method, label=core.METHOD_LABELS[method],
                             status="complete",
                             times=[event["representative_s"]
                                    for event in row["candidates"]]))
        else:
            rows.append(dict(method=method, label=core.METHOD_LABELS[method],
                             status="pending",
                             reason=(row or {}).get("reason", reasons.get(method, ""))))
    return rows


def make_gallery(out, cases, payload, methods_by_id, thresholds):
    directory = out / "gallery"
    directory.mkdir(parents=True, exist_ok=True)
    time = (np.arange(core.N_BINS) + 0.5) * core.DT
    sections = []
    for family in core.FAMILIES:
        case = next(row for row in cases
                    if row["family"] == family["key"] and row["replicate"] == 0)
        result = methods_by_id[case["id"]]
        arrays = np.load(out / "arrays" / (case["id"] + ".npz"))
        counts = arrays["aggregate_counts"]
        denoised = arrays["denoised"]
        poisson_profile = arrays["poisson_profile"]
        variance_profile = arrays["hac_profile"]
        occupancy = arrays["per_channel_counts"]
        truth = [(w["start_s"], w["end_s"]) for w in case["truth"]]
        eligible = [(a, b) for a, b in truth
                    if a >= core.COMMON_START and b <= core.COMMON_STOP]
        if eligible:
            first = eligible[0]
            centre = 0.5 * (first[0] + first[1])
            lo = max(0.0, centre - 5.0)
            hi = min(120.0, centre + 20.0)
        else:
            lo, hi = 40.0, 70.0
        provenance = (
            "Caso %s, seme %s; locale: 3 metodi NumPy calcolati, "
            "v4.2/ibrido/ufficiale PENDENTI per HPC; nessun conteggio "
            "legacy nelle metriche fresche."
            % (case["id"], case["seed_entropy"]))
        rows = chart_rows(result)
        for suffix, a, b, detail in (("intera", 0.0, 120.0, False),
                                     ("dettaglio", lo, hi, True)):
            path = directory / ("%s_%s.png" % (case["id"], suffix))
            gallery.render_case(
                path,
                "%s | %s | %s" % (family["title"], case["id"], suffix),
                provenance,
                counts, denoised, poisson_profile, variance_profile,
                thresholds, rows, truth, a, b,
                occupancy=occupancy if detail else None,
                detail=detail,
                footer_note=family["note"])
        sections.append(dict(
            family=family, case=case["id"],
            counts={method: (len(result["methods"][method]["candidates"])
                             if result["methods"][method]["status"] == "complete"
                             else None)
                    for method in core.METHODS},
            detail_s=[lo, hi],
            files=["%s_intera.png" % case["id"],
                   "%s_dettaglio.png" % case["id"]],
        ))
    return sections


def write_html(out, sections, family_rows, legacy, config, thresholds):
    header = [
        '<!doctype html><html lang="it"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>Benchmark rilevatori: pilota locale</title>',
        '<style>body{background:#eef2f6;color:#22303a;font:16px/1.55 '
        'system-ui,sans-serif;margin:0}main{max-width:1500px;margin:auto;'
        'padding:24px}section{background:white;padding:20px;border-radius:8px;'
        'margin:18px 0}img{width:100%;height:auto;border:1px solid #d8e0e6}'
        'table{border-collapse:collapse;width:100%;font-size:14px}'
        'td,th{padding:7px;border-bottom:1px solid #dce3e8;text-align:left}'
        '.warn{border-left:5px solid #be7b23;padding-left:14px}'
        '.pend{border-left:5px solid #a83227;padding-left:14px}'
        'code{background:#eef2f6;padding:1px 4px}</style><main>',
        '<h1>Rilevatori: pilota locale su 192 casi freschi</h1>',
        '<section><p><b>Stato locale:</b> i tre metodi NumPy (Poisson base, '
        'Poisson allargato, varianza-media HAC) sono calcolati su tutti i 192 '
        'casi. <b>v4.2, ibrido e AutoMIND 80% sono PENDENTI</b>: richiedono '
        'SciPy/Brian2, assenti in locale; il job HPC prende il loro posto. '
        'Nessun conteggio pendente e stato messo a zero.</p>',
        '<p><b>Controlli legacy:</b> le due tracce gia viste sono solo '
        'regressione di sviluppo in cache, non parte delle metriche fresche. '
        'v4.2=0/0, ibrido=9/19, ufficiale=11/19; Poisson base=22/0, '
        'allargato/HAC=0/0.</p>',
        '<p class="warn"><b>Punti operativi diversi:</b> v4.2 ha un budget '
        'nominale di falsi picchi al minuto; Poisson ha alpha ANY-flag per '
        '120 s. Le due quantita non sono intercambiabili: nessuna affermazione '
        'di potenza migliore a specificita uguale, nessuna taratura nuova.</p>',
        '<p class="warn">Soglia Poisson base <code>%.5f</code>; il massimo del '
        'controllo tonico legacy e circa 16.06, molto vicino: la separazione e '
        'fragile. Gli intervalli del pilota sono larghi e non dimostrano il 5%% '
        'di specificita nella popolazione.</p>'
        % thresholds["poisson_baseline"],
        '<p><b>Pacchetti monocanale:</b> sono positivi chiari. Il gate storico '
        'dell\'ibrido richiede almeno due canali attivi e puo quindi nasconderli; '
        'v4.2 e ufficiale lavorano su occupazione/rate di popolazione e hanno '
        'regole proprie. Questa e una differenza di definizione operativa, non '
        'un\'etichetta biologica.</p>',
        '<p><b>Fondo tonico:</b> 3 Hz per canale producono 18 conteggi/bin '
        'aggregati. La regola Poisson assume varianza Poisson; la soglia '
        'congelata resta vicina al massimo del controllo tonico legacy, per cui '
        'un singolo seme non dimostra specificita stabile. La sovradispersione '
        'a bin indipendenti e il Cox correlato stressano ipotesi diverse.</p>',
        '</section>',
    ]
    table = ['<section><h2>Riepilogo per famiglia</h2>',
             '<table><tr><th>Famiglia</th><th>Gruppo</th>']
    table.append(''.join('<th>%s</th>' % html.escape(core.METHOD_LABELS[m])
                         for m in core.METHODS))
    table.append('</tr>')
    for family in core.FAMILIES:
        table.append('<tr><td>%s</td><td>%s</td>' % (
            html.escape(family["title"]), family["group"]))
        for method in core.METHODS:
            row = next((r for r in family_rows
                        if r["family"] == family["key"]
                        and r["method"] == method), None)
            if row is None or row.get("status") == "pending":
                table.append('<td>PENDENTE HPC</td>')
            elif row.get("status") in ("error", "unavailable"):
                table.append('<td>ERRORE: %s</td>' % html.escape(
                    ", ".join(row.get("error_reasons", []))[:80]))
            elif family["group"] == "nuisance":
                table.append('<td>%d/%d any-flag; %.2f/min</td>' % (
                    row["any_flag_cases"], row["any_flag_total"],
                    row["fp_per_min_common"]))
            else:
                table.append('<td>TP %d FP %d FN %d</td>' % (
                    row["tp"], row["fp"], row["fn"]))
        table.append('</tr>')
    table.append('</table></section>')
    body = []
    for section in sections:
        body.append('<section><h2>%s</h2>' % html.escape(
            section["family"]["title"]))
        body.append('<p>%s</p>' % html.escape(section["family"]["note"]))
        body.append('<p>Caso stabile: <code>%s</code>; dettaglio %.1f-%.1f s. '
                    'Conteggi: %s.</p>' % (
                        section["case"], section["detail_s"][0],
                        section["detail_s"][1],
                        html.escape(", ".join(
                            "%s=%s" % (core.METHOD_LABELS[m], section["counts"][m])
                            for m in core.METHODS))))
        for name in section["files"]:
            body.append('<p><img loading="lazy" src="gallery/%s" '
                        'alt="%s"></p>' % (html.escape(name), html.escape(name)))
        body.append('</section>')
    footer = [
        '<section><p>Dati: <code>RESULTS.json</code>, '
        '<code>FAMILY_METRICS.json</code>, <code>EVENTI.csv</code>, '
        '<code>LEGACY_SMOKE.json</code>. Regole: <code>PROTOCOL.json</code>. '
        'Sorgenti: <code>SOURCE_MANIFEST.json</code>.</p>',
        '<p>Haar e mostrata solo come ricostruzione visiva: le intensita '
        'frazionarie non entrano mai nel test Poisson.</p></section></main></html>',
    ]
    (out / "gallery/APRI_QUI.html").write_text(
        "\n".join(header + table + body + footer), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    workspace = Path(arguments.workspace).resolve()
    out = Path(arguments.out).resolve()
    started = time.time()
    log_lines = []

    def log(message):
        line = "[%s] %s" % (time.strftime("%H:%M:%S"), message)
        print(line, flush=True)
        log_lines.append(line)

    baseline = input_baseline(workspace, {
        "project": str(PROJECT),
        "outputs": str(out),
        "zip": str(workspace / "outputs/benchmark_rilevatori_20261020_v1.zip"),
        "worker_report": str(workspace / "docs/agent-work/benchmark_rilevatori_20261020/WORKER_REPORT.md"),
    })
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases").mkdir(exist_ok=True)
    (out / "arrays").mkdir(exist_ok=True)
    write_json(out / "BASELINE.json", baseline)
    config, thresholds = load_contract()
    manifest = frozen_manifest(workspace)
    write_json(out / "SOURCE_MANIFEST.json", dict(
        frozen=manifest,
        config=dict(path="config/studio_config.json",
                    sha256=core.sha256_file(PROJECT / "config/studio_config.json")),
        thresholds=dict(path="config/HPC_THRESHOLDS.json",
                        sha256=core.sha256_file(
                            PROJECT / "config/HPC_THRESHOLDS.json")),
        values=dict(poisson_baseline=core.CUTOFF_POISSON_BASELINE,
                    poisson_broad=core.CUTOFF_POISSON_BROAD,
                    variance_hac=core.CUTOFF_VARIANCE_HAC),
        python=sys.version,
        numpy=np.__version__,
        scipy_available=_has("scipy"),
        brian2_available=_has("brian2"),
    ))
    write_json(out / "PROTOCOL.json", dict(
        version="benchmark_rilevatori_20261020_v1",
        frozen=dict(dt_s=core.DT, duration_s=core.DURATION,
                    channels=core.N_CHANNELS, flank_s=core.FLANK_S,
                    guard_s=core.GUARD_S, widths_s=list(core.WIDTHS_S),
                    poisson_baseline=core.CUTOFF_POISSON_BASELINE,
                    poisson_broad=core.CUTOFF_POISSON_BROAD,
                    variance_hac=core.CUTOFF_VARIANCE_HAC,
                    config_sha256=core.sha256_file(
                        PROJECT / "config/studio_config.json"),
                    thresholds_sha256=core.sha256_file(
                        PROJECT / "config/HPC_THRESHOLDS.json")),
        segmentation=("one candidate per contiguous run of scan-centre "
                      "profile > frozen threshold; representative is the "
                      "maximum-evidence centre; no refractory, gap closing, "
                      "minimum duration or tuning"),
        observation=dict(
            aggregate_only_for_new_evidence=True,
            per_channel_for_v42_and_hybrid=True,
            same_full_120s_trains_for_all_methods=True,
            haar_role=("display/latent reconstruction only; fractional "
                       "intensities never enter the Poisson score"),
            rounding=("author backend uses np.round(spike*fs)/fs at fs=25000 "
                      "(40 us); frozen author smoothing follows"),
        ),
        coverage=metrics.coverage_block(),
        metrics=dict(
            nuisance="ANY-flag probability with Wilson 95% and FP/min",
            positive="TP/FP/FN, precision, recall, F1; recording bootstrap",
            ambiguity=("double_peak_episode reported separately; one episode "
                       "per 1.5 s window is a declared convention"),
            counts_note=("full-method counts are descriptive; agreement of "
                         "total counts is never interpreted as accuracy"),
        ),
        cohort=dict(seed_root=core.SEED_ROOT, families=len(core.FAMILIES),
                    replicates_per_family=core.REPLICATES_PER_FAMILY,
                    total=int(len(core.FAMILIES)
                              * core.REPLICATES_PER_FAMILY)),
        state_rules=dict(
            pending="explicit dependency or input missing, never zero",
            error="explicit failure with traceback, never zero",
            legacy=("development adapter regression; mismatch is "
                    "legacy_regression_failed and blocks trust"),
        ),
        operating_points=dict(
            v42="nominal false peaks per minute (0.1 short + 0.025 long)",
            poisson="ANY-flag alpha 0.05 per 120 s",
            warning=("different quantities and operating points; no "
                     "matched-specificity power claim; no new calibration"),
        ),
        hpc=dict(
            cases=["SARA_GLUT (native 60)", "IPSC_DIV20 (native 120)",
                   "A11_CROP80_200 (native 200 exc units)",
                   "UTSA_A02_PROF20 (120 s centered on first frozen A02 "
                   "20 s view, clipped)"],
            a11_sha256=("1a5e08de3aa66ee39cef813878060d02453915122bc4ca"
                        "e62aaed5dddc8ac80f"),
            a11_rule=("raw SHA checked before unpickling; crop [80,200) s; "
                      "no cached full-record counts; no toy substitute"),
            author_options_sha256=(
                "fed9705649ad395e495491f534a94977368fdbc7759495f3"
                "18f13bc83420f38f"),
            disclosure=("A11 is simulator output, not Sara biological data; "
                        "outside prior surrogate calibration, so no 5% false "
                        "alarm transport promise"),
        ),
        gallery=dict(fonts=("Linux DejaVu Sans from system/matplotlib data; "
                            "Windows Arial/Segoe only as local fallback"),
                     selection="family replicate 000, first eligible truth"),
    ))
    log("contract and frozen identity verified")

    cases, payload = core.generate_cohort()
    log("generated 192 fresh cases")
    single = next(row for row in cases if row["family"] == "single_strong")
    multi = next(row for row in cases if row["family"] == "multi_strong")
    for replicate in range(core.REPLICATES_PER_FAMILY):
        a = next(row for row in cases if row["family"] == "single_strong"
                 and row["replicate"] == replicate)
        b = next(row for row in cases if row["family"] == "multi_strong"
                 and row["replicate"] == replicate)
        core.assert_paired_case(a, b)
    log("paired single/multi aggregate equality verified for 16 replicates")

    case_manifest = []
    for case in cases:
        item = payload[case["id"]]
        fixture = PROJECT / "data/cases" / (case["id"] + ".npz")
        save_case_fixture(fixture, case, item["trains"], item["matrix"])
        case_manifest.append(dict(
            id=case["id"], family=case["family"], family_id=case["family_id"],
            group=case["group"], replicate=case["replicate"],
            seed_entropy=case["seed_entropy"], truth_hash=case["truth_hash"],
            trains_hash=case["trains_hash"], counts_total=case["counts_total"],
            n_spikes=case["n_spikes"], truth=case["truth"],
            generator_parameters=case["generator_parameters"],
            fixture="data/cases/%s.npz" % case["id"],
            fixture_sha256=core.sha256_file(fixture),
        ))
    a02 = json.loads((workspace / "outputs/review_audit_rilevatori_20261016"
                      "/tasks/A02/input.json").read_text("utf-8"))
    professor_start = float(a02["windows"][0]["start_s"])
    professor_end = float(a02["windows"][0]["end_s"])
    centre = 0.5 * (professor_start + professor_end)
    utsa_window = [max(0.0, centre - 60.0), max(0.0, centre - 60.0) + 120.0]
    other_cases = [
        dict(id="SARA_GLUT", kind="real_npz", group="real",
             family="real_npz",
             fixture="data/fixtures/sara_glut_spikes_window.npz",
             fixture_sha256=core.sha256_file(
                 PROJECT / "data/fixtures/sara_glut_spikes_window.npz"),
             note=("native 60 channels; source 200.1 s; first 120 s analysed "
                   "identically; no accuracy label")),
        dict(id="IPSC_DIV20", kind="real_npz", group="real",
             family="real_npz",
             fixture="data/fixtures/ipsc_div20_spikes_window.npz",
             fixture_sha256=core.sha256_file(
                 PROJECT / "data/fixtures/ipsc_div20_spikes_window.npz"),
             note=("native 120 channels; source 200.1 s; first 120 s analysed "
                   "identically; no accuracy label")),
        dict(id="A11_CROP80_200", kind="a11", group="real", family="a11",
             source=("/scratch1/fmanisi/automind_sara_test/"
                     "fattibilita_riaddestramento/20261014T143132Z_mQROmL/"
                     "B_simulazioni/riga_0900705/simulation_raw.pickle"),
             expected_sha256=("1a5e08de3aa66ee39cef813878060d02453915122bc4"
                              "cae62aaed5dddc8ac80f"),
             crop_s=[80.0, 200.0], population="exc_spikes",
             note=("native 200 exc units; source 200.1 s; raw SHA checked "
                   "before unpickling; no toy substitute")),
        dict(id="UTSA_A02_PROF20", kind="utsa", group="real", family="utsa",
             source=a02["source"],
             analysis_window_s=utsa_window,
             frozen_annotation_window_s=[professor_start, professor_end],
             note=("one 120 s window centred on the first frozen A02 20 s "
                   "view; clipped to verified duration; no re-annotation")),
    ]
    write_json(PROJECT / "data/case_manifest.json", dict(
        seed_root=core.SEED_ROOT, replicates_per_family=16,
        families=[dict(key=f["key"], id=f["id"], group=f["group"],
                       title=f["title"], note=f["note"]) for f in core.FAMILIES],
        cases=case_manifest,
        legacy_controls=[
            dict(id="LEGACY_NULL_tonic", kind="legacy_control",
                 family="legacy_control", group="development",
                 seed=20261015, single=False,
                 expected={
                     "official80": 19, "v42": 0, "hybrid_drop80": 19,
                     "poisson_baseline": 0, "poisson_broad": 0,
                     "variance_hac": 0},
                 note=("cached development control; HPC re-runs the same "
                       "generator end-to-end before fresh output is trusted")),
            dict(id="LEGACY_NULL_single", kind="legacy_control",
                 family="legacy_control", group="development",
                 seed=20261016, single=True,
                 expected={
                     "official80": 11, "v42": 0, "hybrid_drop80": 9,
                     "poisson_baseline": 22, "poisson_broad": 0,
                     "variance_hac": 0},
                 note="cached development control; never pooled with fresh cases"),
        ],
        other_cases=other_cases,
        author_options=dict(
            path=("/scratch1/fmanisi/automind_sara_test/demo2_data/"
                  "5065886_MK1_params_dict_analysis_updated.pickle"),
            expected_sha256=("fed9705649ad395e495491f534a94977368fdbc7759495f3"
                             "18f13bc83420f38f"),
        ),
        analysis_window=dict(dt_s=0.1, duration_s=120.0,
                             common_representative_range_s=[5.25, 114.75],
                             event_support_tolerance_s=0.2),
    ))
    log("wrote 192 NPZ fixtures and the case manifest")

    results = []
    methods_by_id = {}
    for number, case in enumerate(cases, 1):
        case_started = time.time()
        item = payload[case["id"]]
        aggregate = np.asarray(case["counts"], dtype=float)
        methods = core.run_new_methods(aggregate, rumore, thresholds, config)
        denoised = rumore.denoise_anscombe_haar(
            aggregate,
            threshold=float(config["denoise"]["haar_threshold"]),
            levels=int(config["denoise"]["haar_levels"]),
            cycles=int(config["denoise"]["cycle_shifts"]))
        np.savez_compressed(
            out / "arrays" / (case["id"] + ".npz"),
            aggregate_counts=aggregate.astype(np.int32),
            per_channel_counts=item["matrix"].astype(np.int16),
            denoised=denoised,
            poisson_profile=np.asarray(methods["poisson_baseline"]["profile"]),
            hac_profile=np.asarray(methods["variance_hac"]["profile"]),
        )
        for method in core.LOCAL_NUMPY_METHODS:
            methods[method].pop("profile", None)
            methods[method]["n_predictions_full"] = len(
                methods[method]["candidates"])
            matching = metrics.match_events(
                core.trial_prediction_times(methods[method]), case["truth"])
            methods[method]["matching"] = matching
        for method in core.LOCAL_PENDING:
            methods[method] = dict(
                status="pending",
                reason=("SciPy/Brian2 assenti in locale; esecuzione reale "
                        "prevista nel job HPC" if method != "v42" else
                        "v4.2 fresco riservato al job HPC per contratto; "
                        "nessun sostituto locale"))
        row = dict(
            id=case["id"], family=case["family"], group=case["group"],
            family_id=case["family_id"], replicate=case["replicate"],
            title=case["title"], seed_entropy=case["seed_entropy"],
            duration_s=case["duration_s"], dt_s=case["dt_s"],
            channels=case["channels"], counts_total=case["counts_total"],
            n_spikes=case["n_spikes"], truth=case["truth"],
            truth_hash=case["truth_hash"], trains_hash=case["trains_hash"],
            methods=methods, runtime_s=time.time() - case_started,
            execution="computed_local_numpy",
        )
        write_json(out / "cases" / (case["id"] + ".json"), row)
        results.append(row)
        methods_by_id[case["id"]] = row
        if number % 24 == 0:
            log("computed %d/192 cases" % number)

    write_json(out / "RESULTS.json", dict(
        status="complete_for_local_numpy_methods",
        cases=results))

    family_rows = []
    for family in core.FAMILIES:
        family_cases = [row for row in results if row["family"] == family["key"]]
        for method in core.METHODS:
            case_rows = []
            for row in family_cases:
                method_row = row["methods"][method]
                if method_row["status"] != "complete":
                    case_rows.append(dict(status=method_row["status"],
                                          reason=method_row.get("reason", "")))
                    continue
                match = method_row["matching"]
                case_rows.append(dict(
                    status="complete", tp=match["tp"], fp=match["fp"],
                    fn=match["fn"],
                    n_predictions_full=match["n_predictions_full"],
                    n_predictions_common=match["n_predictions_common"],
                    eligible_truth=match["eligible_truth"],
                    censored_truth=match["censored_truth"],
                    ignored_censored_predictions_s=
                    match["ignored_censored_predictions_s"],
                ))
            family_rows.append(metrics.summarise_family(
                family, method, case_rows))
    write_json(out / "FAMILY_METRICS.json", dict(
        coverage=metrics.coverage_block(),
        families=family_rows,
        zero_event_conventions=dict(
            precision=("TP/(TP+FP); undefined when TP+FP=0 "
                       "(no predictions)"),
            recall=("TP/(TP+FN); undefined when TP+FN=0 "
                    "(no eligible truth)"),
            f1=("2TP/(2TP+FP+FN); undefined when the denominator is zero"),
            nuisance=("ANY-flag = at least one prediction in the common "
                      "range, with Wilson 95%; FP/min uses common evaluable "
                      "minutes, not per-event independence"),
        ),
        provenance=dict(
            fresh_cases=192,
            local_methods=list(core.LOCAL_NUMPY_METHODS),
            hpc_pending=list(core.LOCAL_PENDING),
            cached_controls_not_pooled=True,
        ),
        operating_points=dict(
            v42="nominal false peaks per minute (short 0.1 + long 0.025)",
            poisson="ANY-flag alpha 0.05 per 120 s",
            statement=("different quantities and operating points; empirical "
                       "comparison of frozen choices only, no matched-specificity "
                       "power claim and no new tuning"),
        ),
    ))
    with (out / "FAMILY_METRICS.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["family", "group", "method", "status", "tp", "fp", "fn",
                         "precision", "recall", "f1", "any_flag_cases",
                         "any_flag_total", "any_flag_probability",
                         "fp_per_min_common", "cases_complete"])
        for row in family_rows:
            writer.writerow([row["family"], row["group"], row["method"],
                             row["status"], row.get("tp"), row.get("fp"),
                             row.get("fn"), row.get("precision"),
                             row.get("recall"), row.get("f1"),
                             row.get("any_flag_cases"), row.get("any_flag_total"),
                             row.get("any_flag_probability"),
                             row.get("fp_per_min_common"),
                             row["cases_complete"]])
    with (out / "EVENTI.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "family", "method", "representative_s", "score",
                         "in_common_mask"])
        for row in results:
            for method in core.METHODS:
                method_row = row["methods"][method]
                if method_row["status"] != "complete":
                    continue
                for event in method_row["candidates"]:
                    event_time = event["representative_s"]
                    writer.writerow([row["id"], row["family"], method,
                                     event_time, event["score"],
                                     core.COMMON_START <= event_time
                                     < core.COMMON_STOP])
    with (out / "FULL_COUNTS.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "family", "method", "status",
                         "n_candidates_full", "n_candidates_common"])
        for row in results:
            for method in core.METHODS:
                method_row = row["methods"][method]
                if method_row["status"] != "complete":
                    writer.writerow([row["id"], row["family"], method,
                                     method_row["status"], None, None])
                else:
                    writer.writerow([row["id"], row["family"], method,
                                     "complete",
                                     method_row["matching"]["n_predictions_full"],
                                     method_row["matching"]["n_predictions_common"]])

    sections = make_gallery(out, cases, payload, methods_by_id, thresholds)
    legacy = legacy_smoke(workspace, config, thresholds)
    write_json(out / "LEGACY_SMOKE.json", legacy)
    write_json(out / "HPC_PENDING.json", dict(
        status="pending_not_run_locally",
        reason=("SciPy/Brian2 absent locally; HPC job is delivered but has "
                "not been submitted from this machine"),
        pending=[
            dict(scope="fresh_192_cases", methods=["v42", "hybrid_drop80",
                                                   "official80"],
                 note="three NumPy methods are computed locally; frozen "
                      "methods are pending, never zero"),
            dict(scope="SARA_GLUT", methods=list(core.METHODS),
                 note="NPZ fixture included; first 120 s analysed on HPC"),
            dict(scope="IPSC_DIV20", methods=list(core.METHODS),
                 note="NPZ fixture included; first 120 s analysed on HPC"),
            dict(scope="A11_CROP80_200", methods=list(core.METHODS),
                 note="raw SHA checked before unpickling on HPC; crop 80-200 s"),
            dict(scope="UTSA_A02_PROF20", methods=list(core.METHODS),
                 note="one 120 s window centered on the first frozen A02 20 s "
                      "view; pending if the raw recording is unavailable"),
        ],
        submission="bash project/benchmark_rilevatori_20261020_v1/hpc/submit_pilot.sh <python>",
    ))
    write_html(out, sections, family_rows, legacy, config, thresholds)
    log("gallery and legacy smoke written")

    duration = time.time() - started
    status = dict(
        state="complete_local_numpy_methods",
        fresh_cases=192,
        local_methods=list(core.LOCAL_NUMPY_METHODS),
        hpc_pending=list(core.LOCAL_PENDING),
        scipy_available=_has("scipy"),
        brian2_available=_has("brian2"),
        legacy_controls="cached regression only; not pooled",
        runtime_s=duration,
        runtime_human="%.1f s" % duration,
        errors=[],
    )
    write_json(out / "STATUS.json", status)
    (out / "RUN_LOG.txt").write_text("\n".join(log_lines) + "\n",
                                     encoding="utf-8")
    log("done in %.1f s" % duration)
    return 0


def _has(module):
    try:
        __import__(module)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise

