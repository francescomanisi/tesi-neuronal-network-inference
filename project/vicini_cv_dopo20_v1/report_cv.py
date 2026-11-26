"""Report in italiano semplice; prodotto anche su errore. I raw restano sull'HPC."""
import csv
import html
import json
from pathlib import Path
import tarfile

import numpy as np

import json_safe
import misure_dopo20 as md

HERE = Path(__file__).resolve().parent
ROOT_NAME = "vicini_cv_dopo20_v1"
TECHNICAL = ("simulation_error", "simulator_empty_return", "duration_mismatch",
             "duration_contract_mismatch", "missing_features", "reuse_mismatch",
             "observation_error", "timeout_review_required", "crash_review_required",
             "interrupted")
STAT_KEYS = ["n_bursts", "n_late", "ibi_late", "cv_late", "cv2_late", "width", "offset",
             "width_after20", "offset_after20", "ibi_whole", "cv_whole", "height",
             "orig_ibi", "orig_cv", "orig_width", "orig_offset", "orig_peaks", "D_late"]
TARGET_NAME = {"sara_glut": "Sara Glutamate", "ipsc_div20": "iPSC DIV20"}


def read(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _num(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def fmt(value, digits=3):
    value = _num(value)
    return "-" if value is None else ("%.*f" % (digits, value))


def plan_of(output, spec):
    plan = read(Path(output) / "plan.json", None)
    if plan:
        return plan
    try:
        import vicini_cv
        return vicini_cv.fallback_plan(spec)
    except Exception:
        return []


def own_target(item, spec):
    """Bersaglio del pannello di destra; per i controlli: D_late originale minore."""
    if item.get("target"):
        return item["target"]
    circuit = next((c for c in spec.get("circuits", []) if c["task"] == item.get("source_task")), None)
    if circuit is None:
        return None
    late = circuit.get("original_late", {})
    pairs = [(late.get("D_late_" + t), t) for t in sorted(spec.get("targets", {}))]
    pairs = [(d, t) for d, t in pairs if d is not None]
    return min(pairs)[1] if pairs else "sara_glut"


def collect(output, spec):
    output = Path(output)
    rows = []
    for item in plan_of(output, spec):
        folder = output / "tasks" / item["task"]
        status = read(folder / "status.json", {})
        analysis = read(folder / "analysis.json", {})
        identity = read(folder / "identity_report.json", {})
        pool = read(folder / "pool_result.json", {})
        m = analysis.get("measurements") or {}
        v42, orig = m.get("v42") or {}, m.get("originale") or {}
        f, fo = v42.get("features") or {}, orig.get("features") or {}
        late = analysis.get("late") or {}
        per = analysis.get("per_burst") or {}
        seeds = item.get("identity") or {}
        target = own_target(item, spec)
        state = status.get("state", "not_started")
        reason = status.get("reason")
        row = {"task": item["task"], "kind": item["kind"],
               "circuit": item.get("source_task") or ("reale " + str(item.get("target"))),
               "role": item.get("role", "reale" if item["kind"] == "real" else ""),
               "target": target or "", "replica": item.get("replica"),
               "random_seed": seeds.get("random_seed"), "batch_seed": seeds.get("batch_seed"),
               "state": state, "identity_ok": identity.get("ok") if item["kind"] != "real" else None,
               "pool_state": pool.get("state"),
               "technical_failure": state in TECHNICAL,
               "reason": "" if reason is None else str(reason)[:300],
               "n_bursts": (v42.get("burst") or {}).get("anchored"),
               "n_late": late.get("n_late"), "first_late_s": late.get("first_late_s"),
               "ibi_late": late.get("ibi_late"), "cv_late": late.get("cv_late"),
               "cv2_late": late.get("cv2_late"),
               "width": f.get("burst_width_mean"), "offset": f.get("burst_offset_time_mean"),
               "width_after20": per.get("width_after20"), "offset_after20": per.get("offset_after20"),
               "per_burst_check_ok": per.get("check_ok"),
               "ibi_whole": f.get("burst_interval_mean"), "cv_whole": f.get("burst_interval_cv"),
               "height": f.get("burst_peak_fr_mean"),
               "orig_ibi": fo.get("burst_interval_mean"), "orig_cv": fo.get("burst_interval_cv"),
               "orig_width": fo.get("burst_width_mean"), "orig_offset": fo.get("burst_offset_time_mean"),
               "orig_peaks": orig.get("detected"),
               "negative_rate_samples": (v42.get("rate") or {}).get("negative_samples"),
               "rate_min": (v42.get("rate") or {}).get("min"),
               "D_late_sara_glut": (analysis.get("D_late") or {}).get("sara_glut"),
               "D_late_ipsc_div20": (analysis.get("D_late") or {}).get("ipsc_div20")}
        row["D_late"] = row.get("D_late_" + target) if target else None
        rows.append(row)
    return rows


def summarize(rows, spec):
    rule = spec.get("outcome_rule") or {"irregular_threshold": 0.2, "metronome_threshold": 0.05,
                                        "min_seeds": 2}
    out = []
    for c in spec.get("circuits", []):
        mine = [r for r in rows if r["circuit"] == c["task"]]
        fresh = [r for r in mine if r["kind"] == "fresh"]
        original = next((r for r in mine if r["kind"] == "original"), {})
        cvs = [r["cv_late"] if r["state"] in md_definitive() else None for r in fresh]
        entry = {"circuit": c["task"], "role": c["role"], "target": own_target(
                     {"target": c["target"], "source_task": c["task"]}, spec),
                 "split": c["split"], "rank": c.get("rank"),
                 "planned_fresh": 3, "completed_fresh": sum(r["state"] in md_definitive() for r in fresh),
                 "cv_late_seeds": [_num(v) for v in cvs],
                 "label": md.outcome_label(cvs, rule) if fresh else "non valutabile",
                 "label_complete": bool(sum(_num(v) is not None for v in cvs) == 3),
                 "original_reference_cv_late": c.get("original_late", {}).get("cv_late"),
                 "original": {k: original.get(k) for k in STAT_KEYS}, "fresh": {}}
        for key in STAT_KEYS:
            values = [_num(r.get(key)) for r in fresh if r["state"] in md_definitive()]
            values = [v for v in values if v is not None]
            entry["fresh"][key] = {"n": len(values),
                                   "median": float(np.median(values)) if values else None,
                                   "min": min(values) if values else None,
                                   "max": max(values) if values else None}
        out.append(entry)
    return out


def md_definitive():
    return ("analyzed", "no_bursts_legitimate", "insufficient_bursts", "insufficient_statistic",
            "excluded_feature_domain", "early_stopped")


# --------------------------------------------------------------------- figure
def _spikes(path):
    path = Path(path)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        if "times" in z.files:
            return np.asarray(z["times"], float), np.asarray(z["units"], int)
        times, units = [], []
        for i, key in enumerate(z.files):
            values = np.asarray(z[key], float)
            times.append(values)
            units.append(np.full(len(values), i, dtype=int))
        return (np.concatenate(times), np.concatenate(units)) if times else (np.array([]), np.array([]))


def _trace(path):
    path = Path(path)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def _draw(ax_raster, ax_rate, spikes, trace, title, duration, late_s, color):
    for ax in (ax_raster, ax_rate):
        ax.axvspan(0, late_s, color="#d9d9d9", alpha=.55, lw=0, zorder=0)
        ax.set_xlim(0, duration)
    if spikes is None:
        ax_raster.text(.5, .5, "Spike non disponibili", ha="center", va="center",
                       transform=ax_raster.transAxes, fontsize=8)
    else:
        times, units = spikes
        ax_raster.scatter(times, units, s=3, color="#222222", marker="|", linewidths=.35,
                          rasterized=True)
        if len(units):
            ax_raster.set_ylim(-1, int(units.max()) + 1)
    ax_raster.set_title(title, fontsize=8, loc="left")
    ax_raster.set_xticks([])
    ax_raster.set_ylabel("unita", fontsize=7)
    if trace is None:
        ax_rate.text(.5, .5, "Rate non disponibile", ha="center", va="center",
                     transform=ax_rate.transAxes, fontsize=8)
    else:
        ax_rate.plot(trace["t"], trace["rate"], lw=.5, color=color, rasterized=True)
        bt = np.asarray(trace.get("burst_times", []), float)
        bh = np.asarray(trace.get("burst_heights", []), float)
        if len(bt):
            ax_rate.plot(bt, bh, "v", ms=3, color="#c0392b")
    ax_rate.set_ylabel("rate (Hz)", fontsize=7)
    for ax in (ax_raster, ax_rate):
        ax.tick_params(labelsize=6)


def circuit_figure(output, spec, circuit, rows, directory, plt):
    duration = float(spec.get("duration_s", 200.1))
    late_s = float(spec.get("late_window_start_s", 20.0))
    target = own_target({"target": circuit["target"], "source_task": circuit["task"]}, spec)
    tinfo = spec["targets"][target]
    real_spikes = _spikes(HERE / tinfo["spikes_file"])
    real_trace = _trace(Path(output) / "tasks" / ("reale_" + target) / "measurements/v42/rate_trace.npz")
    real_row = next((r for r in rows if r["task"] == "reale_" + target), {})
    mine = sorted([r for r in rows if r["circuit"] == circuit["task"]], key=lambda r: r["replica"])
    fig = plt.figure(figsize=(15, 3.0 * len(mine) + 1.2))
    grid = fig.add_gridspec(2 * len(mine), 2, height_ratios=[1.3, 1] * len(mine), hspace=.75,
                            wspace=.12, top=1 - 0.9 / (3.0 * len(mine) + 1.2), bottom=.05)
    for i, row in enumerate(mine):
        folder = Path(output) / "tasks" / row["task"]
        name = "seme originale" if row["kind"] == "original" else "seme nuovo %d" % row["replica"]
        title = "Simulazione, %s (%s/%s) - %s\nburst dopo 20 s = %s, CV dopo 20 s = %s, CV2 = %s, D_late = %s" % (
            name, row["random_seed"], row["batch_seed"], row["state"],
            row["n_late"] if row["n_late"] is not None else "-", fmt(row["cv_late"]),
            fmt(row["cv2_late"]), fmt(row["D_late"], 2))
        _draw(fig.add_subplot(grid[2 * i, 0]), fig.add_subplot(grid[2 * i + 1, 0]),
              _spikes(folder / "spikes_native.npz"), _trace(folder / "measurements/v42/rate_trace.npz"),
              title, duration, late_s, "#1f5f99")
        rtitle = "Registrazione reale: %s\nburst dopo 20 s = %s, CV dopo 20 s = %s" % (
            TARGET_NAME.get(target, target), real_row.get("n_late", "-"), fmt(real_row.get("cv_late")))
        _draw(fig.add_subplot(grid[2 * i, 1]), fig.add_subplot(grid[2 * i + 1, 1]),
              real_spikes, real_trace, rtitle, duration, late_s, "#8a3b12")
    fig.suptitle("%s - %s%s\nSinistra: simulazione (200 neuroni E); destra: registrazione reale. "
                 "Grigio = primi 20 s (esclusi dalle statistiche dopo 20 s); triangoli = burst ancorati v4.2."
                 % (circuit["task"], "vicino di " + TARGET_NAME.get(circuit["target"], "") if circuit["target"]
                    else "controllo metronomico", "" if circuit["target"] else
                    " (a destra il reale con D_late originale minore)"), fontsize=10)
    name = "FIGURE/%s_semi.png" % circuit["task"]
    fig.savefig(Path(output) / name, dpi=110)
    plt.close(fig)
    return name


def cv_figure(output, spec, summary, rows, plt):
    fig, ax = plt.subplots(figsize=(15, 5.8), constrained_layout=True)
    names = [s["circuit"] for s in summary]
    colors = {"sara_glut": "#c0392b", "ipsc_div20": "#2b6cb0"}
    for x, s in enumerate(summary):
        seeds = [v for v in s["cv_late_seeds"] if v is not None]
        ax.scatter([x + .08] * len(seeds), seeds, color="#1f5f99", s=28, zorder=3,
                   label="3 semi nuovi" if x == 0 else None)
        original = _num(s["original"].get("cv_late"))
        if original is not None:
            ax.scatter([x - .12], [original], marker="D", color="#e67e22", s=30, zorder=3,
                       label="seme originale (rimisurato)" if x == 0 else None)
        t = s["target"]
        if s["role"] != "controllo_metronomo" and t in spec.get("targets", {}):
            ax.hlines(spec["targets"][t]["cv_after20"], x - .4, x + .4, color=colors.get(t, "k"), lw=2)
    for t, color in colors.items():
        if t in spec.get("targets", {}):
            ax.plot([], [], color=color, lw=2, label="reale %s: %.3f" % (TARGET_NAME[t], spec["targets"][t]["cv_after20"]))
    rule = spec.get("outcome_rule", {})
    ax.axhline(rule.get("irregular_threshold", .2), color="k", ls="--", lw=.8)
    ax.axhline(rule.get("metronome_threshold", .05), color="k", ls=":", lw=.8)
    ax.set_xticks(range(len(names)))
    role = {"vicino": "vicino", "controllo_metronomo": "controllo"}
    short = {"sara_glut": "Sara", "ipsc_div20": "iPSC"}
    ax.set_xticklabels(["%s\n%s %s\n%s" % (s["circuit"].replace("riga_", "riga "),
                                           role.get(s["role"], s["role"]),
                                           short.get(s["target"], "") if s["role"] == "vicino" else "",
                                           s["label"].replace(" ", "\n", 1)) for s in summary], fontsize=7)
    ax.set_ylabel("CV degli intervalli fra burst dopo 20 s")
    ax.set_title("CV dopo 20 s per circuito. Tratteggio: 0,2 (irregolare); punteggiato: 0,05 (metronomo). "
                 "Etichetta sotto ogni circuito = regola fissata prima del lancio", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=.25)
    name = "FIGURE/cv_dopo20_riepilogo.png"
    fig.savefig(Path(output) / name, dpi=130)
    plt.close(fig)
    return name


def plots(output, spec, rows, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (Path(output) / "FIGURE").mkdir(exist_ok=True)
    images, errors = [], {}
    try:
        images.append(cv_figure(output, spec, summary, rows, plt))
    except Exception as exc:
        errors["riepilogo"] = type(exc).__name__ + ": " + str(exc)
    for circuit in spec.get("circuits", []):
        try:
            images.append(circuit_figure(output, spec, circuit, rows, Path(output) / "FIGURE", plt))
        except Exception as exc:
            errors[circuit["task"]] = type(exc).__name__ + ": " + str(exc)
            plt.close("all")
    return images, errors


# --------------------------------------------------------------------- testo
def write_csv(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


EXPLANATION = (
    "Domanda: i circuiti del training piu vicini a Sara e all'iPSC, quando le statistiche escludono "
    "i primi 20 s, hanno un ritmo irregolare perche la rete e fatta cosi oppure per caso, per il seme "
    "usato nella simulazione originale? Per rispondere, ogni circuito (stessi 28 parametri) e stato "
    "simulato di nuovo con tre coppie di semi nuove. Prima si e controllato che la misura riproduca "
    "esattamente i numeri del job 147140 sui raw originali e sui dati reali: solo se tutto coincide "
    "partono le nuove simulazioni. I 10 vicini sono stati scelti a posteriori (5 per Sara, 5 per "
    "l'iPSC); i 2 controlli sono circuiti molto regolari (metronomi) scelti con una regola fissa. "
    "La regola per l'etichetta e stata fissata prima: 'irregolare riproducibile' se il CV dopo 20 s e "
    "almeno 0,2 in almeno 2 semi nuovi su 3; 'metronomo' se e al massimo 0,05 in almeno 2 su 3; "
    "altrimenti 'dipende dal seme'. Tre semi descrivono la variabilita, non danno intervalli di "
    "confidenza ne p-value. D_late = somma di |log10(simulato/reale)| su IBI dopo 20 s, CV dopo 20 s, "
    "larghezza e offset (questi ultimi due su tutta la traccia, formule ufficiali).")


def generate(output, spec):
    output = Path(output)
    spec = spec or {"circuits": [], "targets": {}}
    rows = collect(output, spec)
    write_csv(output / "RISULTATI.csv", rows)
    summary = summarize(rows, spec)
    flat = []
    for s in summary:
        item = {"circuit": s["circuit"], "role": s["role"], "target": s["target"], "split": s["split"],
                "label": s["label"], "label_complete": s["label_complete"],
                "completed_fresh": s["completed_fresh"],
                "cv_seme1": s["cv_late_seeds"][0] if len(s["cv_late_seeds"]) > 0 else None,
                "cv_seme2": s["cv_late_seeds"][1] if len(s["cv_late_seeds"]) > 1 else None,
                "cv_seme3": s["cv_late_seeds"][2] if len(s["cv_late_seeds"]) > 2 else None,
                "cv_originale": s["original"].get("cv_late")}
        for key in STAT_KEYS:
            item[key + "_mediana"] = s["fresh"][key]["median"]
            item[key + "_min"] = s["fresh"][key]["min"]
            item[key + "_max"] = s["fresh"][key]["max"]
            item[key + "_originale"] = s["original"].get(key)
        flat.append(item)
    write_csv(output / "RIEPILOGO_CIRCUITI.csv", flat)
    status = read(output / "run_status.json", {})
    reproduction = read(output / "original_reproduction.json", {})
    counts = {}
    for row in rows:
        counts[row["state"]] = counts.get(row["state"], 0) + 1
    labels = {}
    for s in summary:
        labels[s["label"]] = labels.get(s["label"], 0) + 1
    try:
        images, plot_errors = plots(output, spec, rows, summary)
    except Exception as exc:
        images, plot_errors = [], {"tutte": type(exc).__name__ + ": " + str(exc)}
    json_safe.write_json(output / "figures_status.json", {"images": images, "errors": plot_errors})
    json_safe.write_json(output / "summary.json", {
        "planned_tasks": len(rows), "states": counts, "labels": labels, "circuits": summary,
        "targets": {k: {x: v[x] for x in ("ibi", "cv_after20", "width", "offset")}
                    for k, v in spec.get("targets", {}).items()},
        "reproduction_ok": {k: v.get("ok") for k, v in reproduction.items()},
        "selection_posthoc": True, "no_confidence_intervals_or_p_values": True,
        "run_state": status.get("state")})

    md_text = "# Vicini dopo 20 s: il ritmo irregolare si ripete con semi nuovi?\n\n" + EXPLANATION + "\n\n"
    md_text += "**Stato del job:** %s (codice %s).\n\n" % (status.get("state", "sconosciuto"), status.get("exit_code"))
    if reproduction:
        bad = [k for k, v in reproduction.items() if not v.get("ok")]
        md_text += ("**Riproduzione dei riferimenti:** %d su %d riprodotti esattamente.%s\n\n"
                    % (len(reproduction) - len(bad), len(reproduction),
                       (" Non riprodotti: " + ", ".join(bad) + ".") if bad else ""))
    else:
        md_text += "**Riproduzione dei riferimenti:** non eseguita.\n\n"
    md_text += "Esiti dei task: " + ", ".join("%s = %d" % kv for kv in sorted(counts.items())) + "\n\n"
    md_text += "| circuito | ruolo | bersaglio | CV dopo 20 s seme orig. | semi nuovi | etichetta | D_late mediana (min-max) |\n"
    md_text += "|---|---|---|---|---|---|---|\n"
    for s in summary:
        d = s["fresh"]["D_late"]
        md_text += "| %s | %s | %s | %s | %s | %s | %s (%s-%s) |\n" % (
            s["circuit"], s["role"], TARGET_NAME.get(s["target"], s["target"]) if s["role"] == "vicino"
            else "nessuno (D_late e figura verso " + TARGET_NAME.get(s["target"], str(s["target"])) + ")",
            fmt(s["original"].get("cv_late")), ", ".join(fmt(v) for v in s["cv_late_seeds"]) or "-",
            s["label"] + ("" if s["label_complete"] else " (semi incompleti)"),
            fmt(d["median"], 2), fmt(d["min"], 2), fmt(d["max"], 2))
    md_text += ("\nBersagli reali (v4.2): " + "; ".join(
        "%s: IBI %.4f s, CV dopo 20 s %.5f, larghezza %.5f s, offset %.5f s" % (
            TARGET_NAME.get(k, k), v["ibi"], v["cv_after20"], v["width"], v["offset"])
        for k, v in spec.get("targets", {}).items()) + ".\n\n")
    md_text += ("File: RISULTATI.csv (ogni task, 50 righe), RIEPILOGO_CIRCUITI.csv (mediana, min, max "
                "fra i 3 semi nuovi e valore del seme originale), summary.json, original_reproduction.json, "
                "FIGURE/. I rate negativi restano a segno (colonne negative_rate_samples e rate_min).\n")
    if status.get("reason"):
        md_text += "\n## Errore\n\n```\n" + str(status["reason"])[-4000:] + "\n```\n"
    if plot_errors:
        md_text += "\nFigure non complete: " + json.dumps(plot_errors) + "\n"
    (output / "RAPPORTO.md").write_text(md_text, encoding="utf-8", newline="\n")

    headers = ["circuit", "role", "target", "label", "cv_originale", "cv_seme1", "cv_seme2", "cv_seme3",
               "n_late_mediana", "ibi_late_mediana", "cv2_late_mediana", "width_mediana",
               "offset_mediana", "D_late_mediana", "D_late_min", "D_late_max"]
    table = "<table><tr>" + "".join("<th>" + html.escape(h) + "</th>" for h in headers) + "</tr>"
    for item in flat:
        cls = {"irregolare riproducibile": "irr", "metronomo": "met"}.get(item["label"], "dip")
        table += "<tr class='%s'>" % cls + "".join(
            "<td>" + html.escape(fmt(item[h]) if isinstance(item[h], float) else str(item[h])) + "</td>"
            for h in headers) + "</tr>"
    table += "</table>"
    warn = ""
    if status.get("state") != "complete":
        warn = ("<p class='warn'>Job non completo (%s): i risultati presenti sono parziali. "
                "Leggere RAPPORTO.md e run_status.json.</p>" % html.escape(str(status.get("state"))))
    body = "<h1>Vicini dopo 20 s: ritmo irregolare riproducibile?</h1>" + warn
    body += "<p>" + html.escape(EXPLANATION) + "</p>" + table
    body += "<pre>" + html.escape(md_text) + "</pre>"
    for image in images:
        body += '<figure><img alt="%s" src="%s"><figcaption>%s</figcaption></figure>' % (
            html.escape(image), html.escape(image), html.escape(image))
    (output / "APRI_QUI.html").write_text(
        '<!doctype html><html lang="it"><head><meta charset="utf-8"><title>Vicini CV dopo 20 s</title>'
        '<style>body{font:15px sans-serif;margin:24px;max-width:1500px}img{max-width:100%}'
        'table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:4px}'
        'th{background:#eee}tr.irr{background:#fdecea}tr.met{background:#eaf2fb}'
        '.warn{background:#fde8e8;padding:12px}pre{white-space:pre-wrap;font-size:12px}</style>'
        '</head><body>' + body + '</body></html>\n', encoding="utf-8", newline="\n")
    return rows


def archive(output, spec=None):
    output = Path(output).resolve()
    name = (spec or {}).get("archive_name", "report_vicini_cv_dopo20.tar.gz")
    target = output / name
    temp = output / (name + ".tmp")
    with tarfile.open(temp, "w:gz") as tar:
        for path in sorted(output.rglob("*")):
            relative = path.relative_to(output)
            if path.is_symlink() or not path.is_file():
                continue
            if path in (target, temp) or relative.name == "execution.lock":
                continue
            if any(x in relative.parts for x in ("cython_cache", "matplotlib_cache", "__pycache__")):
                continue
            if path.suffix in (".pickle", ".pyc") or path.name.endswith(".tmp"):
                continue
            if path.name == "spikes_native.npz":
                continue
            if relative.parts[-2:] == ("originale", "rate_trace.npz"):
                continue  # identica al rate v4.2 (verificato da measure_both)
            tar.add(path, arcname=str(Path(ROOT_NAME) / relative), recursive=False)
    temp.replace(target)
    return target
