"""Report descrittivo completo; raw grandi mantenuti soltanto su HPC."""
import csv
import html
import json
from pathlib import Path
import tarfile

import numpy as np
import cohort_task
import json_safe


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def collect(output, spec):
    output = Path(output)
    plan = read(output/"plan.json", [])
    rows = []
    for task in plan:
        folder = output/"tasks"/task["task"]
        status = read(folder/"status.json", {})
        analysis = read(folder/"analysis.json", {})
        identity = read(folder/"identity_report.json", {})
        pool = read(folder/"pool_result.json", {})
        c = next(c for c in spec["circuits"] if c["task"] == task["source_task"])
        values = analysis.get("features") or {}
        state = status.get("state", "not_started")
        row = {"task": task["task"], "condition": task["condition"],
               "replica": task["replica"], "state": state,
               "identity_ok": identity.get("ok"),
               "pool_state": pool.get("state"),
               "reason": status.get("reason", "non avviato" if not status else ""),
               "anchors": (analysis.get("burst") or {}).get("anchored"),
               "frequency_per_min": (analysis.get("burst") or {}).get("frequency_per_min"),
               "technical_failure": state in cohort_task.TECHNICAL_FAILURES,
               "definitive": state in cohort_task.DEFINITIVE_OUTCOMES}
        pairs = [(values.get(f), c["target"]["features"][f]) for f in spec["feature_order"]]
        valid = all(v is not None and np.isfinite(float(v)) and float(v) > 0
                    for v, _ in pairs)
        for name, (value, target) in zip(spec["feature_order"], pairs):
            row[name] = value
            row[name+"_target"] = target
            row[name+"_ratio"] = float(value)/target if value is not None else None
        row["distance_log10_standardized"] = float(np.linalg.norm(
            np.log10([float(v)/t for v,t in pairs])/spec["training_log10_std"])) if valid else None
        rows.append(row)
    return rows


def plots(output, spec, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    images = []
    directory = output/"FIGURE"
    directory.mkdir(exist_ok=True)
    for circuit in spec["circuits"]:
        label = circuit["target"]["label"]
        selected = [r for r in rows if r["task"].startswith(circuit["task"]+"_")]
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        for index, (axis, feature) in enumerate(zip(axes.flat, spec["feature_order"])):
            axis.axhline(1, color="black", linestyle="--", label="Dato reale")
            for row in selected:
                value = row[feature+"_ratio"]
                if value is not None and value > 0:
                    axis.scatter(row["replica"], value, color="#236b9b" if row["replica"] else "#b36417")
                else:
                    axis.text(row["replica"], .05, row["state"], rotation=90,
                              transform=axis.get_xaxis_transform(), fontsize=7)
            axis.set_yscale("log")
            axis.set_xticks(range(4), ["Raw originale", "Seme 1", "Seme 2", "Seme 3"])
            axis.set_title(feature)
            axis.set_ylabel("Statistica simulata / dato reale")
            axis.grid(alpha=.25)
        fig.suptitle(circuit["target"]["condition_provisional"]+": stesso circuito, semi diversi")
        name = label+"_statistiche.png"
        fig.savefig(directory/name, dpi=150)
        plt.close(fig)
        images.append("FIGURE/"+name)
        # I tempi reali vengono riportati a inizio finestra: non si allineano singoli burst.
        fig, axes = plt.subplots(5, 1, figsize=(13, 10), constrained_layout=True)
        real_path = output/"real"/label/"block04_rate_trace.npz"
        sources = [("Dato reale - "+label, real_path)] + [
            (("Raw originale" if r["replica"] == 0 else "Replica seme %d" % r["replica"])+
             " | "+r["state"], output/"tasks"/r["task"]/"rate_trace.npz") for r in selected]
        for axis, (title, path) in zip(axes, sources):
            if path.is_file():
                with np.load(path, allow_pickle=False) as data:
                    t, rate = data["t"], data["rate"]
                    shift = float(t[0])
                    axis.plot(t-shift, rate, lw=.65, color="#333333")
                    if "burst_times" in data:
                        axis.scatter(data["burst_times"]-shift, data["burst_heights"], s=12, color="#c56b17")
                axis.set_xlim(0, spec["duration_s"])
                axis.set_ylabel("Rate")
            else:
                axis.text(.5,.5,"Traccia non disponibile: vedere stato e log", ha="center", transform=axis.transAxes)
            axis.set_title(title, fontsize=9)
        axes[-1].set_xlabel("Secondi dall'inizio della finestra (200.1 s)")
        fig.suptitle("Assi verticali indipendenti; ampiezza non condizionata; marcatori = ancore")
        name = label+"_tracce.png"
        fig.savefig(directory/name, dpi=150)
        plt.close(fig)
        images.append("FIGURE/"+name)
    return images


def generate(output, spec):
    output = Path(output)
    rows = collect(output, spec)
    if rows:
        with (output/"RISULTATI.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    # Range tra semi e mediana: tre repliche NON stimano un CI biologico.
    summary = []
    for c in spec["circuits"]:
        fresh = [r for r in rows if r["condition"] == c["target"]["condition_provisional"] and r["replica"] > 0]
        for f in spec["feature_order"]:
            v = [float(r[f]) for r in fresh if r["state"] == "analyzed" and r[f] is not None and np.isfinite(float(r[f]))]
            summary.append({"condition": c["target"]["condition_provisional"], "feature": f,
                "planned": 3, "analyzed": len(v), "real": c["target"]["features"][f],
                "median": float(np.median(v)) if v else None,
                "min": min(v) if v else None, "max": max(v) if v else None})
    json_safe.write_json(output/"summary.json", {"planned_tasks": 8, "rows": rows,
        "fresh_seed_descriptive_ranges": summary, "selection_posthoc": True,
        "not_biological_confidence_intervals": True})
    plot_error = None
    try:
        images = plots(output, spec, rows)
    except Exception as exc:
        images = []
        plot_error = type(exc).__name__+": "+str(exc)
    json_safe.write_json(output/"figures_status.json", {"images": images, "error": plot_error})
    status = read(output/"run_status.json", {})
    comparison = read(output/"original_reproduction.json", {})
    counts = {}
    for row in rows:
        counts[row["state"]] = counts.get(row["state"], 0)+1
    explanation = ("Due circuiti scelti a posteriori per vicinanza alle quattro statistiche di CGP e Bic. "
        "Prima due rianalisi dei raw originali, poi tre semi nuovi per circuito. Nessun riaddestramento. "
        "La riproduzione del raw verifica la misura; le repliche esplorano la sensibilita ai semi. "
        "Tutti gli otto task restano nel censimento, inclusi stop precoci, assenza di burst e guasti. "
        "Le statistiche possono essere calcolabili senza garantire che ogni burst sia corretto. "
        "Tre repliche e un circuito per condizione non dimostrano effetti farmacologici, accuratezza "
        "generale o impossibilita del modello. Il campo condition resta provvisorio.")
    md = "# Verifica mirata dei vicini\n\n"+explanation+"\n\n"
    md += "Stato job: "+status.get("state", "unknown")+". Esiti: "+json.dumps(counts)+"\n\n"
    md += "Rianalisi originali: "+json.dumps({k:v.get("ok") for k,v in comparison.items()})+"\n\n"
    md += "RISULTATI.csv: dati di ogni task; summary.json: mediana e range tra semi, con denominatore.\n"
    if status.get("reason"): md += "\nErrore:\n```\n"+str(status["reason"])+"\n```\n"
    if plot_error: md += "\nFigure non complete: "+plot_error+"\n"
    (output/"RAPPORTO.md").write_text(md, encoding="utf-8", newline="\n")
    headers = ["task", "state", "anchors", "frequency_per_min"]+spec["feature_order"]+["distance_log10_standardized"]
    table = "<table><tr>"+"".join("<th>"+html.escape(x)+"</th>" for x in headers)+"</tr>"
    for row in rows:
        table += "<tr>"+"".join("<td>"+html.escape(str(row.get(x)))+"</td>" for x in headers)+"</tr>"
    table += "</table>"
    body = "<h1>Due circuiti, tre semi nuovi ciascuno</h1><p>"+html.escape(explanation)+"</p>"
    body += "<pre>"+html.escape(md)+"</pre>"+table
    for image in images: body += '<img alt="Confronto" src="'+image+'">'
    (output/"APRI_QUI.html").write_text('<!doctype html><html lang="it"><meta charset="utf-8">'
        '<title>Verifica vicini</title><style>body{font:16px sans-serif;margin:30px}img{max-width:100%}'
        'table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:5px}'
        'pre{white-space:pre-wrap}th{background:#eee}</style>'+body+'</html>\n', encoding="utf-8", newline="\n")
    return rows


def archive(output):
    output = Path(output).resolve()
    archive_path = output/"report_verifica_vicini_pilota.tar.gz"
    temp = output/(archive_path.name+".tmp")
    with tarfile.open(temp, "w:gz") as tar:
        for path in sorted(output.rglob("*")):
            relative = path.relative_to(output)
            if path.is_symlink() or not path.is_file(): continue
            if path in (archive_path, temp) or relative.name == "execution.lock": continue
            if any(x in relative.parts for x in ("cython_cache", "matplotlib_cache", "__pycache__")): continue
            if path.suffix in (".pickle", ".pyc") or path.name.endswith(".tmp"): continue
            tar.add(path, arcname=str(Path("verifica_vicini_pilota_v1")/relative), recursive=False)
    temp.replace(archive_path)
    return archive_path
