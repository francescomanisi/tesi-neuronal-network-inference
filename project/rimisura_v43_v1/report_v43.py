"""Report in italiano semplice; prodotto anche su errore e con risultati parziali. I raw restano sull'HPC.

Il report legge ogni task dai suoi file (status.json, analysis.json, pool_result.json): un job interrotto
mostra i task gia misurati e chiama "non avviato" solo quelli senza alcun file.
"""
import csv
import html
import json
from pathlib import Path
import tarfile

import numpy as np

import json_safe
import misure_dopo20 as md

HERE = Path(__file__).resolve().parent
ROOT_NAME = "rimisura_v43_v1"
DETS = ("v42", "v43")
DET_NAME = {"v42": "v4.2", "v43": "v4.3"}
TARGET_NAME = {"sara_glut": "Sara Glutamate", "ipsc_div20": "iPSC DIV20"}
TARGET_SHORT = {"sara_glut": "Sara", "ipsc_div20": "iPSC"}
TECHNICAL = ("raw_sha_mismatch", "raw_missing", "seed_mismatch", "memory_limit_exceeded",
             "timeout_review_required", "crash_review_required", "interrupted", "simulation_error",
             "simulator_empty_return", "duration_mismatch", "duration_contract_mismatch", "missing_features",
             "reuse_mismatch", "observation_error")
SHORT_LABEL = {"irregolare riproducibile": "irregolare", "metronomo": "metronomo", "dipende dal seme": "dipende",
               "non valutabile": "n.v."}
COLORS = {"both": "#c0392b", "removed": "#e67e22", "added": "#2b6cb0"}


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
        import rimisura
        return rimisura.fallback_plan(spec)
    except Exception:
        return []


def folder_of(output, item):
    return Path(output) / ("fase%d" % int(item.get("phase", 1))) / item["task"]


def task_state(folder):
    """Stato dai file del task (lettura dei risultati parziali, mai 'non avviato' se c'e un file)."""
    status = read(folder / "status.json", {}) or {}
    analysis = read(folder / "analysis.json", {}) or {}
    pool = read(folder / "pool_result.json", {}) or {}
    state = status.get("state")
    if analysis.get("state") == "analyzed" and analysis.get("detectors"):
        state = "analyzed"  # misura scritta per intero anche se lo status non e stato aggiornato
    if state is None:
        state = analysis.get("state") or ({"ok": "finished_without_status"}.get(pool.get("state"), pool.get("state"))
                                          if pool else None) or "not_started"
    return state, status, analysis, pool


# --------------------------------------------------------------------- fase 1
def real_targets_v43(output, spec, plan):
    """Bersagli reali rimisurati con v4.3 (stesse definizioni dei bersagli v4.2 del job 147745)."""
    out = {}
    for item in plan:
        if item.get("phase") != 1 or item.get("kind") != "real":
            continue
        state, _, analysis, _ = task_state(folder_of(output, item))
        d = ((analysis.get("detectors") or {}).get("v43")) if state == "analyzed" else None
        if not d:
            continue
        f = d.get("features") or {}
        values = {"ibi": f.get("burst_interval_mean"), "cv_after20": (d.get("late") or {}).get("cv_late"),
                  "width": f.get("burst_width_mean"), "offset": f.get("burst_offset_time_mean")}
        if all(_num(v) is not None for v in values.values()):
            out[item["target"]] = values
    return out


def own_target(item, spec):
    circuit = next((c for c in spec.get("circuits", []) if c["task"] == item.get("circuit")), None)
    if circuit is not None:
        return circuit.get("figure_target") or circuit.get("target")
    return item.get("target")


def gate_info(output, spec, plan):
    """Esito del controllo di riproduzione; ricalcolato dai file se il coordinatore non l'ha scritto."""
    stored = read(Path(output) / "fase1_riproduzione.json", None)
    first = [x for x in plan if x.get("phase") == 1]
    if stored is None:
        try:
            import rimisura
            stored = rimisura.reproduction(output, spec, first)
            source = "ricalcolato dal report (coordinatore interrotto)"
        except Exception as exc:
            stored, source = {}, "non calcolabile: " + type(exc).__name__
    else:
        source = "fase1_riproduzione.json"
    complete = len(stored) == len(first) and len(first) > 0
    all_ok = complete and all(v.get("ok") for v in stored.values())
    failed = complete and not all_ok
    return {"per_task": {k: bool(v.get("ok")) for k, v in stored.items()}, "complete": complete,
            "ok": all_ok, "failed": failed, "source": source,
            "problems": {k: v.get("problems") for k, v in stored.items() if not v.get("ok")}}


def det_fields(prefix, d, target, targets43):
    d = d or {}
    late, f, per = d.get("late") or {}, d.get("features") or {}, d.get("per_burst") or {}
    row = {prefix + "_state": d.get("state"), prefix + "_n_bursts": d.get("anchored"),
           prefix + "_n_late": late.get("n_late"), prefix + "_ibi_late": late.get("ibi_late"),
           prefix + "_cv_late": late.get("cv_late"), prefix + "_cv2_late": late.get("cv2_late"),
           prefix + "_width": f.get("burst_width_mean"), prefix + "_offset": f.get("burst_offset_time_mean"),
           prefix + "_width_after20": per.get("width_after20"), prefix + "_offset_after20": per.get("offset_after20"),
           prefix + "_height": f.get("burst_peak_fr_mean"),
           prefix + "_ibi_whole": f.get("burst_interval_mean"), prefix + "_cv_whole": f.get("burst_interval_cv"),
           prefix + "_D_late_sara_glut": (d.get("D_late") or {}).get("sara_glut"),
           prefix + "_D_late_ipsc_div20": (d.get("D_late") or {}).get("ipsc_div20"),
           prefix + "_times_s": ";".join("%.3f" % t for t in d.get("times_s") or []),
           prefix + "_heights": ";".join("%.3f" % h for h in d.get("heights") or [])}
    row[prefix + "_D_late"] = row.get(prefix + "_D_late_" + target) if target else None
    t43 = targets43.get(target) if target else None
    row[prefix + "_D_late_vs_reale_v43"] = (md.d_late(late.get("ibi_late"), late.get("cv_late"),
                                                      f.get("burst_width_mean"), f.get("burst_offset_time_mean"), t43)
                                            if t43 else None)
    return row


def collect_phase1(output, spec, plan, gate, targets43):
    rows = []
    for item in [x for x in plan if x.get("phase") == 1]:
        state, status, analysis, pool = task_state(folder_of(output, item))
        target = own_target(item, spec)
        dets = analysis.get("detectors") or {}
        ok = gate["per_task"].get(item["task"])
        usable43 = bool(ok) and not gate["failed"]
        cmp_ = analysis.get("events_comparison") or {}
        row = {"task": item["task"], "kind": item["kind"],
               "circuit": item.get("circuit") or ("reale " + str(item.get("target"))),
               "role": item.get("role") or "", "target": target or "", "replica": item.get("replica"),
               "random_seed": item.get("random_seed"), "batch_seed": item.get("batch_seed"),
               "state": state, "technical_failure": state in TECHNICAL, "pool_state": pool.get("state"),
               "reason": "" if status.get("reason") is None else str(status.get("reason"))[:300],
               "reproduction_ok": ok, "v43_usable": usable43, "peak_rss_mb": status.get("peak_rss_mb"),
               "wall_seconds": status.get("wall_seconds")}
        row.update(det_fields("v42", dets.get("v42"), target, targets43))
        row.update(det_fields("v43", dets.get("v43") if usable43 else None, target, targets43))
        row.update({"n_removed_by_v43": cmp_.get("n_removed") if usable43 else None,
                    "n_added_by_v43": cmp_.get("n_added") if usable43 else None,
                    "removed_times_s": ";".join("%.3f" % t for t in cmp_.get("removed_times_s") or []) if usable43 else "",
                    "removed_heights": ";".join("%.3f" % h for h in cmp_.get("removed_heights") or []) if usable43 else "",
                    "added_times_s": ";".join("%.3f" % t for t in cmp_.get("added_times_s") or []) if usable43 else "",
                    "added_heights": ";".join("%.3f" % h for h in cmp_.get("added_heights") or []) if usable43 else "",
                    "median_height_v42": cmp_.get("median_height_v42"),
                    "removed_small_height_fraction": cmp_.get("removed_small_height_fraction") if usable43 else None})
        rows.append(row)
    return rows


def summarize_circuits(rows, spec):
    rule = spec.get("outcome_rule") or {"irregular_threshold": 0.2, "metronome_threshold": 0.05, "min_seeds": 2}
    out = []
    for c in spec.get("circuits", []):
        mine = [r for r in rows if r["circuit"] == c["task"]]
        fresh = sorted([r for r in mine if r["kind"] == "fresh"], key=lambda r: r["replica"] or 0)
        original = next((r for r in mine if r["kind"] == "original"), {})
        entry = {"circuit": c["task"], "role": c["role"], "target": c.get("figure_target") or c.get("target"),
                 "split": c.get("split"), "rank": c.get("rank")}
        for det in DETS:
            cvs = [_num(r.get(det + "_cv_late")) if r["state"] == "analyzed" else None for r in fresh]
            entry[det + "_cv_seeds"] = cvs
            entry[det + "_cv_original"] = _num(original.get(det + "_cv_late"))
            entry[det + "_label"] = md.outcome_label(cvs, rule) if fresh else "non valutabile"
            entry[det + "_label_complete"] = sum(v is not None for v in cvs) == 3
            d = [_num(r.get(det + "_D_late")) for r in fresh]
            d = [v for v in d if v is not None]
            entry[det + "_D_late_median"] = float(np.median(d)) if d else None
            entry[det + "_D_late_min"] = min(d) if d else None
            entry[det + "_D_late_max"] = max(d) if d else None
            d3 = [_num(r.get(det + "_D_late_vs_reale_v43")) for r in fresh]
            d3 = [v for v in d3 if v is not None]
            entry[det + "_D_late_vs_reale_v43_median"] = float(np.median(d3)) if d3 else None
        entry["removed_total"] = sum(int(r.get("n_removed_by_v43") or 0) for r in mine)
        entry["added_total"] = sum(int(r.get("n_added_by_v43") or 0) for r in mine)
        out.append(entry)
    return out


# --------------------------------------------------------------------- fase 2
def collect_phase2(output, spec, plan, gate2_ok):
    try:
        rows_info = read(HERE / spec["phase2"]["rows_file"], []) or []
    except Exception:
        rows_info = []
    items = {x["task"]: x for x in plan if x.get("phase") == 2}
    out = []
    for r in rows_info:
        item = items.get(r["task"], {"task": r["task"], "phase": 2})
        state, status, analysis, pool = task_state(folder_of(output, item))
        if r.get("missing"):
            state = "raw_mancante_147140"
        ref = (r.get("reference") or {}).get("v42") or {}
        late42 = md.late_stats(ref.get("times_s") or []) if ref else {}
        d43 = ((analysis.get("detectors") or {}).get("v43")) if (state == "analyzed" and gate2_ok) else None
        cmp_ = analysis.get("events_comparison") or {}
        row = {"task": r["task"], "row_id": r["row_id"], "split": r["split"], "gate_row": bool(item.get("gate")),
               "order": item.get("order"), "state": state, "technical_failure": state in TECHNICAL,
               "reason": "" if status.get("reason") is None else str(status.get("reason"))[:200],
               "peak_rss_mb": status.get("peak_rss_mb"), "wall_seconds": status.get("wall_seconds"),
               "v42_state": ref.get("state"), "v42_n_bursts": ref.get("anchored"),
               "v42_n_late": late42.get("n_late"), "v42_ibi_late": late42.get("ibi_late"),
               "v42_cv_late": late42.get("cv_late"), "v42_cv2_late": late42.get("cv2_late"),
               "v42_width": (ref.get("features") or {}).get("burst_width_mean"),
               "v42_offset": (ref.get("features") or {}).get("burst_offset_time_mean")}
        if d43:
            late, f = d43.get("late") or {}, d43.get("features") or {}
            per = d43.get("per_burst") or {}
            row.update({"v43_state": d43.get("state"), "v43_n_bursts": d43.get("anchored"),
                        "v43_n_late": late.get("n_late"), "v43_ibi_late": late.get("ibi_late"),
                        "v43_cv_late": late.get("cv_late"), "v43_cv2_late": late.get("cv2_late"),
                        "v43_width": f.get("burst_width_mean"), "v43_offset": f.get("burst_offset_time_mean"),
                        "v43_width_after20": per.get("width_after20"), "v43_offset_after20": per.get("offset_after20"),
                        "v43_height": f.get("burst_peak_fr_mean"),
                        "v43_times_s": ";".join("%.3f" % t for t in d43.get("times_s") or []),
                        "n_removed_by_v43": cmp_.get("n_removed"), "n_added_by_v43": cmp_.get("n_added"),
                        "removed_small_height_fraction": cmp_.get("removed_small_height_fraction")})
        else:
            row.update({k: None for k in ("v43_state", "v43_n_bursts", "v43_n_late", "v43_ibi_late", "v43_cv_late",
                                          "v43_cv2_late", "v43_width", "v43_offset", "v43_width_after20",
                                          "v43_offset_after20", "v43_height", "n_removed_by_v43", "n_added_by_v43",
                                          "removed_small_height_fraction")})
            row["v43_times_s"] = ""
        row["_theta"] = r.get("theta")
        row["_times42"] = ref.get("times_s") or []
        row["_features42"] = ref.get("features") or {}
        row["_times43"] = d43.get("times_s") if d43 else None
        row["_features43"] = d43.get("features") if d43 else None
        out.append(row)
    return out


def analyse_phase2(rows2, spec, targets43):
    import analisi_fase2 as af
    p = spec["phase2"]
    thr_i, thr_m, min_late = p["cv_irregular_threshold"], p["cv_metronome_threshold"], p["min_late_bursts"]

    def inputs(det, subset=None):
        out = []
        for r in rows2:
            if subset is not None and r["task"] not in subset:
                continue
            times = r["_times42"] if det == "v42" else r["_times43"]
            if times is None:
                continue
            out.append(dict(task=r["task"], theta=r["_theta"], split=r["split"], times_s=times,
                            features=r["_features42"] if det == "v42" else r["_features43"]))
        return af.late_rows(out, min_late)
    done43 = {r["task"] for r in rows2 if r["_times43"] is not None}
    measured = {r["task"] for r in rows2 if r["state"] != "raw_mancante_147140"}
    rows42, rows43 = inputs("v42"), inputs("v43")
    rows42_same = inputs("v42", done43)
    result = {"n_righe_misurate_147140": len(measured), "n_righe_v43": len(done43),
              "completa": len(done43) == len(measured),
              "cv": {"v42_tutte": af.cv_counts(rows42, thr_i, thr_m), "v42_stesse_righe_v43": af.cv_counts(rows42_same, thr_i, thr_m),
                     "v43": af.cv_counts(rows43, thr_i, thr_m)},
              "vicini": {}, "auc": {}}
    k = p["top_k"]
    for tid, target in spec.get("targets", {}).items():
        result["vicini"][tid] = {"v42_bersaglio_v42": af.neighbours(rows42, target, k),
                                 "v43_bersaglio_v42": af.neighbours(rows43, target, k),
                                 "v43_bersaglio_v43": af.neighbours(rows43, targets43[tid], k) if tid in targets43 else []}
    boot = p["bootstrap"]
    result["auc"]["v43"] = af.parameter_auc(rows43, thr_i, thr_m, boot["n"], boot["seed"])
    result["auc"]["v42"] = af.parameter_auc(rows42, thr_i, thr_m, boot["n"], boot["seed"])
    result["_cv_values"] = {"v42": [r["cv_late"] for r in rows42], "v43": [r["cv_late"] for r in rows43],
                            "v42_same": [r["cv_late"] for r in rows42_same]}
    return result


# --------------------------------------------------------------------- figure
def _trace(path):
    path = Path(path)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def _rate_panel(ax, trace, analysis, title, duration, late_s, show_v43):
    ax.axvspan(0, late_s, color="#d9d9d9", alpha=.55, lw=0, zorder=0)
    ax.set_xlim(0, duration)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 2000)
    if trace is None:
        ax.text(.5, .5, "Rate non disponibile", ha="center", va="center", transform=ax.transAxes, fontsize=8)
    else:
        ax.plot(trace["t"], np.clip(trace["rate"], 0.05, None), lw=.45, color="#333333", rasterized=True)
    cmp_ = (analysis or {}).get("events_comparison") or {}
    dets = (analysis or {}).get("detectors") or {}
    groups = []
    if show_v43 and cmp_:
        groups = [("both", cmp_.get("both_times_s"), cmp_.get("both_heights"), "trovati da entrambi"),
                  ("removed", cmp_.get("removed_times_s"), cmp_.get("removed_heights"), "solo v4.2 (tolti da v4.3)"),
                  ("added", cmp_.get("added_times_s"), cmp_.get("added_heights"), "solo v4.3 (aggiunti)")]
    elif dets.get("v42"):
        groups = [("both", dets["v42"].get("times_s"), dets["v42"].get("heights"), "burst v4.2")]
    for key, times, heights, label in groups:
        times = np.asarray(times or [], float)
        heights = np.asarray(heights or [], float)
        if len(times) and len(heights) == len(times):
            ax.plot(times, np.clip(heights, 0.05, 2000) * 1.6, "v", ms=4.5, color=COLORS[key], label=label,
                    markeredgecolor="white", markeredgewidth=.3)
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_ylabel("rate (Hz)", fontsize=7)
    ax.tick_params(labelsize=6)


def _cv_title(row):
    return "CV dopo 20 s: v4.2 = %s, v4.3 = %s" % (fmt(row.get("v42_cv_late")), fmt(row.get("v43_cv_late")))


def circuit_figure(output, spec, circuit, rows, summary, plt):
    duration = float(spec.get("duration_s", 200.1))
    late_s = float(spec.get("late_window_start_s", 20.0))
    mine = sorted([r for r in rows if r["circuit"] == circuit["task"]], key=lambda r: r["replica"] or 0)
    height = 2.3 * len(mine) + 1.4
    fig, axes = plt.subplots(len(mine), 1, figsize=(14, height), sharex=True, squeeze=False)
    fig.subplots_adjust(top=1 - 1.15 / height, bottom=0.55 / height, left=.055, right=.99, hspace=.42)
    for ax, row in zip(axes[:, 0], mine):
        folder = Path(output) / "fase1" / row["task"]
        analysis = read(folder / "analysis.json", {})
        name = "seme originale" if row["kind"] == "original" else "seme nuovo %s" % row["replica"]
        title = "%s (%s/%s) - %s. %s; tolti da v4.3: %s, aggiunti: %s" % (
            name, row["random_seed"], row["batch_seed"], row["state"], _cv_title(row),
            row.get("n_removed_by_v43") if row.get("n_removed_by_v43") is not None else "-",
            row.get("n_added_by_v43") if row.get("n_added_by_v43") is not None else "-")
        _rate_panel(ax, _trace(folder / "measurements/v42/rate_trace.npz"), analysis, title, duration, late_s,
                    row.get("v43_usable"))
    axes[-1, 0].set_xlabel("tempo (s)", fontsize=8)
    handles, labels = [], []
    for ax in axes[:, 0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    if handles:
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.99, 1 - 0.62 / height), fontsize=7, ncol=3)
    s = next((x for x in summary if x["circuit"] == circuit["task"]), {})
    role = ("vicino di " + TARGET_NAME.get(circuit.get("target"), "")) if circuit.get("target") else "controllo metronomico"
    fig.suptitle("%s - %s. Etichetta (3 semi nuovi): v4.2 = %s; v4.3 = %s\nRate di popolazione (200 neuroni E, "
                 "scala log); grigio = primi 20 s; triangoli: rosso = trovato da entrambi, arancio = solo v4.2 "
                 "(tolto da v4.3), blu = solo v4.3" % (circuit["task"], role, s.get("v42_label", "-"),
                                                        s.get("v43_label", "-")), fontsize=9, x=.01, y=.995, ha="left")
    name = "FIGURE/fase1_%s.png" % circuit["task"]
    fig.savefig(Path(output) / name, dpi=110)
    plt.close(fig)
    return name


def real_figure(output, spec, rows, plt):
    reals = [r for r in rows if r["kind"] == "real"]
    if not reals:
        return None
    height = 2.4 * len(reals) + 1.1
    fig, axes = plt.subplots(len(reals), 1, figsize=(14, height), squeeze=False)
    fig.subplots_adjust(top=1 - 0.8 / height, bottom=0.55 / height, left=.055, right=.99, hspace=.42)
    for ax, row in zip(axes[:, 0], reals):
        folder = Path(output) / "fase1" / row["task"]
        title = "%s (registrazione reale). %s; tolti da v4.3: %s, aggiunti: %s" % (
            TARGET_NAME.get(row["target"], row["target"]), _cv_title(row),
            row.get("n_removed_by_v43") if row.get("n_removed_by_v43") is not None else "-",
            row.get("n_added_by_v43") if row.get("n_added_by_v43") is not None else "-")
        _rate_panel(ax, _trace(folder / "measurements/v42/rate_trace.npz"), read(folder / "analysis.json", {}),
                    title, float(spec.get("duration_s", 200.1)), 20.0, row.get("v43_usable"))
    axes[-1, 0].set_xlabel("tempo (s)", fontsize=8)
    fig.suptitle("Bersagli reali misurati con v4.2 e v4.3 (stessa misura; rosso entrambi, arancio solo v4.2, blu solo v4.3)",
                 fontsize=9, x=.01, y=.99, ha="left")
    name = "FIGURE/fase1_reali.png"
    fig.savefig(Path(output) / name, dpi=110)
    plt.close(fig)
    return name


def cv_figure(output, spec, summary, targets43, plt):
    fig, ax = plt.subplots(figsize=(17, 6.5), constrained_layout=True)
    colors = {"sara_glut": "#c0392b", "ipsc_div20": "#2b6cb0"}
    for x, s in enumerate(summary):
        pairs = list(zip(s["v42_cv_seeds"], s["v43_cv_seeds"])) + [(s["v42_cv_original"], s["v43_cv_original"])]
        for i, (a, b) in enumerate(pairs):
            original = i == len(pairs) - 1
            dx = -.18 if original else -.06 + .06 * i
            if a is not None:
                ax.scatter([x + dx - .07], [a], marker="D" if original else "o", facecolor="white",
                           edgecolor="#555555", s=26, zorder=3,
                           label=("v4.2" + (" seme originale" if original else " semi nuovi")) if x == 0 and i in (0, 3) else None)
            if b is not None:
                ax.scatter([x + dx + .07], [b], marker="D" if original else "o", color="#1f5f99", s=26, zorder=3,
                           label=("v4.3" + (" seme originale" if original else " semi nuovi")) if x == 0 and i in (0, 3) else None)
            if a is not None and b is not None:
                ax.plot([x + dx - .07, x + dx + .07], [a, b], color="#888888", lw=.8, zorder=2)
        t = s["target"]
        if s["role"] == "vicino" and t in spec.get("targets", {}):
            ax.hlines(spec["targets"][t]["cv_after20"], x - .4, x + .4, color=colors.get(t, "k"), lw=2)
            if t in targets43:
                ax.hlines(targets43[t]["cv_after20"], x - .4, x + .4, color=colors.get(t, "k"), lw=1.5, ls="--")
    for t, color in colors.items():
        if t in spec.get("targets", {}):
            ax.plot([], [], color=color, lw=2, label="reale %s v4.2: %.3f" % (TARGET_SHORT[t], spec["targets"][t]["cv_after20"]))
        if t in targets43:
            ax.plot([], [], color=color, lw=1.5, ls="--", label="reale %s v4.3: %.3f" % (TARGET_SHORT[t], targets43[t]["cv_after20"]))
    rule = spec.get("outcome_rule", {})
    ax.axhline(rule.get("irregular_threshold", .2), color="k", ls="--", lw=.8)
    ax.axhline(rule.get("metronome_threshold", .05), color="k", ls=":", lw=.8)
    ax.set_xticks(range(len(summary)))
    ax.set_xticklabels(["%s\n%s %s\nv4.2: %s\nv4.3: %s" % (
        s["circuit"].replace("riga_", "riga "), "vicino" if s["role"] == "vicino" else "controllo",
        TARGET_SHORT.get(s["target"], "") if s["role"] == "vicino" else "", SHORT_LABEL.get(s["v42_label"], s["v42_label"]),
        SHORT_LABEL.get(s["v43_label"], s["v43_label"]))
        for s in summary], fontsize=6.5)
    ax.set_ylabel("CV degli intervalli fra burst dopo 20 s")
    ax.set_title("CV dopo 20 s per circuito: bianco = v4.2, blu = v4.3 (stessa traccia unita da una linea). "
                 "Tratteggio nero 0,2 (irregolare), punteggiato 0,05 (metronomo)", fontsize=9)
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    ax.grid(alpha=.25)
    name = "FIGURE/fase1_cv_v42_v43.png"
    fig.savefig(Path(output) / name, dpi=130)
    plt.close(fig)
    return name


def phase2_hist(output, analysis2, spec, plt):
    cvs = analysis2["_cv_values"]
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    bins = np.linspace(0, 1.6, 41)
    a = np.clip(np.asarray([v for v in cvs["v42"] if np.isfinite(v)], float), 0, 1.6)
    b = np.clip(np.asarray([v for v in cvs["v43"] if np.isfinite(v)], float), 0, 1.6)
    ax.hist(a, bins=bins, color="#9ca3af", alpha=.8, label="v4.2 (n = %d)" % len(a))
    ax.hist(b, bins=bins, histtype="step", color="#1f5f99", lw=2, label="v4.3 (n = %d)" % len(b))
    p = spec["phase2"]
    ax.axvline(p["cv_irregular_threshold"], color="k", ls="--", lw=.8)
    ax.axvline(p["cv_metronome_threshold"], color="k", ls=":", lw=.8)
    ax.set_xlabel("CV degli intervalli fra burst dopo 20 s (righe con almeno 4 burst dopo 20 s; >1,6 sul bordo)")
    ax.set_ylabel("simulazioni del training")
    title = "Fase 2: distribuzione del CV dopo 20 s, v4.2 contro v4.3"
    if not analysis2["completa"]:
        title += " (PARZIALE: %d righe v4.3 su %d)" % (analysis2["n_righe_v43"], analysis2["n_righe_misurate_147140"])
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    name = "FIGURE/fase2_cv_istogrammi.png"
    fig.savefig(Path(output) / name, dpi=130)
    plt.close(fig)
    return name


def phase2_forest(output, analysis2, plt):
    res43 = analysis2["auc"]["v43"]
    stats = res43.get("parametri") or []
    if not stats:
        return None
    ref = {s["param"]: s for s in analysis2["auc"]["v42"].get("parametri") or []}
    fig, ax = plt.subplots(figsize=(8, 7.5), constrained_layout=True)
    ys = np.arange(len(stats))[::-1]
    for y, s in zip(ys, stats):
        sig = s["ic95"][0] > .5 or s["ic95"][1] < .5
        ax.plot(s["ic95"], [y, y], color="#c0392b" if sig else "#9ca3af", lw=2)
        ax.plot(s["auc"], y, "o", color="#c0392b" if sig else "#9ca3af")
        if s["param"] in ref:
            ax.plot(ref[s["param"]]["auc"], y + .25, "|", color="#333333", ms=7)
    ax.axvline(.5, color="k", lw=.8, ls=":")
    ax.set_yticks(ys)
    ax.set_yticklabels([s["param"] for s in stats], fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("AUC v4.3: P(parametro piu alto nelle reti irregolari); trattino nero = AUC v4.2")
    ax.set_title("%d reti irregolari (CV dopo 20 s >= 0,3) contro %d metronomiche (< 0,1), v4.3\n"
                 "rosso: IC95%% bootstrap (500) che esclude 0,5" % (res43["n_irregolari"], res43["n_metronomi"]),
                 fontsize=9)
    name = "FIGURE/fase2_auc_v43.png"
    fig.savefig(Path(output) / name, dpi=130)
    plt.close(fig)
    return name


def plots(output, spec, rows1, summary, targets43, analysis2, show_phase1_v43):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (Path(output) / "FIGURE").mkdir(exist_ok=True)
    images, errors = [], {}
    jobs = [("fase1_cv", lambda: cv_figure(output, spec, summary, targets43, plt) if show_phase1_v43 else None),
            ("fase1_reali", lambda: real_figure(output, spec, rows1, plt))]
    for circuit in spec.get("circuits", []):
        jobs.append((circuit["task"], lambda c=circuit: circuit_figure(output, spec, c, rows1, summary, plt)))
    if analysis2 is not None:
        jobs += [("fase2_hist", lambda: phase2_hist(output, analysis2, spec, plt)),
                 ("fase2_auc", lambda: phase2_forest(output, analysis2, plt))]
    for key, job in jobs:
        try:
            name = job()
            if name:
                images.append(name)
        except Exception as exc:
            errors[key] = type(exc).__name__ + ": " + str(exc)
            plt.close("all")
    return images, errors


# --------------------------------------------------------------------- testo
def write_csv(path, rows):
    rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


INTRO = (
    "Che cosa fa questo job. Non simula nulla e non addestra nulla: rimisura tracce gia simulate con due "
    "rilevatori di burst. v4.2 e quello usato finora. v4.3 e v4.2 con UNA sola modifica: il rumore minimo usato "
    "per giudicare se un picco e un burst cresce con l'attivita di fondo (radice quadrata del fondo lento dei "
    "canali attivi). Motivo: quando la rete passa dal silenzio a un'attivita asincrona sostenuta (un 'blocco'), "
    "v4.2 trovava molti piccoli 'burst' dentro il blocco; il CV degli intervalli dopo 20 s ne risultava gonfiato.")
CAVEAT = (
    "Avvertenze. v4.3 e ESPLORATIVA, non validata. La regola e stata dichiarata prima di questo job (prova locale "
    "outputs/analisi_eventi_asincroni/prova_pavimento.py) e non e stata sintonizzata. Nelle registrazioni UTSA le "
    "finestre W/V/T erano gia state guardate durante lo sviluppo (non cieche); solo le finestre cieche U sono "
    "rimaste invariate in locale (36 burst annotati su 37 trovati, come v4.2). La misura e la stessa del job "
    "147745: 200 neuroni E nativi, spike a 25 kHz, rate ufficiale a segno (i valori negativi restano), "
    "ancoraggio v2, formule ufficiali MK1. D_late = somma di |log10(simulato/reale)| su IBI dopo 20 s, CV dopo "
    "20 s, larghezza e offset; i bersagli reali principali sono quelli v4.2 del job 147745 (invariati), il D_late "
    "verso i reali rimisurati con v4.3 e riportato a parte. Etichette per circuito (regola del job 147745, fissata "
    "prima): 'irregolare riproducibile' se CV dopo 20 s >= 0,2 in almeno 2 semi nuovi su 3; 'metronomo' se <= 0,05 "
    "in almeno 2 su 3; altrimenti 'dipende dal seme'. Tre semi descrivono la variabilita, non danno p-value.")


def expectations_text(spec):
    e = spec.get("expectations_declared_before_run") or {}
    return ("Attese scritte prima del lancio (non sono criteri di successo): " + "; ".join(
        "%s: %s" % (k, v) for k, v in e.items() if k != "note") + ".") if e else ""


def generate(output, spec):
    output = Path(output)
    spec = spec or {"circuits": [], "targets": {}, "phase2": {}}
    plan = plan_of(output, spec)
    gate = gate_info(output, spec, plan)
    show43 = not gate["failed"]
    targets43 = real_targets_v43(output, spec, plan) if show43 else {}
    rows1 = collect_phase1(output, spec, plan, gate, targets43)
    write_csv(output / "FASE1_TASK.csv", rows1)
    summary = summarize_circuits(rows1, spec)
    write_csv(output / "FASE1_CIRCUITI.csv", [{k: (";".join(fmt(x) for x in v) if isinstance(v, list) else v)
                                               for k, v in s.items()} for s in summary])
    status = read(output / "run_status.json", {}) or {}
    phase2_state = read(output / "fase2_stato.json", {}) or {}
    rep2 = read(output / "fase2_riproduzione.json", None)
    gate2_ok = bool(rep2) and len(rep2) == 20 and all(v.get("ok") for v in rep2.values())
    analysis2, rows2 = None, []
    if spec.get("phase2"):
        rows2 = collect_phase2(output, spec, plan, gate2_ok)
        write_csv(output / "FASE2_RIGHE.csv", rows2)
        if gate2_ok:
            try:
                analysis2 = analyse_phase2(rows2, spec, targets43)
            except Exception as exc:
                analysis2 = None
                phase2_state = dict(phase2_state, analysis_error=type(exc).__name__ + ": " + str(exc))
    neighbours_csv, auc_csv = [], []
    if analysis2:
        for tid, groups in analysis2["vicini"].items():
            for key, items in groups.items():
                for rank, n in enumerate(items, 1):
                    neighbours_csv.append(dict(bersaglio=tid, versione=key, rango=rank, **n))
        for det in DETS:
            for s in analysis2["auc"][det].get("parametri") or []:
                auc_csv.append(dict(rilevatore=det, param=s["param"], nome=s["nome"], auc=s["auc"],
                                    ic95_basso=s["ic95"][0], ic95_alto=s["ic95"][1],
                                    mediana_irregolari=s["mediana_irregolari"], mediana_metronomi=s["mediana_metronomi"]))
    write_csv(output / "FASE2_VICINI.csv", neighbours_csv)
    write_csv(output / "FASE2_AUC.csv", auc_csv)
    try:
        images, plot_errors = plots(output, spec, rows1, summary, targets43, analysis2, show43)
    except Exception as exc:
        images, plot_errors = [], {"tutte": type(exc).__name__ + ": " + str(exc)}
    json_safe.write_json(output / "figures_status.json", {"images": images, "errors": plot_errors})
    counts1 = {}
    for r in rows1:
        counts1[r["state"]] = counts1.get(r["state"], 0) + 1
    counts2 = {}
    for r in rows2:
        counts2[r["state"]] = counts2.get(r["state"], 0) + 1
    rss = [_num(r.get("peak_rss_mb")) for r in rows1 + rows2]
    rss = [v for v in rss if v is not None]
    a2 = {k: v for k, v in (analysis2 or {}).items() if not k.startswith("_")} if analysis2 else None
    json_safe.write_json(output / "summary.json", {
        "run_state": status.get("state"), "exit_code": status.get("exit_code"),
        "fase1": {"tasks": len(rows1), "states": counts1, "controllo": {k: gate[k] for k in ("complete", "ok", "failed", "source")},
                  "riprodotti": sum(1 for v in gate["per_task"].values() if v), "numeri_v43_usati": show43,
                  "circuiti": summary, "bersagli_reali_v42": {k: {x: v[x] for x in ("ibi", "cv_after20", "width", "offset")}
                                                             for k, v in spec.get("targets", {}).items()},
                  "bersagli_reali_v43": targets43},
        "fase2": {"stato": phase2_state, "states": counts2, "controllo_ok": gate2_ok if rep2 is not None else None,
                  "analisi": a2},
        "peak_rss_mb_max": max(rss) if rss else None,
        "v43_esplorativo": True, "no_p_values": True})

    # ---------------------------------------------------------------- RAPPORTO.md
    md_text = "# Rimisura con v4.2 e v4.3 (esplorativo)\n\n" + INTRO + "\n\n" + CAVEAT + "\n\n" + expectations_text(spec) + "\n\n"
    md_text += "**Stato del job:** %s (codice %s); fase 2: %s.\n\n" % (
        status.get("state", "sconosciuto"), status.get("exit_code"), phase2_state.get("state", "non avviata"))
    md_text += "## Fase 1: le 50 tracce del job 147745\n\n"
    md_text += ("**Controllo di riproduzione v4.2:** %d task su %d riproducono il job 147745 (%s).\n\n" % (
        sum(1 for v in gate["per_task"].values() if v), len(rows1), gate["source"]))
    if gate["failed"]:
        md_text += ("**ATTENZIONE: il controllo e fallito. I numeri v4.3 della fase 1 NON sono riportati e la fase 2 "
                    "non e partita.** Problemi: " + json.dumps(gate["problems"])[:3000] + "\n\n")
    elif not gate["complete"]:
        md_text += ("**Controllo incompleto (job interrotto):** i numeri v4.3 sono mostrati solo per i task che "
                    "riproducono v4.2.\n\n")
    md_text += "Esiti dei task: " + ", ".join("%s = %d" % kv for kv in sorted(counts1.items())) + "\n\n"
    md_text += ("| circuito | ruolo | bersaglio | CV orig. v4.2 / v4.3 | CV semi nuovi v4.2 | CV semi nuovi v4.3 | "
                "etichetta v4.2 | etichetta v4.3 | D_late mediana v4.2 / v4.3 | burst tolti / aggiunti da v4.3 |\n")
    md_text += "|---|---|---|---|---|---|---|---|---|---|\n"
    for s in summary:
        md_text += "| %s | %s | %s | %s / %s | %s | %s | %s | %s | %s / %s | %d / %d |\n" % (
            s["circuit"], s["role"], TARGET_NAME.get(s["target"], s["target"]),
            fmt(s["v42_cv_original"]), fmt(s["v43_cv_original"]),
            ", ".join(fmt(v) for v in s["v42_cv_seeds"]) or "-", ", ".join(fmt(v) for v in s["v43_cv_seeds"]) or "-",
            s["v42_label"] + ("" if s["v42_label_complete"] else " (semi incompleti)"),
            s["v43_label"] + ("" if s["v43_label_complete"] else " (semi incompleti)"),
            fmt(s["v42_D_late_median"], 2), fmt(s["v43_D_late_median"], 2), s["removed_total"], s["added_total"])
    reals = [r for r in rows1 if r["kind"] == "real"]
    if reals:
        md_text += "\nBersagli reali: " + "; ".join(
            "%s: burst v4.2 %s, v4.3 %s; CV dopo 20 s v4.2 %s, v4.3 %s; tolti %s, aggiunti %s" % (
                TARGET_NAME.get(r["target"], r["target"]), r.get("v42_n_bursts"), r.get("v43_n_bursts"),
                fmt(r.get("v42_cv_late")), fmt(r.get("v43_cv_late")), r.get("n_removed_by_v43"),
                r.get("n_added_by_v43")) for r in reals) + ".\n"
    md_text += ("\nIn FASE1_TASK.csv per ogni traccia e per ogni rilevatore: tempi e altezze dei burst ancorati, numero "
                "di burst, numero dopo 20 s, IBI/CV/CV2 dopo 20 s, larghezza, offset, D_late verso il proprio bersaglio "
                "(bersagli v4.2) e verso i reali v4.3, burst tolti/aggiunti da v4.3 con le altezze del rate e la frazione "
                "dei tolti con altezza < 10% della mediana v4.2 (descrittiva).\n\n")
    md_text += "## Fase 2: le 1024 righe del job 147140 (a tempo)\n\n"
    if rep2 is not None:
        md_text += "**Controllo v4.2 sulle 20 righe con row_id minore:** %s.\n\n" % (
            "riprodotto" if gate2_ok else "NON riprodotto: numeri v4.3 della fase 2 non usati")
    md_text += "Stato fase 2: %s. Esiti: %s.\n\n" % (
        phase2_state.get("state", "non avviata"), ", ".join("%s = %d" % kv for kv in sorted(counts2.items())) or "-")
    if analysis2:
        cv = analysis2["cv"]
        if not analysis2["completa"]:
            md_text += ("**RISULTATI PARZIALI:** v4.3 misurata su %d delle %d righe misurabili (ordine casuale fisso, "
                        "quindi un sottoinsieme casuale). Il confronto equo e con v4.2 sulle stesse righe.\n\n" % (
                            analysis2["n_righe_v43"], analysis2["n_righe_misurate_147140"]))
        md_text += ("Righe con almeno 4 burst dopo 20 s: v4.2 %d (irregolari CV >= 0,3: %d; metronomi < 0,1: %d; "
                    "mediana %s); v4.2 sulle stesse righe di v4.3: %d (%d; %d); v4.3 %d (irregolari %d; metronomi %d; "
                    "mediana %s).\n\n" % (
                        cv["v42_tutte"]["n"], cv["v42_tutte"]["irregolari"], cv["v42_tutte"]["metronomi"],
                        fmt(cv["v42_tutte"]["mediana"]), cv["v42_stesse_righe_v43"]["n"],
                        cv["v42_stesse_righe_v43"]["irregolari"], cv["v42_stesse_righe_v43"]["metronomi"],
                        cv["v43"]["n"], cv["v43"]["irregolari"], cv["v43"]["metronomi"], fmt(cv["v43"]["mediana"])))
        for tid, groups in analysis2["vicini"].items():
            md_text += "Primi 10 vicini di %s per D_late:\n\n| rango | v4.2 (bersaglio v4.2) | v4.3 (bersaglio v4.2) | v4.3 (bersaglio v4.3) |\n|---|---|---|---|\n" % TARGET_NAME.get(tid, tid)
            for i in range(spec["phase2"]["top_k"]):
                cells = []
                for key in ("v42_bersaglio_v42", "v43_bersaglio_v42", "v43_bersaglio_v43"):
                    lst = groups.get(key) or []
                    cells.append("%s (D %s, CV %s)" % (lst[i]["task"], fmt(lst[i]["D_late"], 2), fmt(lst[i]["cv_late"]))
                                 if i < len(lst) else "-")
                md_text += "| %d | %s |\n" % (i + 1, " | ".join(cells))
            md_text += "\n"
        a43 = analysis2["auc"]["v43"]
        md_text += ("Parametri, reti irregolari contro metronomiche con v4.3: %d contro %d. I 6 piu discriminanti: %s. "
                    "Con v4.2: %d contro %d. 28 confronti: considerare solo IC95 lontani da 0,5.\n\n" % (
                        a43["n_irregolari"], a43["n_metronomi"],
                        "; ".join("%s AUC %.2f [%.2f, %.2f]" % (s["param"], s["auc"], s["ic95"][0], s["ic95"][1])
                                  for s in (a43.get("parametri") or [])[:6]) or "-",
                        analysis2["auc"]["v42"]["n_irregolari"], analysis2["auc"]["v42"]["n_metronomi"]))
    else:
        md_text += "Nessuna analisi della fase 2 disponibile.\n\n"
    md_text += ("File: FASE1_TASK.csv, FASE1_CIRCUITI.csv, FASE2_RIGHE.csv, FASE2_VICINI.csv, FASE2_AUC.csv, "
                "summary.json, fase1_riproduzione.json, fase2_riproduzione.json, fase1/<task>/analysis.json e "
                "fase2/<riga>/analysis.json (tutti i valori per traccia), FIGURE/. Picco di memoria per worker: %s MB.\n"
                % fmt(max(rss) if rss else None, 0))
    if status.get("reason"):
        md_text += "\n## Errore\n\n```\n" + str(status["reason"])[-4000:] + "\n```\n"
    if plot_errors:
        md_text += "\nFigure non complete: " + json.dumps(plot_errors) + "\n"
    (output / "RAPPORTO.md").write_text(md_text, encoding="utf-8", newline="\n")

    # ---------------------------------------------------------------- APRI_QUI.html
    headers = ["circuit", "role", "target", "v42_cv_original", "v43_cv_original", "v42_label", "v43_label",
               "v42_D_late_median", "v43_D_late_median", "removed_total", "added_total"]
    table = "<table><tr>" + "".join("<th>" + html.escape(h) + "</th>" for h in headers) + "</tr>"
    for s in summary:
        cls = {"irregolare riproducibile": "irr", "metronomo": "met"}.get(s["v43_label"], "dip")
        table += "<tr class='%s'>" % cls + "".join(
            "<td>" + html.escape(fmt(s[h]) if isinstance(s[h], float) else str(s[h])) + "</td>" for h in headers) + "</tr>"
    table += "</table>"
    warn = ""
    if status.get("state") != "complete":
        warn = ("<p class='warn'>Job non completo (%s; fase 2: %s): una parte dei risultati e parziale. Leggere "
                "RAPPORTO.md e run_status.json.</p>" % (html.escape(str(status.get("state"))),
                                                        html.escape(str(phase2_state.get("state")))))
    body = "<h1>Rimisura con v4.2 e v4.3 (esplorativo)</h1>" + warn
    body += "<p>" + html.escape(INTRO) + "</p><p class='note'>" + html.escape(CAVEAT) + "</p>"
    body += "<p>" + html.escape(expectations_text(spec)) + "</p>" + table
    body += "<pre>" + html.escape(md_text) + "</pre>"
    for image in images:
        body += '<figure><img alt="%s" src="%s"><figcaption>%s</figcaption></figure>' % (
            html.escape(image), html.escape(image), html.escape(image))
    (output / "APRI_QUI.html").write_text(
        '<!doctype html><html lang="it"><head><meta charset="utf-8"><title>Rimisura v4.3</title>'
        '<style>body{font:15px sans-serif;margin:24px;max-width:1500px}img{max-width:100%}'
        'table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:4px}'
        'th{background:#eee}tr.irr{background:#fdecea}tr.met{background:#eaf2fb}.note{background:#fff7e0;padding:10px}'
        '.warn{background:#fde8e8;padding:12px}pre{white-space:pre-wrap;font-size:12px}</style>'
        '</head><body>' + body + '</body></html>\n', encoding="utf-8", newline="\n")
    return rows1


def archive(output, spec=None):
    """Archivio del report: JSON di analisi per task inclusi; mai pickle, spike nativi o rate della fase 2."""
    output = Path(output).resolve()
    name = (spec or {}).get("archive_name", "report_rimisura_v43.tar.gz")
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
            if path.suffix in (".pickle", ".pyc", ".pkl") or path.name.endswith(".tmp"):
                continue
            if path.name == "spikes_native.npz":
                continue
            if relative.parts[0] == "fase2" and path.name == "rate_trace.npz":
                continue
            if relative.parts[-2:] == ("originale", "rate_trace.npz"):
                continue  # identica al rate v4.2 (verificato da measure_both)
            tar.add(path, arcname=str(Path(ROOT_NAME) / relative), recursive=False)
    temp.replace(target)
    return target
