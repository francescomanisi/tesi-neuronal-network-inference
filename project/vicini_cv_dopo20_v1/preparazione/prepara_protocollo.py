#!/usr/bin/env python3
"""Preparazione LOCALE del protocollo (non entra nello ZIP).

Legge come DATI (JSON/CSV/NPZ con allow_pickle=False, nessun pickle, nessun codice
eseguito dagli archivi):

* raw_plan.json e remeasured/<task>/result.json del job 147140;
* reali.csv del report top10 (bersagli v4.2);
* target.json/analysis.json dei bersagli reali del job 146611 (copie locali);
* PROTOCOLLO.json e JOB_ALTEZZA.json di project/posterior_altezza_confronto_v2
  (pin di prior, MK1, staging e moduli AutoMIND installati).

Ricalcola D_late per tutte le righe, verifica che i 5+5 vicini dichiarati nella
richiesta siano proprio i primi cinque per ciascun bersaglio, sceglie i due
controlli metronomici con una regola deterministica e scrive PROTOCOLLO.json.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
ROOT = PACKAGE.parents[1]
ARCHIVE = ROOT / "outputs/review_altezza_confronto/posterior_altezza_confronto_v2"
REAL = ROOT / "outputs/review_segnali_semplici_b71b41b1af/confronto_segnali_semplici_v1/targets"
REALI_CSV = ROOT / "outputs/report_top10_tesi/dati/reali.csv"
SOURCE_PKG = ROOT / "project/posterior_altezza_confronto_v2"
BASE_PKG = ROOT / "project/verifica_vicini_pilota_v1"

LATE_S = 20.0
NEIGHBOURS = {
    "sara_glut": ["riga_0240122", "riga_0135112", "riga_0693289", "riga_0407325", "riga_0831770"],
    "ipsc_div20": ["riga_0736496", "riga_0199961", "riga_0547729", "riga_0524257", "riga_0857462"],
}
FRESH = [[202610211, 202610311], [202610212, 202610312], [202610213, 202610313]]
FEATURES_4 = ["burst_interval_mean", "burst_interval_cv", "burst_width_mean",
              "burst_offset_time_mean"]
HEIGHT = "burst_peak_fr_mean"
HPC_147140 = "/scratch1/fmanisi/automind_sara_test/posterior_altezza_confronto/20261019T153451Z_bepakoux"
HPC_146611 = "/scratch1/fmanisi/automind_sara_test/confronti_semplici/20261018T154810Z_bucg9gtt"
FROZEN_FROM_BASE = ["analysis_contract.py", "cohort_task.py", "detector_v2.py", "detector_v4.py",
                    "detector_v41.py", "detector_v42.py", "feature_contract.py", "json_safe.py",
                    "mk1_backend.py", "observation.py", "prior_guard.py", "procedura.py",
                    "run_lock.py", "simulator_contract.py", "spikes_summary_official.py",
                    "spiq_io.py", "task_pool.py", "verifica_pacchetto.py", "PRIOR_CONTRACT.json"]
FROZEN_FROM_147140 = ["author_measure.py", "compare_extract.py", "contratto5.py"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def late_stats(times, start=LATE_S):
    t = np.sort(np.asarray(times, float))
    late = t[t >= start]
    d = np.diff(late)
    out = {"n_late": int(len(late)), "ibi_late": float(d.mean()) if len(d) >= 1 else None,
           "cv_late": None, "cv2_late": None}
    if len(d) >= 2 and d.mean() > 0:
        out["cv_late"] = float(d.std() / d.mean())
        out["cv2_late"] = float(np.mean(2 * np.abs(np.diff(d)) / (d[1:] + d[:-1])))
    return out


def d_late(stats, width, offset, target):
    values = [stats["ibi_late"], stats["cv_late"], width, offset]
    refs = [target["ibi"], target["cv_after20"], target["width"], target["offset"]]
    if any(v is None or not np.isfinite(v) or v <= 0 for v in values):
        return None
    return float(sum(abs(np.log10(v / r)) for v, r in zip(values, refs)))


def main():
    plan = {p["task"]: p for p in read(ARCHIVE / "raw_plan.json")}
    reali = {r["target"]: r for r in csv.DictReader(REALI_CSV.open(encoding="utf-8"))
             if r["input"] == "v42"}
    targets = {}
    for tid in ("sara_glut", "ipsc_div20"):
        r = reali[tid]
        v42 = read(REAL / tid / "arms/v42/target/target.json")
        orig = read(REAL / tid / "arms/originale/target/analysis.json")
        if abs(v42["features"]["burst_interval_mean"] - float(r["burst_interval_mean"])) > 1e-12:
            raise SystemExit("reali.csv e target.json v4.2 non coincidono: " + tid)
        stats = late_stats(v42["burst"]["times_s"])
        if abs(stats["cv_late"] - float(r["cv_after20"])) > 1e-12:
            raise SystemExit("cv_after20 di reali.csv non ricalcolato: " + tid)
        spikes = PACKAGE / ("reale_%s_spikes_window.npz" % tid)
        with np.load(spikes, allow_pickle=False) as z:
            n_channels = len(z.files)
        targets[tid] = {
            "label": {"sara_glut": "Sara Glutamate", "ipsc_div20": "iPSC i23252 DIV20 baseline"}[tid],
            "ibi": float(r["burst_interval_mean"]), "cv_after20": float(r["cv_after20"]),
            "width": float(r["burst_width_mean"]), "offset": float(r["burst_offset_time_mean"]),
            "ibi_definition": ("IBI medio sull'intera finestra del reale (reali.csv), "
                               "come nella ricerca dei vicini; confrontato con l'IBI dopo 20 s "
                               "della simulazione"),
            "spikes_file": spikes.name, "spikes_sha256": sha(spikes), "n_channels": n_channels,
            "fs_hz": 25000.0, "duration_s": 200.1,
            "hpc_spikes_path": HPC_146611 + "/targets/" + tid + "/real/spikes_window.npz",
            "reference_v42": {"features": {k: v42["features"][k] for k in FEATURES_4},
                              "anchored": v42["burst"]["anchored"],
                              "times_s": v42["burst"]["times_s"],
                              "source_sha256": sha(REAL / tid / "arms/v42/target/target.json"),
                              "late": stats},
            "reference_originale": {"features": {k: orig["features"][k] for k in FEATURES_4},
                                    "detected": orig["detected"],
                                    "source_sha256": sha(REAL / tid / "arms/originale/target/analysis.json")},
        }

    rows = {}
    for task, p in plan.items():
        f = ARCHIVE / "remeasured" / task / "result.json"
        if not f.is_file():
            continue
        rec = read(f)
        v = (rec.get("measurements") or {}).get("v42") or {}
        if rec.get("state") != "measured" or rec.get("identity_ok") is not True or v.get("state") != "measured":
            continue
        times = (v.get("burst") or {}).get("times_s") or []
        st = late_stats(times)
        feat = v["features"]
        row = {"task": task, "stats": st, "width": feat["burst_width_mean"],
               "offset": feat["burst_offset_time_mean"], "plan": p, "record": rec,
               "result_sha256": sha(f)}
        for tid, tg in targets.items():
            row["D_" + tid] = d_late(st, row["width"], row["offset"], tg) if st["n_late"] >= 4 else None
        rows[task] = row
    print("righe v4.2 misurate:", len(rows))

    check = {}
    for tid, expected in NEIGHBOURS.items():
        ranked = sorted([r for r in rows.values() if r["D_" + tid] is not None],
                        key=lambda r: (r["D_" + tid], r["task"]))
        top = [r["task"] for r in ranked[:5]]
        check[tid] = top
        if top != expected:
            raise SystemExit("Vicini ricalcolati diversi dalla richiesta per %s: %s" % (tid, top))
    neighbours = set(NEIGHBOURS["sara_glut"]) | set(NEIGHBOURS["ipsc_div20"])
    if len(neighbours) != 10:
        raise SystemExit("I vicini non sono 10 circuiti distinti")

    metronomes = sorted([r for r in rows.values()
                         if r["task"] not in neighbours and r["stats"]["n_late"] >= 30
                         and r["stats"]["cv_late"] is not None and r["stats"]["cv_late"] < 0.02],
                        key=lambda r: (-r["stats"]["n_late"], int(r["plan"]["identity"]["row_id"])))
    print("metronomi candidati:", len(metronomes))
    controls = [r["task"] for r in metronomes[:2]]

    circuits = []
    seen_pairs = set()
    for role, tid, tasks in (("vicino", "sara_glut", NEIGHBOURS["sara_glut"]),
                             ("vicino", "ipsc_div20", NEIGHBOURS["ipsc_div20"]),
                             ("controllo_metronomo", None, controls)):
        for rank, task in enumerate(tasks, 1):
            r = rows[task]
            p = r["plan"]
            ident = p["identity"]
            v42 = r["record"]["measurements"]["v42"]
            orig = r["record"]["measurements"]["originale"]
            seen_pairs.add((int(ident["random_seed"]), int(ident["batch_seed"])))
            circuits.append({
                "task": task, "row_id": int(ident["row_id"]), "split": ident["split"],
                "role": role, "target": tid, "rank": rank,
                "theta": ident["theta"],
                "original_random_seed": int(ident["random_seed"]),
                "original_batch_seed": int(ident["batch_seed"]),
                "raw": p["raw"], "params": p["params"], "source_identity": p["source_identity"],
                "historical_mode": p["historical_mode"],
                "reference_result_sha256": r["result_sha256"],
                "reference_v42": {"features": {k: v42["features"][k] for k in FEATURES_4 + [HEIGHT]},
                                  "anchored": int(v42["burst"]["anchored"]),
                                  "times_s": v42["burst"]["times_s"]},
                "reference_originale": {"features": {k: orig["features"][k] for k in FEATURES_4 + [HEIGHT]},
                                        "detected": int(orig["detected"])},
                "original_late": dict(r["stats"], D_late_sara_glut=r["D_sara_glut"],
                                      D_late_ipsc_div20=r["D_ipsc_div20"]),
            })
    if any(tuple(pair) in seen_pairs for pair in FRESH):
        raise SystemExit("Un seme fresco coincide con un seme originale")

    base_spec = read(BASE_PKG / "PROTOCOLLO.json")
    src_spec = read(SOURCE_PKG / "PROTOCOLLO.json")
    job = read(SOURCE_PKG / "JOB_ALTEZZA.json")
    authors = {k: v for k, v in src_spec["author_module_sha256"].items()
               if k != "automind.inference.inferer"}
    frozen = {name: sha(PACKAGE / name) for name in FROZEN_FROM_BASE + FROZEN_FROM_147140}
    for name in FROZEN_FROM_BASE:
        if sha(BASE_PKG / name) != frozen[name]:
            raise SystemExit("Copia non identica al pacchetto base: " + name)
    for name in FROZEN_FROM_147140:
        if sha(SOURCE_PKG / name) != frozen[name]:
            raise SystemExit("Copia non identica al pacchetto 147140: " + name)
    remeasured_local = {c["task"]: c["reference_result_sha256"] for c in circuits}
    spec = {
        "version": 1,
        "name": "vicini_cv_dopo20_v1",
        "base": "/scratch1/fmanisi/automind_sara_test",
        "run_parent": "vicini_cv_dopo20",
        "job_name": "vicini_cv",
        "archive_name": "report_vicini_cv_dopo20.tar.gz",
        "question": ("Il ritmo irregolare (CV degli intervalli fra burst dopo 20 s) dei circuiti "
                     "del training piu vicini a Sara e iPSC e una proprieta riproducibile della "
                     "rete o dipende dal seme?"),
        "selection_posthoc": True,
        "selection_rule": {
            "neighbours": ("primi 5 per D_late fra le righe del job 147140 con v4.2 misurato e "
                           "almeno 4 burst dopo 20 s; ordinamento per D_late crescente"),
            "neighbours_recomputed_locally": check,
            "controls": ("controlli negativi metronomici: righe misurate non fra i vicini, con CV dopo "
                         "20 s < 0.02 e almeno 30 burst dopo 20 s; si prendono le 2 con piu burst "
                         "dopo 20 s (parita: row_id minore)"),
            "controls_candidates": len(metronomes),
            "pool_note": ("le 1024 righe del job 147140 provengono da train/validation/test dello "
                          "staging NSF gia filtrato dal QC originale; non sono un campione del prior"),
        },
        "late_window_start_s": LATE_S,
        "duration_s": 200.1,
        "spike_fs_hz": 25000.0,
        "measurement": ("compare_extract.measure_both (job 147140): tutte le 200 unita exc native, "
                        "formato in campioni a 25 kHz; v4.2 + ancoraggio v2 con backend MK1; "
                        "rilevatore ufficiale AutoMIND compute_spike_burst_features; rate a segno"),
        "base_package_note": ("cohort_task.run_task del pacchetto base misura la vista proxy MEA60; "
                              "qui si usa invece la misura nativa del job 147140, l'unica "
                              "confrontabile con remeasured/<task>/result.json"),
        "reproduction_tolerance": {"rtol": 1e-8, "atol": 1e-10, "anchor_count": "exact",
                                   "burst_times_atol_s": 1e-9},
        "fresh_seed_pairs": FRESH,
        "fresh_seed_note": "stesse tre coppie per tutti i 12 circuiti, fissate prima del lancio",
        "outcome_rule": {"irregolare riproducibile": "CV dopo 20 s >= 0.2 in almeno 2 dei 3 semi nuovi",
                         "metronomo": "CV dopo 20 s <= 0.05 in almeno 2 dei 3 semi nuovi",
                         "dipende dal seme": "tutti gli altri casi (CV non calcolabile non conta)",
                         "irregular_threshold": 0.2, "metronome_threshold": 0.05, "min_seeds": 2},
        "late_definitions": {
            "late_bursts": "burst ancorati v4.2 con tempo di picco >= 20 s",
            "ibi_late": "media di diff(tempi tardivi); serve >= 2 burst tardivi",
            "cv_late": "std(ddof=0)/media di diff(tempi tardivi); serve >= 3 burst tardivi",
            "cv2_late": "media di 2|I(n+1)-I(n)|/(I(n+1)+I(n)); serve >= 3 burst tardivi",
            "width_offset": ("burst_width_mean e burst_offset_time_mean ufficiali su tutti i burst "
                             "ancorati; versioni _dopo20 sugli stessi valori per-burst con picco >= 20 s"),
            "D_late": ("somma |log10(sim/reale)| su IBI dopo 20 s, CV dopo 20 s, larghezza e offset "
                       "ufficiali (intera traccia), come nella ricerca dei vicini"),
        },
        "targets": targets,
        "circuits": circuits,
        "inputs": {
            "prior": base_spec["source_inputs"]["prior"],
            "mk1_options": base_spec["source_inputs"]["mk1_options"],
            "staged": {"dir": job["raw_cohort"]["staged"], "pins": job["raw_cohort"]["staged_pins"]},
        },
        "source_147140": {
            "job": 147140, "run": HPC_147140,
            "raw_plan_sha256": sha(ARCHIVE / "raw_plan.json"),
            "remeasured_result_sha256": remeasured_local,
            "policy": ("riferimenti incorporati qui dalla copia scaricata; se i file sono presenti "
                       "sull'HPC devono avere lo stesso SHA256, se mancano viene annotato"),
        },
        "source_146611_real_pins": {tid: job["source_pins"]["targets/%s/real/spikes_window.npz" % tid]
                                    for tid in targets},
        "author_module_sha256": authors,
        "frozen_sha256": frozen,
        "resources": {"partition": "ulow", "cpus": 4, "mem": "32G", "time": "06:00:00",
                      "workers": 4, "signal": "B:USR1@600"},
        "per_task_walltime_s": 3600,
        "soft_walltime_s": 21000,
        "report_reserve_s": 900,
        "n_tasks": {"real": 2, "original": len(circuits), "fresh": 3 * len(circuits)},
    }
    out = PACKAGE / "PROTOCOLLO.json"
    out.write_text(json.dumps(spec, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    print("controlli:", controls)
    for c in circuits:
        print(c["task"], c["role"], c["target"], c["split"], c["original_late"]["n_late"],
              round(c["original_late"]["cv_late"], 4))
    print("scritto", out)


if __name__ == "__main__":
    sys.exit(main())
