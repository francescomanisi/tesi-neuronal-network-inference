"""Costruisce PROTOCOLLO.json, fase2_righe.json e le fixture di regressione (NON incluso nello ZIP).

Fonti in sola lettura (copie locali scaricate; nessun pickle aperto):
* project/vicini_cv_dopo20_v1/PROTOCOLLO.json (job 147745: circuiti, bersagli, semi, moduli AutoMIND);
* outputs/review_vicini_cv_dopo20_fix/vicini_cv_dopo20_v1 (report del job 147745: plan.json,
  tasks/<task>/raw_provenance.json, analysis.json = riferimenti v4.2);
* outputs/review_altezza_confronto/posterior_altezza_confronto_v2 (job 147140: raw_plan.json,
  remeasured/<task>/result.json = riferimenti v4.2 delle 1024 righe);
* outputs/review_rilevatore_rete_utsa_v4/recordings/*Base*/v4_traces.npz (solo counts_uint8) e
  outputs/analisi_eventi_asincroni/{risultati_*.json, eventi_utsa.json} (numeri della prova locale v4.3).
"""
import glob
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
ROOT = PKG.parents[1]
BASE = ROOT / "project/vicini_cv_dopo20_v1"
REV = ROOT / "outputs/review_vicini_cv_dopo20_fix/vicini_cv_dopo20_v1"
ARC = ROOT / "outputs/review_altezza_confronto/posterior_altezza_confronto_v2"
PROVA = ROOT / "outputs/analisi_eventi_asincroni"
RUN_147745 = "/scratch1/fmanisi/automind_sara_test/vicini_cv_dopo20/20261020T201157Z_asmwjqe2"
RUN_147140 = "/scratch1/fmanisi/automind_sara_test/posterior_altezza_confronto/20261019T153451Z_bepakoux"

REUSED = ["analysis_contract.py", "author_measure.py", "cohort_task.py", "compare_extract.py", "contratto5.py",
          "detector_v2.py", "detector_v4.py", "detector_v41.py", "detector_v42.py", "feature_contract.py",
          "json_safe.py", "misure_dopo20.py", "mk1_backend.py", "observation.py", "prior_guard.py", "procedura.py",
          "run_lock.py", "spikes_summary_official.py", "spiq_io.py", "task_pool.py", "verifica_pacchetto.py",
          "PRIOR_CONTRACT.json", "testsupport.py", "LICENSE_AUTOMIND.txt"]
NEW_FROZEN = ["detector_v41b.py", "detector_v43.py", "misura_v43.py"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, payload):
    Path(path).write_text(json.dumps(payload, indent=1, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")


def reference_from(measurements, late=None):
    v, o = measurements.get("v42") or {}, measurements.get("originale") or {}
    ref = {"v42": {"state": v.get("state"), "features": v.get("features"),
                   "anchored": (v.get("burst") or {}).get("anchored"),
                   "times_s": (v.get("burst") or {}).get("times_s") or [],
                   "heights": (v.get("burst") or {}).get("heights") or [],
                   "detected": v.get("detected")},
           "originale": {"state": o.get("state"), "features": o.get("features"), "detected": o.get("detected")}}
    if late is not None:
        ref["late"] = late
    return ref


def main():
    base = json.loads((BASE / "PROTOCOLLO.json").read_text(encoding="utf-8"))
    base_sums = dict(reversed(line.split("  ", 1)) for line in (BASE / "SHA256SUMS").read_text().splitlines())
    frozen = {}
    for name in REUSED:
        if sha(PKG / name) != base_sums[name]:
            raise SystemExit("Copia non identica al pacchetto base: " + name)
        frozen[name] = base_sums[name]
    if sha(PKG / "detector_v41.py") != "48b5c79be4929e843d978d2efaf4fe70415a1aeafbe630aace0a51dea60c2820":
        raise SystemExit("detector_v41 non congelato")
    for name in NEW_FROZEN:
        frozen[name] = sha(PKG / name)

    # ---------------------------------------------------------------- fase 1: 50 tracce del job 147745
    plan745 = json.loads((REV / "plan.json").read_text(encoding="utf-8"))
    tasks = []
    for item in plan745:
        folder = REV / "tasks" / item["task"]
        analysis_path = folder / "analysis.json"
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
        entry = {"task": item["task"], "kind": item["kind"], "circuit": item.get("source_task"),
                 "role": item.get("role", "reale" if item["kind"] == "real" else None),
                 "target": item.get("target"), "replica": item.get("replica"),
                 "reference_state": analysis.get("state"),
                 "reference": reference_from(analysis["measurements"], analysis.get("late")),
                 "reference_D_late": analysis.get("D_late"),
                 "hpc_analysis": {"path": RUN_147745 + "/tasks/%s/analysis.json" % item["task"],
                                  "sha256": sha(analysis_path)}}
        if item["kind"] != "real":
            ident = item["identity"]
            prov = json.loads((folder / "raw_provenance.json").read_text(encoding="utf-8"))
            entry.update(row_id=ident["row_id"], random_seed=ident["random_seed"], batch_seed=ident["batch_seed"],
                         raw=prov["raw"], params=prov["params"])
        tasks.append(entry)
    assert len(tasks) == 50 and sum(t["kind"] == "real" for t in tasks) == 2

    circuits = []
    for c in base["circuits"]:
        late = c["original_late"]
        pairs = sorted((late["D_late_" + t], t) for t in sorted(base["targets"]))
        circuits.append({k: c[k] for k in ("task", "row_id", "split", "role", "target", "rank",
                                            "original_random_seed", "original_batch_seed", "original_late")}
                        | {"figure_target": c["target"] or pairs[0][1]})
    targets = {}
    for tid, t in base["targets"].items():
        targets[tid] = {k: t[k] for k in ("label", "ibi", "cv_after20", "width", "offset", "ibi_definition",
                                          "spikes_file", "spikes_sha256", "n_channels", "fs_hz", "duration_s",
                                          "hpc_spikes_path")}

    # ---------------------------------------------------------------- fase 2: 1024 righe del job 147140
    raw_plan_path = ARC / "raw_plan.json"
    raw_plan = json.loads(raw_plan_path.read_text(encoding="utf-8"))
    rows, missing = [], []
    for p in raw_plan:
        ident = p["identity"]
        res = ARC / "remeasured" / p["task"] / "result.json"
        row = {"task": p["task"], "row_id": int(ident["row_id"]), "split": ident["split"],
               "theta": ident["theta"], "random_seed": ident["random_seed"], "batch_seed": ident["batch_seed"],
               "raw": p["raw"], "params": p["params"], "historical_mode": p["historical_mode"]}
        if res.is_file():
            r = json.loads(res.read_text(encoding="utf-8"))
            row.update(missing=False, reference=reference_from(r["measurements"]),
                       hpc_result={"path": RUN_147140 + "/remeasured/%s/result.json" % p["task"], "sha256": sha(res)})
        else:
            row.update(missing=True, reference=None, hpc_result=None)
            missing.append(p["task"])
        rows.append(row)
    assert len(rows) == 1024 and len(missing) == 7
    measured = sorted((r for r in rows if not r["missing"]), key=lambda r: r["row_id"])
    gate_rows = [r["task"] for r in measured[:20]]
    dump(PKG / "fase2_righe.json", rows)

    # ---------------------------------------------------------------- fixture di regressione v4.3
    base_rec = glob.glob(str(ROOT / "outputs/review_rilevatore_rete_utsa_v4/recordings/*Base*/v4_traces.npz"))[0]
    with np.load(base_rec, allow_pickle=False) as z:
        counts = np.asarray(z["counts_uint8"])
    np.savez_compressed(PKG / "fixture_utsa_base_counts.npz", counts_uint8=counts)
    events_utsa = json.loads((PROVA / "eventi_utsa.json").read_text(encoding="utf-8"))
    base_name = Path(base_rec).parent.name
    res_a = json.loads((PROVA / "risultati_A.json").read_text(encoding="utf-8"))["A_giocattolo_blocchi"]
    res_b = json.loads((PROVA / "risultati_B.json").read_text(encoding="utf-8"))
    res_c = json.loads((PROVA / "risultati_C.json").read_text(encoding="utf-8"))
    expected = {
        "source": "outputs/analisi_eventi_asincroni (prova_pavimento.py, episodes_floor); numeri copiati, non ricalcolati",
        "toy_blocks": {str(r["seme"]): {"v42": r["v42"]["eventi"], "v43": r["pavimento"]["eventi"],
                                        "true_bursts": r["burst_veri"],
                                        "v43_true_found": r["pavimento"]["burst_veri_trovati"]} for r in res_a},
        "null": {k[2:]: {"v42": v["v42"]["eventi"], "v43": v["pavimento"]["eventi"]} for k, v in res_b.items()},
        "real": {k[2:]: {"v42": v["v42"]["eventi"], "v43": v["pavimento"]["eventi"], "lost": v["persi"],
                         "added": v["aggiunti"]} for k, v in res_c.items()},
        "utsa_base": {"recording": base_name, "counts_sha256": hashlib.sha256(counts.tobytes()).hexdigest(),
                      "fixture_file": "fixture_utsa_base_counts.npz",
                      "v42_peaks_s": [e[2] for e in events_utsa[base_name]["v42"]],
                      "v43_peaks_s": [e[2] for e in events_utsa[base_name]["pavimento"]]},
    }
    assert len(expected["utsa_base"]["v42_peaks_s"]) == 48 and len(expected["utsa_base"]["v43_peaks_s"]) == 51
    dump(PKG / "fixture_regressione_v43.json", expected)

    spec = {
        "version": 1, "name": "rimisura_v43_v1", "base": base["base"], "run_parent": "rimisura_v43",
        "job_name": "rimisura43", "archive_name": "report_rimisura_v43.tar.gz",
        "question": ("Il rilevatore v4.3 (v4.2 congelata + pavimento del rumore proporzionale al fondo lento) cambia "
                     "il CV dopo 20 s dei circuiti vicini a Sara/iPSC e della popolazione del training? Solo rimisura "
                     "di tracce gia simulate: nessuna nuova simulazione, nessun addestramento."),
        "detector_v43": {
            "status": "esplorativo, non validato: regola dichiarata prima di questo job, non sintonizzata",
            "definition": ("noise = max(cand.noise, max(noise_floor_channels, sqrt(max(gauss(occ, slow_sigma_s, bin_s), 0)))) "
                           "in detector_v41.episodes, per entrambe le scale (breve: slow 10 s; lunga: slow 30 s) e per "
                           "le surrogate di calibrazione e di controllo. Tutto il resto identico a v4.2 (unione a due scale, "
                           "regola del 15% per gli eventi lunghi, semi, tassi di falsi, ancoraggio v2)."),
            "files": {"detector_v41b.py": "copia di detector_v41.py con la sola riga del rumore cambiata + etichetta di versione",
                      "detector_v43.py": "copia di detector_v42.py che importa detector_v41b"},
            "reference_implementation": "outputs/analisi_eventi_asincroni/prova_pavimento.py (episodes_floor)",
            "local_evidence_caveat": ("Le finestre UTSA W/V/T (e D) erano gia note durante lo sviluppo: non cieche. Solo le "
                                      "finestre cieche U sono rimaste invariate in locale (36/37 burst annotati trovati, come v4.2).")},
        "expectations_declared_before_run": {
            "note": "attese scritte prima del lancio; NON sono criteri di successo o fallimento",
            "sara_neighbours": "il CV dopo 20 s dei vicini di Sara diminuisce dove v4.3 toglie eventi dentro i blocchi asincroni",
            "ipsc_riga_0736496": "riga_0736496 resta con CV dopo 20 s >= 0.2",
            "controls": "i due controlli metronomici restano metronomi (CV dopo 20 s <= 0.05)"},
        "late_window_start_s": 20.0, "duration_s": 200.1, "spike_fs_hz": 25000.0,
        "measurement": ("compare_extract.measure_both (job 147140/147745) per v4.2 e per il rilevatore ufficiale; per v4.3 "
                        "lo stesso mk1_backend.Backend.extract con il solo metodo events sostituito da detector_v43 "
                        "(misura_v43.BackendV43): 200 unita exc native, formato a 25 kHz, rate ufficiale a segno, "
                        "ancoraggio v2, formule MK1 ufficiali, stessi semi"),
        "reproduction_tolerance": base["reproduction_tolerance"],
        "event_matching": {"tolerance_s": 0.1,
                           "rule": ("burst ancorati v4.2 e v4.3 accoppiati uno a uno, dal |dt| piu piccolo, se |dt| <= 0.1 s; "
                                    "v4.2 non accoppiato = tolto da v4.3; v4.3 non accoppiato = aggiunto da v4.3")},
        "small_height_fraction": 0.1,
        "small_height_definition": ("frazione dei burst tolti con altezza del rate (all'ancora) < 10% della mediana delle "
                                    "altezze v4.2 della stessa traccia; solo descrittiva"),
        "outcome_rule": base["outcome_rule"], "late_definitions": base["late_definitions"],
        "D_late_targets_note": ("D_late principale: bersagli reali v4.2 del job 147745 (invariati, per confronto). D_late "
                                "rispetto ai bersagli reali rimisurati con v4.3 riportato a parte."),
        "targets": targets, "circuits": circuits,
        "phase1": {"source_job": 147745, "source_run": RUN_147745, "tasks": tasks,
                   "gate": ("per ogni task: stato v4.2, ancore, tempi (1e-9 s), 5 statistiche v4.2 e 5 ufficiali "
                            "(rtol 1e-8, atol 1e-10), numero di picchi ufficiali uguali al job 147745; se un task "
                            "fallisce i numeri v4.3 della fase 1 non vengono usati e la fase 2 non parte")},
        "phase2": {"source_job": 147140, "source_run": RUN_147140,
                   "raw_plan": {"path": RUN_147140 + "/raw_plan.json", "sha256": sha(raw_plan_path)},
                   "rows_file": "fase2_righe.json", "rows_file_sha256": sha(PKG / "fase2_righe.json"),
                   "n_rows": 1024, "missing_raws": missing, "gate_rows": gate_rows,
                   "gate_rule": "le 20 righe misurate con row_id minore, misurate anche con v4.2: stesso confronto della fase 1",
                   "order_seed": 20261021,
                   "order_rule": ("prima le 20 righe del controllo, poi le altre in una permutazione fissa (seme 20261021) "
                                  "delle righe misurate ordinate per row_id: un risultato parziale e un sottoinsieme casuale"),
                   "cv_irregular_threshold": 0.3, "cv_metronome_threshold": 0.1, "min_late_bursts": 4,
                   "bootstrap": {"n": 500, "seed": 0}, "top_k": 10,
                   "auc_reference": "outputs/analisi_cv_transiente/vicini_e_parametri.py"},
        "inputs": {"mk1_options": base["inputs"]["mk1_options"]},
        "author_module_sha256": base["author_module_sha256"],
        "frozen_sha256": frozen,
        "fixture_sha256": {"fixture_utsa_base_counts.npz": sha(PKG / "fixture_utsa_base_counts.npz"),
                           "fixture_regressione_v43.json": sha(PKG / "fixture_regressione_v43.json")},
        "resources": {"partition": "ulow", "cpus": 16, "mem": "64G", "time": "12:00:00", "workers": 8,
                      "signal": "B:USR1@1200"},
        "worker_rss_limit_gb": 7.0,
        "per_task_walltime_s": 1800, "soft_walltime_s": 42000, "report_reserve_s": 2400,
    }
    dump(PKG / "PROTOCOLLO.json", spec)
    print("PROTOCOLLO.json scritto:", len(tasks), "task fase 1;", len(rows), "righe fase 2;", len(missing), "mancanti")


if __name__ == "__main__":
    main()
