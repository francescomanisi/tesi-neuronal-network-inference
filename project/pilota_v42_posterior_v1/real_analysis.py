#!/usr/bin/env python3
"""Analisi dei reali UTSA con lo STESSO backend MK1 delle simulazioni.

Contratto degli esiti (allineato a `mk1_backend`): un blocco e UTILIZZABILE solo se
lo stato dell'estrazione e `measured`. Gli altri esiti sono esclusioni legittime
con motivo esplicito:

* `no_bursts_legitimate`   -> nessun burst ancorato;
* `insufficient_bursts`    -> meno di due burst ancorati;
* `insufficient_statistic` -> statistica non definita su una traccia completa;
* `excluded_feature_domain`-> feature fuori dal dominio del contratto.

Per il CONDIZIONAMENTO primario serve anche un minimo dichiarato di burst ancorati
(`MIN_ANCHORS = 5`): un bersaglio con 1-4 eventi resta esplicitamente NON
eleggibile, con il conteggio che lo motiva. Lo stato `measured` con almeno 5
eventi e la condizione necessaria; il gate di supporto decide poi se il bersaglio
sta dentro la zona condizionata.

Struttura congelata: tutti e otto gli ingressi fissi di `UTSA_INPUTS.json`,
registrazione intera e blocchi NON sovrapposti da 200.1 s, bersaglio = blocco 4
[800.4, 1000.5) s per OGNI registrazione (scelto a priori), sintesi di blocchi e
registrazione intera come diagnostica di stazionarieta.

Robustezza (revisione): ogni finestra analizzata e messa in cache su disco
(`window_<tag>.json`) con la sua impronta di ingresso, cosi una ripresa non
ricalcola i blocchi gia fatti; un `should_stop()` cooperativo interrompe l'analisi
fra una finestra e l'altra lasciando copertura parziale DICHIARATA.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import feature_contract as fc
import mk1_backend
import observation

PRIORITY_TARGETS = (5, 6, 0)
PRIORITY_LABELS = {5: "baseline", 6: "CGP", 0: "Bic"}
MAX_BLOCKS_DEFAULT = 0
MIN_ANCHORS = 5
SIM_GRID_HZ = observation.SIM_SPIKE_FS
CALIBRATION_NOTE = (
    "La calibrazione di questo pilota e fatta su blocchi indipendenti di 200.1 s: "
    "le simulazioni durano 200.1 s e il bersaglio e un blocco indipendente di "
    "200.1 s, quindi training e bersaglio condividono la stessa durata. Le finestre "
    "U riviste erano invece calibrate sull'intera registrazione (~1800 s). La "
    "differenza fra le due calibrazioni e registrata blocco per blocco: il buon "
    "accordo (>90%) misurato sulle U NON si trasferisce automaticamente alla "
    "pipeline a blocchi e non viene rivendicato.")


class RealAnalysisError(RuntimeError):
    pass


def _json(path, payload):
    import json_safe
    json_safe.write_json(path,payload)


def _read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def utsa_label(index):
    """Etichetta dell'ingresso nell'ordine congelato del file."""
    return "UTSA%02d" % int(index)


def window_record(index, length_s=observation.BENCHMARK_DURATION_S):
    start = int(index) * float(length_s)
    return {"block_index": int(index), "start_s": start, "end_s": start + float(length_s)}


def window_key(start_s, length_s, spike_fs, options_sha, channels):
    return {"start_s": float(start_s), "length_s": float(length_s),
            "spike_fs_hz": float(spike_fs), "options_sha256": str(options_sha),
            "channels": int(channels)}


def analyse_window(backend, channels, spike_fs, start_s, length_s, out_dir, tag,
                   cache_key):
    """Una finestra: cache su disco, altrimenti taglio + estrazione MK1."""
    cache_path = Path(out_dir) / (tag + ".json")
    cached = _read_json(cache_path)
    if cached and cached.get("cache_key") == cache_key:
        record = cached["record"]
        record["from_cache"] = True
        return record
    segment = observation.segment_channels(channels, start_s, length_s)
    record, trace = backend.extract(segment, spike_fs, length_s)
    np.savez_compressed(Path(out_dir) / (tag + "_rate_trace.npz"), t=trace["t"],
                        rate=trace["rate"], burst_times=trace["burst_times"],
                        burst_heights=trace["burst_heights"])
    payload = {"cache_key": cache_key, "record": record}
    _json(cache_path, payload)
    record = dict(record)
    record["from_cache"] = False
    return record


def block_entry(record, block_index):
    outcome = record.get("outcome") or {}
    return {
        **window_record(block_index), "state": record["state"],
        "features": record.get("features"),
        "anchored_bursts": record["burst"]["anchored"],
        "frequency_hz":record["burst"]["anchored"]/observation.BENCHMARK_DURATION_S,
        "v42_events": record["detection"]["v42_total"],
        "negative_rate_samples": record["rate"]["negative_samples"],
        "rate_signed_min": record["rate"]["min"],
        "reason": outcome.get("reason"),
        "legitimate": bool(record.get("legitimate_outcome")),
        "from_cache": bool(record.get("from_cache")),
        "context_limitation": ("blocco analizzato indipendentemente: nessun contesto "
                               "prima dell'inizio del blocco"),
    }


def block_vs_full(blocks, full, primary_index=observation.PRIMARY_BLOCK_INDEX):
    """Differenze fra calibrazione a blocchi e calibrazione sull'intera registrazione."""
    measured = [block for block in blocks if block["state"] == "measured"
                and block["features"]]
    rows = []
    for name in fc.FEATURES_4:
        full_value = (full.get("features") or {}).get(name)
        primary = next((block for block in blocks
                        if block["block_index"] == int(primary_index)), None)
        primary_value = (primary or {}).get("features", {}).get(name) \
            if primary and primary.get("features") else None
        per_block = [block["features"][name] for block in measured]
        row = {"feature": name, "full_recording": full_value,
               "primary_block": primary_value, "blocks_measured": len(per_block),
               "block_min": min(per_block) if per_block else None,
               "block_median": (float(np.median(per_block)) if per_block else None),
               "block_max": max(per_block) if per_block else None,
               "log10_ratio_primary_over_full": None,
               "log10_ratio_median_over_full": None}
        if full_value and primary_value and full_value > 0 and primary_value > 0:
            row["log10_ratio_primary_over_full"] = float(
                np.log10(primary_value / full_value))
        if (full_value and row["block_median"] and full_value > 0
                and row["block_median"] > 0):
            row["log10_ratio_median_over_full"] = float(
                np.log10(row["block_median"] / full_value))
        rows.append(row)
    return {"rows": rows, "note": CALIBRATION_NOTE,
            "full_recording_state": full.get("state"),
            "full_recording_anchored_bursts": (full.get("burst") or {}).get("anchored")}


def primary_target(blocks, index, label, condition):
    """Bersaglio primario: misurabile, con abbastanza eventi, altrimenti esplicito."""
    window = observation.primary_block_window(index)
    block = next((item for item in blocks if item["block_index"] == int(index)), None)
    base = {"block_index": int(index), "window_s": window,
            "condition_provisional": condition,
            "priority": PRIORITY_LABELS.get(int(label[4:]) if label.startswith("UTSA")
                                            else None),
            "required_min_anchors": MIN_ANCHORS}
    if block is None:
        return {**base, "state": "missing", "features": None, "anchored_bursts": None,
                "reason": ("registrazione piu corta del blocco " + str(index) +
                           ": il bersaglio resta esplicito e non viene sostituito"),
                "eligible": False}
    if block["state"] != "measured" or not block["features"]:
        return {**base, "state": block["state"], "features": None,
                "anchored_bursts": block["anchored_bursts"],
                "reason": block["reason"] or ("estrazione non misurabile: " +
                                              str(block["state"])),
                "eligible": False}
    if int(block["anchored_bursts"]) < MIN_ANCHORS:
        return {**base, "state": "insufficient_anchors", "features": None,
                "anchored_bursts": block["anchored_bursts"],
                "reason": ("servono almeno " + str(MIN_ANCHORS) + " burst ancorati per "
                           "condizionare; trovati " +
                           str(block["anchored_bursts"])),
                "eligible": False}
    return {**base, "state": "measured", "features": block["features"],
            "anchored_bursts": block["anchored_bursts"], "reason": None,
            "eligible": True}


def analyse_recording(backend, entry, index, out_root, max_blocks=MAX_BLOCKS_DEFAULT,
                      should_stop=None):
    """Un ingresso UTSA: registrazione intera, blocchi, bersaglio primario."""
    label = utsa_label(index)
    out_dir = Path(out_root) / label
    out_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(entry["path"])
    channels, spike_fs, duration, meta, import_info = observation.load_recording(folder)
    condition = observation.condition_label(entry["id"])
    report = {
        "label": label, "index": int(index), "recording": entry["id"],
        "path": str(folder), "condition_provisional": condition,
        "channels": len(channels), "spike_fs_hz": float(spike_fs),
        "duration_s": float(duration),
        "metadata": {"fs": meta["fs"], "nchans": meta["nchans"],
                     "tick_us": meta["tick_us"],
                     "declared_duration_s": meta.get("declared_duration_s"),
                     "duration_consistent": meta.get("duration_consistent")},
        "spike_import": import_info, "backend": backend.provenance,
        "grid": {"real_hz": float(spike_fs), "simulations_hz": float(SIM_GRID_HZ),
                 "caveat": ("la griglia di arrotondamento delle simulazioni e "
                            "dichiarata a 25 kHz; questa registrazione usa la sua "
                            "frequenza di campionamento reale")},
    }
    key_full = window_key(0.0, duration, spike_fs, backend.options_sha256, len(channels))
    full = analyse_window(backend, channels, spike_fs, 0.0, duration, out_dir, "full",
                          key_full)
    report["full_recording"] = {
        "state": full["state"], "features": full.get("features"),
        "anchored_bursts": full["burst"]["anchored"],
        "reason": (full.get("outcome") or {}).get("reason")}
    starts = observation.block_starts(duration)
    if max_blocks and int(max_blocks) > 0:
        starts = starts[:int(max_blocks)]
    blocks, stopped = [], False
    for block_index, start in enumerate(starts):
        if should_stop is not None and should_stop():
            stopped = True
            break
        key = window_key(start, observation.BENCHMARK_DURATION_S, spike_fs,
                         backend.options_sha256, len(channels))
        record = analyse_window(backend, channels, spike_fs, start,
                                observation.BENCHMARK_DURATION_S, out_dir,
                                "block%02d" % block_index, key)
        blocks.append(block_entry(record, block_index))
    report["blocks"] = blocks
    report["block_count"] = len(blocks)
    report["block_coverage"] = {"expected": len(starts), "done": len(blocks),
                               "stopped_early": bool(stopped)}
    states = {}
    for block in blocks:
        states[block["state"]] = states.get(block["state"], 0) + 1
    report["block_states"] = states
    report["primary_target"] = primary_target(blocks, observation.PRIMARY_BLOCK_INDEX,
                                             label, condition)
    report["block_vs_full"] = block_vs_full(blocks, full, observation.PRIMARY_BLOCK_INDEX)
    _json(out_dir / "recording.json", report)
    return report


def analyse_all(backend, out_root, inputs_path=None, max_blocks=MAX_BLOCKS_DEFAULT,
                progress=None, should_stop=None):
    entries, source = observation.load_utsa_inputs(inputs_path)
    reports, skipped = [], []
    for index, entry in enumerate(entries):
        if should_stop is not None and should_stop():
            skipped = [utsa_label(value) for value in range(index, len(entries))]
            break
        if progress is not None:
            progress(utsa_label(index))
        reports.append(analyse_recording(backend, entry, index, out_root, max_blocks,
                                         should_stop))
    primary = [{"label": report["label"], "index": report["index"],
                "condition_provisional": report["condition_provisional"],
                "priority": PRIORITY_LABELS.get(report["index"]),
                "priority_rank": (list(PRIORITY_TARGETS).index(report["index"])
                                  if report["index"] in PRIORITY_TARGETS else None),
                "state": report["primary_target"]["state"],
                "eligible": report["primary_target"]["eligible"],
                "anchored_bursts": report["primary_target"]["anchored_bursts"],
                "reason": report["primary_target"]["reason"],
                "features": report["primary_target"]["features"],
                "window_s": report["primary_target"]["window_s"]}
               for report in reports]
    block_states = {}
    for report in reports:
        for state, count in (report.get("block_states") or {}).items():
            block_states[state] = block_states.get(state, 0) + count
    summary = {
        "inputs_source": source, "recordings": len(reports),
        "recordings_skipped_by_stop": skipped,
        "complete": not skipped,
        "primary_block_index": observation.PRIMARY_BLOCK_INDEX,
        "min_anchors_for_primary": MIN_ANCHORS,
        "primary_backend": "MK1 + v4.2 + ancoraggio v2 (stesso backend delle simulazioni)",
        "primary_targets": primary,
        "block_states": block_states,
        "priority_order": [{"index": index, "label": utsa_label(index),
                            "condition_provisional": PRIORITY_LABELS.get(index)}
                           for index in PRIORITY_TARGETS],
        "label_caveat": ("le etichette delle condizioni vengono dai nomi dei file e sono "
                         "provvisorie: nessuna interpretazione causale del farmaco"),
        "all_recordings_have_sixty_channels": all(report["channels"] == 60
                                                 for report in reports),
        "channel_counts": {report["label"]: report["channels"] for report in reports},
        "grids": {report["label"]: report["grid"] for report in reports},
        "calibration": {
            "training_and_target": "blocchi indipendenti di 200.1 s",
            "reviewed_u_windows": "calibrazione sull'intera registrazione (~1800 s)",
            "simulation_grid_hz": float(SIM_GRID_HZ),
            "note": CALIBRATION_NOTE,
            "no_automatic_transfer_claim": True},
        "block_vs_full": {report["label"]: report["block_vs_full"]["rows"]
                          for report in reports},
    }
    _json(Path(out_root) / "inputs_summary.json", summary)
    return summary


def eligible_targets(summary, support_results):
    """Condizioni eleggibili in priorita fissa: misurate, con eventi e supporto."""
    by_label = {item["label"]: item for item in support_results}
    eligible, skipped = [], []
    for index in PRIORITY_TARGETS:
        label = utsa_label(index)
        target = next((item for item in summary["primary_targets"]
                       if item["label"] == label), None)
        if target is None or not target.get("eligible") or not target.get("features"):
            reason = (target or {}).get("reason") or "bersaglio primario non eleggibile"
            skipped.append({"label": label, "reason": reason,
                            "state": (target or {}).get("state", "missing"),
                            "anchored_bursts": (target or {}).get("anchored_bursts"),
                            "priority": PRIORITY_LABELS.get(index)})
            continue
        verdict = by_label.get(label) or {}
        if verdict.get("supported") is not True:
            skipped.append({"label": label,
                            "reason": "gate di supporto: " + str(verdict.get("state")),
                            "state": verdict.get("state"),
                            "priority": PRIORITY_LABELS.get(index)})
            continue
        eligible.append({"label": label, "index": index,
                         "condition_provisional": PRIORITY_LABELS.get(index),
                         "features": target["features"], "window_s": target["window_s"],
                         "anchored_bursts": target["anchored_bursts"]})
    return {"eligible": eligible, "skipped": skipped,
            "rule": ("priorita fissa " + ", ".join(utsa_label(i)
                                                   for i in PRIORITY_TARGETS) +
                     "; nessuna sostituzione con la registrazione piu favorevole")}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analisi dei reali UTSA (MK1 condiviso).")
    parser.add_argument("--options", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, default=None)
    parser.add_argument("--max-blocks", type=int, default=MAX_BLOCKS_DEFAULT)
    args = parser.parse_args(argv)
    backend = mk1_backend.Backend(args.options)
    summary = analyse_all(backend, args.out, args.inputs, args.max_blocks,
                          progress=lambda label: print("Analisi " + label, flush=True))
    print(json.dumps({"recordings": summary["recordings"],
                      "sixty_channels": summary["all_recordings_have_sixty_channels"],
                      "complete": summary["complete"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
