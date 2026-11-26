#!/usr/bin/env python3
"""Job di verifica dello spettro: nessun training, nessuna nuova simulazione.

Legge (solo lettura) dal run `nsf_ricostruzione_v1`:
- `staged/{train,validation,test}.npz`: row_id e 6 feature delle 102526 righe
  accettate dal QC del training (lo stesso sottoinsieme usato per addestrare);
- `target/spikes_seconds_200p1.pickle` e `target/analysis_options.pickle`: il
  riferimento Demo 2 ritagliato e le opzioni di analisi usate da riferimento e PPC;
- `ppc/candidates/*/simulation_raw.pickle` + `analysis.json` (e i 4 recuperati in
  `recupero_v1/candidates`): le 120 simulazioni del PPC e le loro metriche di forma.

Dal CSV di training nello ZIP legge le colonne `psd_*` e alcune feature di burst
candidate SOLO per le righe accettate, verificando riga per riga che le 6 feature
coincidano con lo staging (allineamento delle righe).

Lo spettro del riferimento e delle simulazioni e calcolato con la funzione
ufficiale `compute_summary_features` e `do_psd=True` (unica modifica alle opzioni
salvate), riga `exc_rate`: e la stessa riga scritta nel CSV di training
(`analysis_runners`, `summary_psd.loc['exc_rate']`).

Scrive tutto in `<run>/verifica_spettro_v1` (suffisso temporale se esiste).
Exit code: 0 completato; 2 errore.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import sys
import tarfile
import time
import traceback

import numpy as np

import feature_contract as fc
import json_safe
import spectral_check as sc
import table_io

EXTRA_BURST = ["burst_onset_time_mean", "burst_onset_time_std", "burst_corr_mean",
               "burst_corr_std", "burst_width_std", "burst_interval_std",
               "burst_peak_fr_mean", "burst_numsubpeaks_std", "burst_mean_fr_std"]
SHAPE_KEYS = ["rise_10_90_s", "decay_90_10_s", "width_50_s", "late_area_fraction",
              "occupancy80_first_second", "time_above50_postpeak_s", "tail_level_2p5_3"]
SPLITS = ("train", "validation", "test")
ANALYSIS_SEED = 2026093003
ARMS = ("controllo_ufficiale", "nsf6_ricostruito")


class VerificationError(RuntimeError):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    print("[%s] %s" % (datetime.now(timezone.utc).strftime("%H:%M:%S"), message), flush=True)


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def output_dir(run, name):
    out = Path(run) / name
    if out.exists():
        out = Path(run) / (name + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True)
    return out


# --------------------------------------------------------------------------- #
# Training: righe accettate dal QC
# --------------------------------------------------------------------------- #
def load_staged(run):
    ids, feats, split = [], [], []
    for name in SPLITS:
        path = Path(run) / "staged" / (name + ".npz")
        if not path.is_file():
            raise VerificationError("Staging assente: " + str(path))
        with np.load(path) as archive:
            ids.append(np.asarray(archive["row_id"], dtype=np.int64))
            feats.append(np.asarray(archive["features"], dtype=float))
            split.append(np.full(len(archive["row_id"]), name))
    ids, feats, split = np.concatenate(ids), np.vstack(feats), np.concatenate(split)
    order = np.argsort(ids, kind="stable")
    if len(np.unique(ids)) != len(ids):
        raise VerificationError("row_id duplicati nello staging")
    return ids[order], feats[order], split[order]


def numeric_block(chunk, columns, rows):
    """Blocco numerico; le colonne non numeriche diventano NaN (mai zero)."""
    import pandas as pd
    block = chunk[columns].iloc[rows]
    if all(pd.api.types.is_numeric_dtype(dtype) for dtype in block.dtypes):
        return block.to_numpy(dtype=float)
    return block.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def read_training_columns(zip_path, member, row_ids, staged_features, expected_bytes=None):
    """PSD + burst extra per le righe accettate, con controllo di allineamento."""
    header, sep = table_io.read_header(zip_path, member)
    psd_cols = [c for c in header if c.startswith("psd_")]
    extra = [c for c in EXTRA_BURST if c in header]
    missing = [c for c in fc.FEATURES_6 if c not in header]
    if missing or not psd_cols:
        raise VerificationError("Colonne assenti nel CSV: " + ", ".join(missing or ["psd_*"]))
    if expected_bytes is not None:
        import zipfile
        with zipfile.ZipFile(zip_path) as archive:
            if archive.getinfo(member).file_size != expected_bytes:
                raise VerificationError("Dimensione del CSV nello ZIP diversa dall'atteso")
    import pandas as pd
    usecols = list(fc.FEATURES_6) + extra + psd_cols
    psd = np.full((len(row_ids), len(psd_cols)), np.nan, dtype=np.float32)
    extra_values = np.full((len(row_ids), len(extra)), np.nan)
    csv_features = np.full((len(row_ids), len(fc.FEATURES_6)), np.nan)
    seen = np.zeros(len(row_ids), dtype=bool)
    total = 0
    started = time.monotonic()
    with table_io.table_stream(zip_path, member) as stream:
        reader = pd.read_csv(stream, sep=sep, usecols=usecols, chunksize=table_io.CHUNK,
                             low_memory=False)
        for chunk in reader:
            first = total + 1
            total += len(chunk)
            ids = np.arange(first, total + 1, dtype=np.int64)
            pos = np.searchsorted(row_ids, ids)
            pos_ok = pos < len(row_ids)
            hit = np.zeros(len(ids), dtype=bool)
            hit[pos_ok] = row_ids[pos[pos_ok]] == ids[pos_ok]
            if hit.any():
                local = np.flatnonzero(hit)
                target = pos[local]
                psd[target] = numeric_block(chunk, psd_cols, local).astype(np.float32)
                if extra:
                    extra_values[target] = numeric_block(chunk, extra, local)
                csv_features[target] = numeric_block(chunk, fc.FEATURES_6, local)
                seen[target] = True
            if total % 100000 == 0:
                log("CSV: %d righe lette, %d accettate trovate (%.0f s)" % (
                    total, int(seen.sum()), time.monotonic() - started))
    aligned = np.isclose(csv_features, staged_features, rtol=1e-9, atol=1e-12) | (
        np.isnan(csv_features) & np.isnan(staged_features))
    alignment = {"rows_total": int(total), "rows_requested": int(len(row_ids)),
                 "rows_found": int(seen.sum()),
                 "rows_feature_mismatch": int((~aligned.all(1)).sum()),
                 "seconds": time.monotonic() - started}
    if alignment["rows_found"] != len(row_ids) or alignment["rows_feature_mismatch"]:
        raise VerificationError("Righe del CSV non allineate allo staging: " +
                                json.dumps(alignment))
    return {"psd": psd, "psd_columns": psd_cols, "extra": extra_values,
            "extra_columns": extra, "alignment": alignment, "n_columns": len(header)}


# --------------------------------------------------------------------------- #
# Spettri calcolati con la funzione ufficiale
# --------------------------------------------------------------------------- #
def automind_modules():
    """Ordine di import richiesto da AutoMIND: brian2, sim, poi utils."""
    import brian2 as b2
    from automind.sim import b2_interface, runners  # noqa: F401
    from automind.utils import analysis_utils
    return b2.second, analysis_utils


def psd_options(analysis_options):
    options = deepcopy(analysis_options)
    before = options["params_analysis"].get("do_psd")
    options["params_analysis"]["do_psd"] = True
    keys = {k: options["params_analysis"].get(k) for k in
            ("nperseg_ratio", "noverlap_ratio", "analysis_window", "dt_poprate", "f_lim")}
    return options, {"do_psd_before": before, "do_psd_used": True,
                     "psd_settings": {k: (str(v) if v is not None else None)
                                      for k, v in keys.items()}}


def spectrum_of(spikes, options, compute, seed=ANALYSIS_SEED):
    """(f_axis, psd exc_rate, riga di burst) da compute_summary_features."""
    np.random.seed(int(seed))
    result = compute(deepcopy(spikes), options)
    frame = result.get("summary_psd")
    if frame is None or "exc_rate" not in frame.index:
        raise VerificationError("summary_psd senza la riga exc_rate")
    f_axis = sc.f_axis_from_columns(list(frame.columns))
    psd = np.asarray(frame.loc["exc_rate"].to_numpy(), dtype=float)
    bursts = result.get("summary_bursts")
    row = bursts.iloc[0].to_dict() if bursts is not None and len(bursts) == 1 else {}
    return f_axis, psd, row


def ppc_items(run):
    plan = read_json(Path(run) / "ppc" / "ppc_plan.json", {}) or {}
    items = plan.get("items") or []
    if not items:
        raise VerificationError("ppc_plan.json assente o vuoto")
    recovered = None
    for candidate in sorted(Path(run).glob("recupero_v1*")):
        if (candidate / "recupero_status.json").is_file():
            recovered = candidate
    return items, recovered


def shape_metrics(analysis):
    summary = ((analysis or {}).get("quality") or {}).get("summary") or {}
    if summary.get("state") != "qc_comparable":
        return {key: None for key in SHAPE_KEYS}
    return {key: summary.get(key + "_median") for key in SHAPE_KEYS}


def ppc_spectra(run, options, compute, f_ref):
    items, recovered = ppc_items(run)
    rows = []
    for item in items:
        folder = Path(run) / "ppc" / "candidates" / item["task"]
        rec = (recovered / "candidates" / item["task"]) if recovered else None
        status = read_json(rec / "status.json") if rec and (rec / "status.json").is_file() \
            else read_json(folder / "status.json", {})
        analysis = read_json(rec / "analysis.json") if rec and (rec / "analysis.json").is_file() \
            else read_json(folder / "analysis.json", {})
        row = {"task": item["task"], "arm": item["arm"], "circuit": item["circuit"],
               "replicate": item["replicate"], "state": (status or {}).get("state"),
               "psd": None, "bursts": {}, "shape": shape_metrics(analysis), "error": None}
        raw = folder / "simulation_raw.pickle"
        if row["state"] == "early_stopped" or (status or {}).get("early_stopped"):
            row["error"] = "early_stopped: durata inferiore a 200.1 s, spettro non confrontabile"
        elif not raw.is_file():
            row["error"] = "simulation_raw.pickle assente"
        else:
            try:
                with raw.open("rb") as handle:
                    params_out, spikes, _ = pickle.load(handle)
                working = dict(spikes)
                working["t_end"] = 200.1
                f_axis, psd, bursts = spectrum_of(working, options, compute)
                if len(f_axis) != len(f_ref) or not np.allclose(f_axis, f_ref):
                    raise VerificationError("asse delle frequenze diverso dal riferimento")
                row["psd"], row["bursts"] = psd, bursts
            except Exception as exc:
                row["error"] = type(exc).__name__ + ": " + str(exc)
        rows.append(row)
        log("PPC %s: %s" % (item["task"], "ok" if row["psd"] is not None else row["error"]))
    return rows


# --------------------------------------------------------------------------- #
# Analisi
# --------------------------------------------------------------------------- #
def analyse(training, reference, ppc_rows, staged_features, split, official_filter=None,
            seed=20261001):
    rng = np.random.default_rng(seed)
    f_axis = sc.f_axis_from_columns(training["psd_columns"])
    if len(f_axis) != len(reference["f_axis"]) or not np.allclose(f_axis, reference["f_axis"]):
        raise VerificationError("Asse delle frequenze del riferimento diverso dal training")
    psd = training["psd"].astype(float)
    log_psd = sc.safe_log10(psd)
    good = sc.manual_filter_logPSD(log_psd, f_axis)
    filter_check = None
    if official_filter is not None:
        official = np.asarray(official_filter(log_psd, f_axis), dtype=bool)
        filter_check = {"identical_to_official": bool(np.array_equal(official, good)),
                        "official_good": int(official.sum()), "copy_good": int(good.sum())}
    ref_psd = reference["psd"].reshape(1, -1)
    ref_good = bool(sc.manual_filter_logPSD(sc.safe_log10(ref_psd), f_axis)[0])
    train_mask = good & (split == "train")
    result = {"f_axis": {"n": int(len(f_axis)), "min": float(f_axis[0]), "max": float(f_axis[-1]),
                         "step": float(np.median(np.diff(f_axis)))},
              "filter": {"rows": int(len(good)), "kept": int(good.sum()),
                         "dropped": int((~good).sum()), "reference_passes": ref_good,
                         "copy_vs_official": filter_check},
              "support": {}, "criteria": sc.CRITERIA}

    # 1. Supporto, per banda di frequenze
    for band in sc.SUPPORT_BANDS:
        train_norm, _ = sc.normalized(psd[train_mask], f_axis, band)
        ref_norm, _ = sc.normalized(ref_psd, f_axis, band)
        ok = np.isfinite(train_norm).all(1)
        check = sc.support_check(train_norm[ok], ref_norm[0], rng)
        key = "%g-%g Hz" % band
        result["support"][key] = {k: v for k, v in check.items()
                                  if k not in ("knn_null", "mahalanobis_train", "residual_null")}
        result["support"][key]["verdict"] = sc.support_verdict(
            [check["mahalanobis_percentile"], check["knn_percentile"],
             check["residual_percentile"]])
        result["support"][key]["_null"] = {"knn": check["knn_null"],
                                           "maha": check["mahalanobis_train"],
                                           "resid": check["residual_null"]}

    # 2. Rumore di fondo
    dyn_train = sc.dynamic_range(psd[good], f_axis)
    dyn_ref = float(sc.dynamic_range(ref_psd, f_axis)[0])
    result["noise_floor"] = {"reference": dyn_ref,
                             "train": sc.quantile_position(dyn_ref, dyn_train),
                             "_train_values": dyn_train}

    # 3. Potenze di banda: supporto marginale e ridondanza con le 4 temporali
    bp_train = sc.band_powers(psd[good], f_axis)
    bp_ref = sc.band_powers(ref_psd, f_axis)[0]
    temporal = np.log10(np.clip(staged_features[good][:, :4], 1e-12, None))
    names = sc.band_names()
    result["bands"] = {}
    for i, name in enumerate(names):
        result["bands"][name] = {
            "reference": float(bp_ref[i]) if np.isfinite(bp_ref[i]) else None,
            "train": sc.quantile_position(bp_ref[i], bp_train[:, i]),
            "r2_from_4_temporal": sc.r2_from_predictors(bp_train[:, i], temporal)}
    result["_bp_train"] = bp_train
    result["_bp_ref"] = bp_ref

    # 4. Feature di burst: le 2 morfologiche usate e le candidate
    result["burst_features"] = {}
    for i, name in enumerate(fc.FEATURES_6):
        result["burst_features"][name] = {
            "reference": reference["bursts"].get(name),
            "train": sc.quantile_position(reference["bursts"].get(name),
                                          staged_features[:, i]),
            "r2_from_4_temporal": None if i < 4 else sc.r2_from_predictors(
                staged_features[:, i], np.log10(np.clip(staged_features[:, :4], 1e-12, None)))}
    for i, name in enumerate(training["extra_columns"]):
        values = training["extra"][:, i]
        transformed = np.log10(np.clip(values, 1e-12, None)) if np.nanmin(values) >= 0 else values
        result["burst_features"][name] = {
            "reference": reference["bursts"].get(name),
            "train": sc.quantile_position(reference["bursts"].get(name), values),
            "r2_from_4_temporal": sc.r2_from_predictors(
                transformed, np.log10(np.clip(staged_features[:, :4], 1e-12, None)))}

    # 5. Forma sulle simulazioni del PPC
    with_psd = [row for row in ppc_rows if row["psd"] is not None]
    if with_psd:
        psd_ppc = np.vstack([row["psd"] for row in with_psd])
        bp_ppc = sc.band_powers(psd_ppc, f_axis)
        shape = np.array([[row["shape"].get(k) if row["shape"].get(k) is not None else np.nan
                           for k in SHAPE_KEYS] for row in with_psd], dtype=float)
        extra_names = ["burst_onset_time_mean", "burst_corr_mean", "burst_width_std"]
        extra_ppc = np.array([[row["bursts"].get(n, np.nan) for n in extra_names]
                              for row in with_psd], dtype=float)
        table = sc.correlation_table(bp_ppc, names, shape, SHAPE_KEYS)
        table_extra = sc.correlation_table(extra_ppc, extra_names, shape, SHAPE_KEYS)
        verdict, best = sc.shape_verdict(table)
        verdict_extra, best_extra = sc.shape_verdict(table_extra)
        result["shape"] = {"n_ppc_with_spectrum": len(with_psd),
                           "n_ppc_with_shape": int(np.isfinite(shape).all(1).sum()),
                           "bands_vs_shape": table, "verdict_bands": verdict,
                           "best_bands": best, "extra_vs_shape": table_extra,
                           "verdict_extra": verdict_extra, "best_extra": best_extra}
        result["_ppc"] = {"bp": bp_ppc, "shape": shape,
                          "arms": [row["arm"] for row in with_psd], "psd": psd_ppc}
    else:
        result["shape"] = {"n_ppc_with_spectrum": 0, "verdict_bands": "non valutabile",
                           "verdict_extra": "non valutabile"}
    result["ppc_missing"] = {row["task"]: row["error"] for row in ppc_rows
                             if row["psd"] is None}
    result["_train_log_psd_quantiles"] = {
        "raw": np.nanpercentile(log_psd[good], [5, 25, 50, 75, 95], axis=0),
        "f_axis": f_axis}
    norm_band = (0.5, 50.0)
    norm_train, _ = sc.normalized(psd[train_mask], f_axis, norm_band)
    result["_train_norm_quantiles"] = {
        "band": norm_band,
        "q": np.nanpercentile(norm_train / 0.1, [5, 25, 50, 75, 95], axis=0)}
    return result


def overall_reading(result):
    supports = {k: v["verdict"] for k, v in result["support"].items()}
    low_bands_ok = any(v == "dentro il supporto" for k, v in supports.items()
                       if k in ("0.5-10 Hz", "0.5-20 Hz"))
    redundant = [n for n, v in result["bands"].items()
                 if v["r2_from_4_temporal"] is not None and
                 v["r2_from_4_temporal"] >= sc.CRITERIA["redundancy_r2_high"]]
    shape_ok = result["shape"].get("verdict_bands") == "informativo sulla forma"
    ref_filter = result["filter"]["reference_passes"]
    if low_bands_ok and shape_ok and ref_filter and len(redundant) < len(result["bands"]):
        decision = ("PROCEDERE: lo spettro in bassa frequenza del riferimento e dentro il "
                    "supporto del training, le potenze di banda sono legate alla forma e non "
                    "sono interamente spiegate dalle 4 temporali.")
    elif not low_bands_ok or not ref_filter:
        decision = ("NON PROCEDERE con lo spettro: il riferimento non e confrontabile con gli "
                    "spettri del training (supporto o filtro degli autori). Valutare il round "
                    "mirato di simulazioni con le tracce salvate.")
    else:
        decision = ("DA DISCUTERE: lo spettro e confrontabile ma porta poca informazione "
                    "sulla forma oltre le 4 temporali.")
    return {"supports": supports, "low_bands_in_support": low_bands_ok,
            "bands_redundant_with_temporal": redundant, "shape_informative": shape_ok,
            "reference_passes_author_filter": ref_filter, "decision": decision}


# --------------------------------------------------------------------------- #
# Orchestrazione
# --------------------------------------------------------------------------- #
def execute(args, modules=None):
    run = Path(args.run).resolve()
    out = output_dir(run, args.out_name)
    json_safe.write_json(out / "verifica_status.json", {"state": "running", "started_utc": utc(),
                                                        "run": str(run)})
    log("Staging: lettura row_id")
    row_ids, staged_features, split = load_staged(run)
    log("Staging: %d righe accettate" % len(row_ids))

    if modules is None:
        second, analysis_utils = automind_modules()
        compute = analysis_utils.compute_summary_features
        official_filter = analysis_utils.manual_filter_logPSD
    else:
        compute, official_filter = modules

    with (run / "target" / "analysis_options.pickle").open("rb") as handle:
        analysis_options = pickle.load(handle)
    options, option_info = psd_options(analysis_options)
    with (run / "target" / "spikes_seconds_200p1.pickle").open("rb") as handle:
        reference_spikes = pickle.load(handle)
    log("Riferimento: spettro con compute_summary_features (do_psd=True)")
    f_ref, psd_ref, bursts_ref = spectrum_of(reference_spikes, options, compute)
    target = (read_json(run / "target" / "target.json", {}) or {}).get("target", {})
    consistency = {name: {"target_json": target.get(name), "recomputed": bursts_ref.get(name)}
                   for name in fc.FEATURES_6}
    consistent = all(v["target_json"] is not None and v["recomputed"] is not None and
                     np.isclose(v["target_json"], v["recomputed"], rtol=1e-9, atol=1e-12)
                     for v in consistency.values())
    reference = {"f_axis": f_ref, "psd": psd_ref, "bursts": bursts_ref}

    log("Training: lettura colonne psd_* e burst per le righe accettate")
    training = read_training_columns(args.training_zip, args.member, row_ids, staged_features,
                                     args.expected_csv_bytes)
    log("Training: allineamento %s" % json.dumps(training["alignment"]))

    log("PPC: spettri delle simulazioni conservate")
    ppc_rows = ppc_spectra(run, options, compute, f_ref) if not args.skip_ppc else []

    log("Analisi")
    result = analyse(training, reference, ppc_rows, staged_features, split, official_filter)
    reading = overall_reading(result)
    meta = {"run": str(run), "training_zip": str(args.training_zip), "member": args.member,
            "csv_columns": training["n_columns"], "alignment": training["alignment"],
            "options": option_info, "reference_burst_consistency": consistency,
            "reference_burst_consistent_with_target": bool(consistent),
            "new_training": False, "new_simulations": 0, "finished_utc": utc()}

    import plots_spettro
    figures = plots_spettro.make_all(out / "figure", result, reference, f_ref)
    import report_spettro
    (out / "VERIFICA_SPETTRO.md").write_text(report_spettro.markdown(result, reading, meta,
                                                                     figures),
                                             encoding="utf-8", newline="\n")
    public = {key: value for key, value in result.items() if not key.startswith("_")}
    for band in public.get("support", {}).values():
        band.pop("_null", None)
    public["noise_floor"] = {k: v for k, v in result["noise_floor"].items()
                             if not k.startswith("_")}
    json_safe.write_json(out / "verifica_spettro.json", {"meta": meta, "reading": reading,
                                                         "result": public})
    np.savez_compressed(out / "spettri.npz", f_axis=f_ref, reference_psd=psd_ref,
                        train_log_psd_quantiles=result["_train_log_psd_quantiles"]["raw"],
                        ppc_psd=result.get("_ppc", {}).get("psd", np.zeros((0, len(f_ref)))),
                        ppc_arms=np.asarray(result.get("_ppc", {}).get("arms", []), dtype=str))
    json_safe.write_json(out / "verifica_status.json", {"state": "finished", "exit_code": 0,
                                                        "finished_utc": utc(),
                                                        "decision": reading["decision"]})
    archive = out / "verifica_spettro_da_condividere.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path != archive:
                tar.add(path, arcname=str(Path(out.name) / path.relative_to(out)))
    log("Rapporto: " + str(out / "VERIFICA_SPETTRO.md"))
    log("Archivio da scaricare: " + str(archive))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verifica dello spettro come condizionamento.")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--training-zip", required=True, type=Path)
    parser.add_argument("--member", default="training/MK1_summary_training_all.csv")
    parser.add_argument("--expected-csv-bytes", type=int, default=None)
    parser.add_argument("--out-name", default="verifica_spettro_v1")
    parser.add_argument("--skip-ppc", action="store_true")
    args = parser.parse_args(argv)
    try:
        code = execute(args)
    except Exception:
        traceback.print_exc()
        code = 2
    print("Exit code verifica: " + str(code))
    return code


if __name__ == "__main__":
    sys.exit(main())
