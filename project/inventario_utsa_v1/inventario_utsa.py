#!/usr/bin/env python3
"""Inventario e qualita' delle registrazioni UTSA (uscita SpiQ), senza simulazioni.

Per ogni cartella `.dat` prodotta da SpiQ (SPK/spk_*.txt + meta.toml):

1. legge frequenza e durata dai METADATI (`meta.toml`), mai assunte;
2. controlla gli spike (colonne, valori finiti, ordine, intervallo [0, durata));
3. scrive un NPZ nel formato del riferimento della Demo 2 (indici di campione,
   `fs`, `t_end`, `recording_name`), con un nome per registrazione;
4. calcola con AutoMIND le feature ufficiali sull'intera registrazione e prova la
   sensibilita' della soglia del rilevatore (rapporto ufficiale, 0.5, 0.2);
5. taglia la registrazione in segmenti da 200,1 s (la durata delle simulazioni)
   e su ciascuno calcola: feature ufficiali, posizione nel training (z del
   posterior ufficiale), metriche di forma e profilo del burst con la STESSA
   pipeline usata per la Demo 2 e per le simulazioni (`shape_features`);
6. per ogni segmento misura la distanza di forma S (formula congelata del Job 1)
   da ~1.800 simulazioni gia' eseguite (tabella inclusa): il minimo dice quanto il
   repertorio del modello si avvicina alla morfologia di quella registrazione.
   Per confronto: rispetto alla Demo 2 lo stesso minimo e' 1,30.

Nessun campionamento dal posterior, nessuna simulazione, nessun training.
"""
import argparse
import csv
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
import time
import traceback

import numpy as np

import json_safe
import quality_core
import round_protocol as rp
import shape_features

PACKAGE = Path(__file__).resolve().parent
PROTOCOL = json.loads((PACKAGE / "PROTOCOL_UTSA.json").read_text(encoding="utf-8"))
SEGMENT_S = float(PROTOCOL["segment_s"])
FEATURES_4 = list(PROTOCOL["features_4"])
EXTRA_OFFICIAL = list(PROTOCOL["official_extra"])
SHAPE_KEYS = list(rp.DISTANCE["scales"].keys())
ARCHIVE_NAME = "report_inventario_utsa_da_condividere.tar.gz"


class InventoryError(ValueError):
    """Dato di ingresso non valido: la registrazione viene esclusa con motivo."""


def log(message):
    print("[%s] %s" % (datetime.now(timezone.utc).strftime("%H:%M:%S"), message), flush=True)


# --------------------------------------------------------------------------- #
# Lettura dei dati SpiQ
# --------------------------------------------------------------------------- #
def parse_name(folder):
    """Organoide, condizione, data e ora dal nome della cartella `.dat`."""
    folder = Path(folder)
    stem = folder.name[:-4] if folder.name.endswith(".dat") else folder.name
    tokens = stem.split("-")
    date_index = next((i for i, tok in enumerate(tokens) if re.fullmatch(r"\d{8}", tok)), None)
    if date_index is None or date_index + 1 >= len(tokens):
        raise InventoryError("nome senza data MMDDYYYY e ora: " + folder.name)
    head = tokens[:date_index]
    div = next((tok for tok in head if re.fullmatch(r"\d+DIV", tok)), None)
    start = 3 if len(head) > 3 else len(head)
    condition_tokens = [tok for tok in head[start:] if tok != div]
    condition = "-".join(condition_tokens) or "sconosciuta"
    clock = tokens[date_index + 1]
    match = re.match(r"(\d{2})(\d{2})", clock)
    return {"recording": stem, "organoid": folder.parent.name, "device": "-".join(head[:3]),
            "div": div, "condition": condition, "is_baseline": condition.lower() == "base",
            "date_mmddyyyy": tokens[date_index], "time_hhmm": clock,
            "minutes_of_day": (int(match.group(1)) * 60 + int(match.group(2))) if match else None}


def read_meta(folder):
    """Frequenza e durata dai metadati MCS scritti da SpiQ (`meta.toml`)."""
    import tomllib
    path = Path(folder) / "meta.toml"
    if not path.is_file():
        raise InventoryError("meta.toml assente in " + str(folder))
    meta = tomllib.loads(path.read_text(encoding="utf-8", errors="replace"))
    info, chans = meta.get("info") or {}, meta.get("chans") or {}
    tick = float(chans.get("Tick", info.get("Tick", "nan")))
    nsamples = float(info.get("Nsamples", chans.get("Nsamples", "nan")))
    nchans = int(info.get("Nchans", chans.get("Nchans", 0)))
    if not np.isfinite(tick) or tick <= 0 or not np.isfinite(nsamples) or nsamples <= 0:
        raise InventoryError("Tick/Nsamples non validi in meta.toml")
    fs = 1e6 / tick
    duration = nsamples / fs
    declared_us = info.get("Data_Recording_0_Duration")
    consistent = None
    if declared_us is not None:
        consistent = bool(abs(float(declared_us) / 1e6 - duration) <= 1.0 / fs)
    return {"fs": fs, "duration_s": duration, "nchans": nchans, "tick_us": tick,
            "nsamples": int(nsamples), "declared_duration_s": (float(declared_us) / 1e6
                                                               if declared_us else None),
            "duration_consistent": consistent,
            "mea": info.get("Data_MeaName"), "date": info.get("Data_Date"),
            "channel_names": meta.get("channels_names") or {}}


def read_spikes(folder, meta):
    """Treni di spike per canale (secondi) da SPK/spk_*.txt, con controlli espliciti."""
    spk = Path(folder) / "SPK"
    files = sorted(spk.glob("spk_*.txt"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    if not files:
        raise InventoryError("nessun SPK/spk_*.txt in " + str(folder))
    trains, problems, empty = [], [], []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace").split()
        if not text:
            trains.append(np.zeros(0))
            empty.append(path.name)
            continue
        values = np.asarray(text, dtype=float)
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        columns = {len(line.split()) for line in lines}
        if columns != {2}:
            raise InventoryError("%s: colonne %s, attese 2" % (path.name, sorted(columns)))
        times = values.reshape(-1, 2)[:, 0]
        if not np.isfinite(times).all():
            raise InventoryError(path.name + ": tempi non finiti")
        if (times < 0).any() or (times >= meta["duration_s"]).any():
            raise InventoryError(path.name + ": tempi fuori da [0, durata)")
        if (np.diff(times) < 0).any():
            problems.append(path.name + ": tempi non ordinati (riordinati)")
            times = np.sort(times)
        trains.append(times)
    if meta["nchans"] and len(files) != meta["nchans"]:
        problems.append("file SPK %d diversi da Nchans %d" % (len(files), meta["nchans"]))
    return trains, {"files": len(files), "empty_channels": empty, "problems": problems,
                    "n_spikes": int(sum(len(t) for t in trains))}


def to_samples(trains, fs):
    """Secondi -> indici di campione (come il riferimento della Demo 2)."""
    out = np.empty(len(trains), dtype=object)
    for index, times in enumerate(trains):
        out[index] = np.round(np.asarray(times) * fs).astype(np.int64)
    return out


def segment(trains, start_s, length_s):
    """Spike in [start, start+length), riportati a partire da 0 s."""
    out = []
    for times in trains:
        times = np.asarray(times)
        mask = (times >= start_s) & (times < start_s + length_s)
        out.append(times[mask] - start_s)
    return out


def segment_starts(duration_s, length_s=SEGMENT_S):
    n = int(np.floor(duration_s / length_s + 1e-9))
    return [k * length_s for k in range(n)]


def write_npz(path, trains, fs, duration, name):
    np.savez(path, spikes=to_samples(trains, fs), fs=np.asarray(fs),
             t_end=np.asarray(duration), recording_name=np.asarray(name))


# --------------------------------------------------------------------------- #
# Forma e confronto con il repertorio del modello
# --------------------------------------------------------------------------- #
def load_simulations(path=None):
    path = Path(path or PACKAGE / "simulazioni_forma.csv")
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    matrix = np.asarray([[float(row[key]) for key in SHAPE_KEYS] for row in rows])
    return rows, matrix


def shape_distances(flat, matrix):
    """Distanza S (formula congelata del Job 1) dal segmento a ogni simulazione."""
    values = [flat.get(key) for key in SHAPE_KEYS]
    if any(v is None or not np.isfinite(v) for v in values):
        return None
    scales = np.asarray([rp.DISTANCE["scales"][key] for key in SHAPE_KEYS])
    return np.mean(np.abs(matrix - np.asarray(values)) / scales, axis=1)


def shape_of_segment(t, rate, burst_times, burst_heights, label):
    record = shape_features.compute_new_features(t, rate, burst_times, burst_heights, label)
    flat = shape_features.flatten_new_features(record)
    try:
        summary, _rows, profiles, _e, _i = quality_core.analyze(
            {"t_ds": t, "avgpop_rate": rate},
            {"burst_times": burst_times, "burst_heights": burst_heights}, label)
        profile = profiles.get("normalized_median")
    except Exception:  # il motivo e' gia' in record["reasons"]
        profile = None
    return record, flat, profile


# --------------------------------------------------------------------------- #
# Backend AutoMIND (reale sull'HPC; sostituibile nei test)
# --------------------------------------------------------------------------- #
def feature_vector(row):
    """Le 4 feature come float, o None se una manca (segmento con pochi burst).

    Job 144707: un segmento senza burst sufficienti ha feature mancanti; passarle
    al preprocessing del posterior (log10) faceva fallire l'intera registrazione.
    """
    values = []
    for name in FEATURES_4:
        try:
            value = float((row or {}).get(name))
        except (TypeError, ValueError):
            return None
        if not np.isfinite(value):
            return None
        values.append(value)
    return values


class AutomindBackend:
    def __init__(self, models_dir, seed):
        # Ordine di import richiesto da AutoMIND (come in round_locale e multi-seme):
        # importare `automind.utils.analysis_utils` per primo provoca un import
        # circolare (analysis_utils -> data_utils -> dist_utils -> analysis_utils).
        import brian2  # noqa: F401
        from automind.sim import b2_interface, runners  # noqa: F401
        from automind.utils import analysis_utils, data_utils, dist_utils
        self.analysis_utils, self.data_utils, self.dist_utils = (
            analysis_utils, data_utils, dist_utils)
        paths = data_utils.extract_data_files(
            str(Path(models_dir).resolve()) + "/",
            ["posterior.pickle", "params_dict_analysis_updated.pickle",
             "summary_data_merged.csv"])
        _, self.posterior, self.params = data_utils.load_df_posteriors(paths)
        names = list(self.posterior.x_bounds_and_transforms.keys())
        if names != FEATURES_4:
            raise RuntimeError("feature del posterior inattese: %s" % names)
        self.seed = int(seed)
        self.ratio = float(self.params["params_analysis"]["min_burst_height_ratio"])
        self.analysis_settings = deepcopy(self.params["params_analysis"])

    def features(self, trains_s, fs, t_end):
        self.data_utils.set_all_seeds(self.seed)
        spike_dict = self.data_utils.convert_spike_array_to_dict(
            to_samples(trains_s, fs), fs, "exc_spikes")
        spike_dict["t_end"] = t_end
        summary, rates, bursts = self.analysis_utils.compute_spike_burst_features(
            spike_dict, deepcopy(self.params))
        row = summary.iloc[0].to_dict() if len(summary) == 1 else {}
        return (row, np.asarray(rates["t_ds"], float), np.asarray(rates["avgpop_rate"], float),
                np.asarray(bursts.get("burst_times", []), float).reshape(-1),
                np.asarray(bursts.get("burst_heights", []), float).reshape(-1))

    def burst_count(self, rate, ratio):
        changed = deepcopy(self.params)
        changed["params_analysis"]["min_burst_height_ratio"] = float(ratio)
        self.data_utils.set_all_seeds(self.seed)
        _frame, stats = self.analysis_utils.compute_burst_features(rate, changed)
        return np.asarray(stats.get("burst_times", []), float).reshape(-1)

    def standardize(self, row):
        import pandas as pd
        import torch
        vector = feature_vector(row)
        if vector is None:
            return [None] * 4
        frame = pd.DataFrame([dict(zip(FEATURES_4, vector))], dtype=float)
        processed, _, _, _ = self.dist_utils.preproc_dataframe(
            frame, self.posterior.x_bounds_and_transforms, drop_nans=False,
            replace_infs=True)
        values = processed.loc[:, FEATURES_4].iloc[0].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            return [None] * 4
        with torch.no_grad():
            z = self.posterior.x_standardizing_func(torch.Tensor(values[None, :]))
        return [float(v) for v in z.detach().cpu().numpy()[0]]


# --------------------------------------------------------------------------- #
# Analisi di una registrazione
# --------------------------------------------------------------------------- #
def _num(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def training_position(name, value, quantiles):
    q = quantiles.get(name)
    if q is None or value is None:
        return None
    if value < q["q05"]:
        return "sotto q05"
    if value > q["q95"]:
        return "sopra q95"
    return "q05-q95"


def analyze_recording(folder, backend, sims, out_dir, quantiles):
    info = parse_name(folder)
    meta = read_meta(folder)
    trains, spike_check = read_spikes(folder, meta)
    info.update({"fs": meta["fs"], "duration_s": meta["duration_s"],
                 "duration_consistent": meta["duration_consistent"],
                 "n_channels": spike_check["files"],
                 "empty_channels": len(spike_check["empty_channels"]),
                 "n_spikes": spike_check["n_spikes"],
                 "spike_problems": "; ".join(spike_check["problems"]),
                 "mean_rate_per_channel_hz": spike_check["n_spikes"] /
                 max(1, spike_check["files"]) / meta["duration_s"]})
    npz = Path(out_dir) / "npz" / (info["recording"] + ".npz")
    npz.parent.mkdir(parents=True, exist_ok=True)
    write_npz(npz, trains, meta["fs"], meta["duration_s"], info["recording"])
    info["npz"] = str(npz)

    full_row, t_full, rate_full, peaks_full, heights_full = backend.features(
        trains, meta["fs"], meta["duration_s"])
    for name in FEATURES_4 + EXTRA_OFFICIAL:
        info["full_" + name] = _num(full_row.get(name))
    info["full_n_bursts_official"] = int(len(peaks_full))
    for ratio in PROTOCOL["ratio_sensitivity"]:
        info["full_n_bursts_ratio_%g" % ratio] = int(len(backend.burst_count(rate_full, ratio)))
    edges = np.arange(0, meta["duration_s"] + 1e-9, 300.0)
    info["full_bursts_per_300s"] = ",".join(
        str(int(c)) for c in np.histogram(peaks_full, edges)[0])

    seg_rows, profiles = [], {}
    sim_rows, matrix = sims
    for index, start in enumerate(segment_starts(meta["duration_s"])):
        label = "%s__seg%02d" % (info["recording"], index + 1)
        row_s, t, rate, peaks, heights = backend.features(
            segment(trains, start, SEGMENT_S), meta["fs"], SEGMENT_S)
        seg = {"recording": info["recording"], "condition": info["condition"],
               "segment": index + 1, "start_s": start, "n_bursts": int(len(peaks))}
        for name in FEATURES_4 + EXTRA_OFFICIAL:
            seg[name] = _num(row_s.get(name))
        seg["features_state"] = ("ok" if feature_vector(row_s) is not None
                                 else "feature mancanti (pochi burst nel segmento)")
        try:
            z = backend.standardize(row_s)
        except Exception as exc:  # un segmento non deve far cadere la registrazione
            z = [None] * 4
            seg["features_state"] = "standardizzazione fallita: %s: %s" % (
                type(exc).__name__, exc)
        for name, value in zip(FEATURES_4, z):
            seg["z_" + name] = value
        finite_z = [abs(v) for v in z if v is not None]
        seg["max_abs_z"] = max(finite_z) if len(finite_z) == 4 else None
        try:
            record, flat, profile = shape_of_segment(t, rate, peaks, heights, label)
            seg["qc_state"] = record.get("qc_state")
            seg["qc_accepted_epochs"] = record.get("qc_accepted_epochs")
            seg["shape_reasons"] = "; ".join(record.get("reasons") or [])
        except Exception as exc:
            flat, profile = {key: None for key in SHAPE_KEYS}, None
            seg["qc_state"] = "errore"
            seg["shape_reasons"] = type(exc).__name__ + ": " + str(exc)
        for key in SHAPE_KEYS:
            seg[key] = _num(flat.get(key))
        distances = shape_distances(seg, matrix)
        if distances is not None:
            best = int(np.argmin(distances))
            seg["S_min_vs_sim"] = float(distances[best])
            seg["S_q05_vs_sim"] = float(np.percentile(distances, 5))
            seg["S_median_vs_sim"] = float(np.median(distances))
            seg["frac_sim_S_lt_1"] = float(np.mean(distances < 1.0))
            seg["nearest_sim"] = sim_rows[best]["task"]
        if profile is not None:
            profiles[label] = np.asarray(profile, float)
        seg_rows.append(seg)

    for name in FEATURES_4 + EXTRA_OFFICIAL + ["n_bursts", "max_abs_z", "S_min_vs_sim",
                                               "decay_90_10_s", "late_area_fraction",
                                               "occupancy80_first_second", "reverb_count"]:
        values = [r[name] for r in seg_rows if r.get(name) is not None]
        info["seg_median_" + name] = float(np.median(values)) if values else None
        info["seg_iqr_" + name] = (float(np.subtract(*np.percentile(values, [75, 25])))
                                   if values else None)
    info["n_segments"] = len(seg_rows)
    info["segments_with_features"] = sum(r["features_state"] == "ok" for r in seg_rows)
    info["segments_with_3plus_bursts"] = sum(r["n_bursts"] >= 3 for r in seg_rows)
    info["segments_qc_comparable"] = sum(r.get("qc_state") == "qc_comparable" for r in seg_rows)
    ibi = [r["burst_interval_mean"] for r in seg_rows if r.get("burst_interval_mean")]
    info["ibi_cv_across_segments"] = (float(np.std(ibi) / np.mean(ibi))
                                      if len(ibi) >= 3 else None)
    for name in FEATURES_4 + EXTRA_OFFICIAL:
        info["train_pos_" + name] = training_position(
            name, info.get("seg_median_" + name), quantiles)
    info["flags"] = "; ".join(flags_for(info))
    return info, seg_rows, profiles, (t_full, rate_full, peaks_full, heights_full)


def flags_for(info):
    """Etichette DESCRITTIVE dichiarate nel protocollo (non criteri biologici)."""
    rules = PROTOCOL["descriptive_flags"]
    needed = rules["min_fraction_segments_with_3_bursts"] * info["n_segments"]
    out = []
    if info["segments_with_3plus_bursts"] < needed:
        out.append("pochi burst (%d/%d segmenti con >=3)" % (
            info["segments_with_3plus_bursts"], info["n_segments"]))
    cv = info.get("ibi_cv_across_segments")
    if cv is not None and cv > rules["max_ibi_cv_across_segments"]:
        out.append("non stazionaria (CV dell'IBI fra segmenti %.2f)" % cv)
    z = info.get("seg_median_max_abs_z")
    if z is not None and z > rules["max_abs_z"]:
        out.append("fuori dal training (|z| mediano %.1f)" % z)
    if info["segments_qc_comparable"] < needed:
        out.append("forma poco misurabile (%d segmenti con >=3 epoche QC)" %
                   info["segments_qc_comparable"])
    if not out:
        out.append("adatta")
    return out


# --------------------------------------------------------------------------- #
# Figure, rapporto, archivio
# --------------------------------------------------------------------------- #
def plot_recording(path, info, segs, profiles, full):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, rate, peaks, heights = full
    fig = plt.figure(figsize=(14, 8.5))
    grid = fig.add_gridspec(3, 4, height_ratios=[1.1, 1, 1.2])
    ax = fig.add_subplot(grid[0, :])
    block = max(1, int(np.ceil(len(rate) / 6000)))
    starts = np.arange(0, len(rate), block)
    centers = t[starts]
    ax.fill_between(centers, np.minimum.reduceat(rate, starts),
                    np.maximum.reduceat(rate, starts), color="0.25", lw=0)
    ax.scatter(peaks, heights, s=10, color="#c0392b", zorder=3,
               label="burst rilevati (soglia ufficiale): %d" % len(peaks))
    for s in segment_starts(info["duration_s"]):
        ax.axvline(s, color="#1f6feb", lw=0.6, alpha=0.5)
    ax.set_xlim(0, info["duration_s"])
    ax.set_title("%s | %s | %d spike su %d canali" % (
        info["recording"], info["condition"], info["n_spikes"], info["n_channels"]),
        fontsize=10)
    ax.set_xlabel("tempo (s); linee blu = inizio dei segmenti da 200,1 s")
    ax.set_ylabel("rate AutoMIND")
    ax.legend(fontsize=8, loc="upper right")
    for k, name in enumerate(FEATURES_4):
        a = fig.add_subplot(grid[1, k])
        x = [r["segment"] for r in segs]
        y = [r.get(name) if r.get(name) is not None else np.nan for r in segs]
        a.plot(x, y, "-o", ms=3, color="#4c78a8")
        if info.get("full_" + name) is not None:
            a.axhline(info["full_" + name], color="black", ls="--", lw=0.8)
        a.set_title(name, fontsize=8.5)
        a.set_xlabel("segmento", fontsize=8)
        a.tick_params(labelsize=7)
    a = fig.add_subplot(grid[2, :2])
    grid_t = np.arange(-1000, 3001) * 0.001
    for label, profile in profiles.items():
        a.plot(grid_t, profile, lw=0.9, alpha=0.8, label=label.split("__")[-1])
    a.set_xlim(-1, 3)
    a.set_title("profilo normalizzato mediano per segmento (QC)", fontsize=9)
    a.set_xlabel("tempo dal picco (s)", fontsize=8)
    a.legend(fontsize=6, ncol=4)
    a = fig.add_subplot(grid[2, 2:])
    x = [r["segment"] for r in segs]
    y = [r.get("S_min_vs_sim") if r.get("S_min_vs_sim") is not None else np.nan for r in segs]
    a.bar(x, y, color="#2a9d8f")
    a.axhline(1.0, color="black", ls="--", lw=0.8)
    a.axhline(PROTOCOL["demo2_S_min_vs_sim"], color="#c0392b", ls=":", lw=1)
    a.text(0.6, PROTOCOL["demo2_S_min_vs_sim"], " Demo 2 (1,30)", color="#c0392b",
           fontsize=7, va="bottom")
    a.set_title("distanza di forma minima dalle simulazioni del modello", fontsize=9)
    a.set_xlabel("segmento", fontsize=8)
    fig.suptitle("Flag: " + info["flags"], fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_summary(path, infos, quantiles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = sorted(infos, key=lambda i: (i["organoid"], i.get("minutes_of_day") or 0))
    labels = ["%s\n%s" % (i["time_hhmm"], i["condition"][:22]) for i in order]
    names = FEATURES_4 + ["burst_mean_fr_mean", "S_min_vs_sim"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, name in zip(axes.ravel(), names):
        med = [i.get("seg_median_" + name) for i in order]
        iqr = [i.get("seg_iqr_" + name) or 0 for i in order]
        x = np.arange(len(order))
        ax.errorbar(x, [m if m is not None else np.nan for m in med], yerr=np.asarray(iqr) / 2,
                    fmt="o", color="#4c78a8", capsize=3)
        q = quantiles.get(name)
        if q:
            ax.axhspan(q["q05"], q["q95"], color="#dddddd", zorder=0,
                       label="training q05-q95")
            ax.legend(fontsize=7)
        if name == "S_min_vs_sim":
            ax.axhline(1, color="black", ls="--", lw=0.8)
            ax.axhline(PROTOCOL["demo2_S_min_vs_sim"], color="#c0392b", ls=":",
                       label="Demo 2")
            ax.legend(fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.5, rotation=45, ha="right")
        ax.set_title(name + " (mediana sui segmenti, barra = IQR)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(path, rows):
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=3):
    if value is None:
        return "n/d"
    if isinstance(value, float):
        return ("%." + str(digits) + "g") % value
    return str(value)


def report(path, infos, failures, started):
    lines = ["# Inventario delle registrazioni UTSA (uscita SpiQ)", "",
             "Nessuna simulazione, nessun campionamento dal posterior, nessun training. "
             "Le feature sono calcolate con le impostazioni di analisi del posterior "
             "ufficiale della Demo 2; la forma con la stessa pipeline usata per la Demo 2 "
             "e per le simulazioni.", "",
             "Durata dei segmenti: %.1f s (come le simulazioni). Flag descrittivi "
             "dichiarati in PROTOCOL_UTSA.json, non criteri biologici." % SEGMENT_S, "",
             "## Registrazioni", "",
             "| ora | condizione | spike | burst (uff./0,5/0,2) | segmenti >=3 burst | "
             "segmenti con feature | IBI mediano (s) | CV IBI | larghezza (s) | max abs z | "
             "S min dalle sim. | flag |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for i in sorted(infos, key=lambda i: (i["organoid"], i.get("minutes_of_day") or 0)):
        lines.append("| %s | %s | %d | %s / %s / %s | %d/%d | %d/%d | %s | %s | %s | %s | %s "
                     "| %s |" % (
            i["time_hhmm"], i["condition"], i["n_spikes"], i["full_n_bursts_official"],
            i.get("full_n_bursts_ratio_0.5"), i.get("full_n_bursts_ratio_0.2"),
            i["segments_with_3plus_bursts"], i["n_segments"],
            i["segments_with_features"], i["n_segments"],
            fmt(i.get("seg_median_burst_interval_mean")),
            fmt(i.get("seg_median_burst_interval_cv")),
            fmt(i.get("seg_median_burst_width_mean")),
            fmt(i.get("seg_median_max_abs_z"), 2), fmt(i.get("seg_median_S_min_vs_sim")),
            i["flags"]))
    lines += ["", "Per confronto: la distanza di forma minima della Demo 2 dalle stesse "
              "simulazioni e' %.2f (soglia descrittiva 1)." % PROTOCOL["demo2_S_min_vs_sim"],
              "", "## Registrazioni escluse", ""]
    lines += ["- %s: %s" % (f["folder"], f["reason"]) for f in failures] or ["- nessuna"]
    lines += ["", "Durata del job: %.0f s." % (time.monotonic() - started)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


EXCLUDED_DIRS = {"npz", "code", "matplotlib_cache"}


def build_archive(run):
    """Archivio da scaricare: tutto il run tranne NPZ, copia del codice e cache."""
    run = Path(run)
    archive = run / ARCHIVE_NAME
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(run.rglob("*")):
            relative = path.relative_to(run)
            if path.is_file() and path != archive and relative.parts[0] not in EXCLUDED_DIRS:
                tar.add(path, arcname=str(Path(run.name) / relative))
    return archive


def discover(data_root):
    folders = sorted(p for p in Path(data_root).rglob("*.dat") if p.is_dir())
    if not folders:
        raise InventoryError("nessuna cartella .dat sotto " + str(data_root))
    return folders


def run(args, backend=None):
    started = time.monotonic()
    out = Path(args.run).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "figure").mkdir(exist_ok=True)
    status = {"state": "running", "started_utc": datetime.now(timezone.utc).isoformat()}
    json_safe.write_json(out / "run_status.json", status)
    quantiles = json.loads((PACKAGE / "training_quantili.json").read_text(encoding="utf-8"))
    quantiles = quantiles["features"]
    sims = load_simulations()
    folders = discover(args.data_root)
    log("Registrazioni trovate: %d" % len(folders))
    if backend is None:
        backend = AutomindBackend(args.modelli, PROTOCOL["analysis_seed"])
    infos, segments, failures, all_profiles = [], [], [], {}
    for folder in folders:
        log("Analisi: " + folder.name)
        try:
            info, segs, profiles, full = analyze_recording(folder, backend, sims, out,
                                                           quantiles)
        except Exception as exc:
            failures.append({"folder": str(folder), "reason": type(exc).__name__ + ": " + str(exc),
                             "traceback": traceback.format_exc()})
            log("  esclusa: " + failures[-1]["reason"])
            continue
        infos.append(info)
        segments.extend(segs)
        all_profiles.update(profiles)
        plot_recording(out / "figure" / ("reg_%s_%s.png" % (info["time_hhmm"],
                                                           info["condition"][:40])),
                       info, segs, profiles, full)
        log("  %s: %d burst, flag: %s" % (info["condition"], info["full_n_bursts_official"],
                                          info["flags"]))
    write_csv(out / "registrazioni.csv", infos)
    write_csv(out / "segmenti.csv", segments)
    json_safe.write_json(out / "esclusioni.json", {"failures": failures})
    if all_profiles:
        np.savez_compressed(out / "profili_normalizzati.npz", grid=np.arange(-1000, 3001) * 0.001,
                            **all_profiles)
    if infos:
        plot_summary(out / "figure" / "riepilogo_condizioni.png", infos, quantiles)
    report(out / "REPORT_UTSA.md", infos, failures, started)
    exit_code = 0 if infos and not failures else (3 if infos else 2)
    status.update({"state": "finished", "exit_code": exit_code,
                   "recordings_analyzed": len(infos), "recordings_failed": len(failures),
                   "finished_utc": datetime.now(timezone.utc).isoformat(),
                   "wall_seconds": time.monotonic() - started})
    json_safe.write_json(out / "run_status.json", status)
    archive = build_archive(out)
    log("Archivio: " + str(archive))
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--modelli", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
