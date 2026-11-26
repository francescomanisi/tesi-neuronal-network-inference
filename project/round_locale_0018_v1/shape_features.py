#!/usr/bin/env python3
"""Feature di forma NUOVE, congelate da `round_protocol`, dal riferimento e dalle simulazioni.

Tre famiglie, calcolate con la STESSA funzione per il riferimento e per ogni
simulazione (nessuna estrazione diversa fra i due rami):

1. metriche di forma di `quality_core` (rise_10_90, decay_90_10, width_50,
   late_area_fraction, occupancy80_first_second, time_above50_postpeak_s,
   tail_level_2p5_3), lette dalla mediana sulle epoche accettate dal QC;
2. potenze relative di banda 0.5-1, 1-2, 2-4, 4-8 Hz con Welch sulle stesse
   impostazioni, denominatore 0.5-8 Hz, DC esclusa, denominatore finito e
   positivo obbligatorio; il passo di campionamento dichiarato (1 ms, 1000 Hz) e'
   verificato sulla traccia, non assunto;
3. conteggio delle riverberazioni sul profilo mediano normalizzato con la regola
   congelata (massimi locali in 0.6..2.5 s, altezza > 0.3, prominenza >= 0.1,
   separazione minima 0.25 s). Il profilo mediano viene SEMPRE ricalcolato dalla
   traccia con `quality_core`: se il profilo mediano QC non esiste la metrica e'
   `null` con motivo, senza ripiegare su una singola epoca (che cambierebbe la
   metrica definita). Un profilo salvato in precedenza viene usato solo come
   controllo di coerenza, mai come valore della metrica.

Un dato mancante resta `None` con un motivo esplicito: mai zero inventato.
Solo NumPy + i moduli venduti: nessun simulatore, nessun training.
"""
import json
from pathlib import Path

import numpy as np

import legacy_core
import quality_core
import round_protocol as rp
import trace_utils


class ShapeFeatureError(ValueError):
    """Dati insufficienti per calcolare una feature (motivo esplicito)."""


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def load_rate_trace(folder):
    """(t, rate, burst_times, burst_heights) da `rate_trace.npz`."""
    path = Path(folder) / "rate_trace.npz"
    if not path.is_file():
        raise ShapeFeatureError("rate_trace.npz assente in " + str(folder))
    with np.load(path) as archive:
        if "t" not in archive.files or "rate" not in archive.files:
            raise ShapeFeatureError("rate_trace.npz senza t/rate")
        t = np.asarray(archive["t"], dtype=float)
        rate = np.asarray(archive["rate"], dtype=float)
        peaks = (np.asarray(archive["burst_times"], dtype=float)
                 if "burst_times" in archive.files else np.zeros(0, dtype=float))
        heights = (np.asarray(archive["burst_heights"], dtype=float)
                   if "burst_heights" in archive.files else np.zeros(0, dtype=float))
    return t, rate, peaks, heights


def load_quality_profiles(folder):
    """Dizionario dei profili QC salvati, o {} se assenti."""
    path = Path(folder) / "quality_profiles.npz"
    if not path.is_file():
        return {}
    with np.load(path) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files if key != "epochs"}


# --------------------------------------------------------------------------- #
# 1. Metriche di forma (quality_core)
# --------------------------------------------------------------------------- #
def shape_from_quality(t, rate, burst_times, burst_heights, label):
    """(shape, profiles, summary) dal QC morfologico ufficiale."""
    rates = {"t_ds": t, "avgpop_rate": rate}
    bursts = {"burst_times": burst_times, "burst_heights": burst_heights}
    try:
        summary, _rows, profiles, _epochs, _accepted = quality_core.analyze(
            rates, bursts, label)
    except Exception as exc:
        return ({key: None for key in rp.SHAPE_KEYS}, {},
                {"state": "quality_analysis_failed",
                 "error": type(exc).__name__ + ": " + str(exc)})
    shape = {}
    for key in rp.SHAPE_KEYS:
        value = summary.get(key + "_median")
        shape[key] = (float(value) if value is not None and np.isfinite(value)
                      else None)
    return shape, profiles, summary


# --------------------------------------------------------------------------- #
# 2. Potenze relative di banda (Welch, impostazioni condivise)
# --------------------------------------------------------------------------- #
def validate_sampling(t, rate, fs=None, tolerance=1e-9):
    """Passo di campionamento uniforme e coerente con la frequenza dichiarata."""
    spec = rp.SPECTRAL
    fs = float(spec["sampling_hz"] if fs is None else fs)
    if t is None:
        raise ShapeFeatureError(
            "tempi della traccia assenti: il campionamento dichiarato a %g Hz non e' "
            "verificabile" % fs)
    t = np.asarray(t, dtype=float).reshape(-1)
    rate = np.asarray(rate, dtype=float).reshape(-1)
    if t.shape != rate.shape:
        raise ShapeFeatureError("tempi e rate con lunghezze diverse")
    if len(t) < 8:
        raise ShapeFeatureError("traccia troppo corta per la stima spettrale")
    if not np.isfinite(t).all():
        raise ShapeFeatureError("tempi della traccia non finiti")
    steps = np.diff(t)
    if not (steps > 0).all():
        raise ShapeFeatureError("tempi della traccia non strettamente crescenti")
    expected = 1.0 / fs
    if not np.allclose(steps, expected, rtol=0, atol=float(tolerance)):
        raise ShapeFeatureError(
            "passo di campionamento diverso da %g s (dichiarato %g Hz): "
            "min %g s, max %g s" % (expected, fs, float(steps.min()),
                                    float(steps.max())))
    return t


def welch_psd(rate, t=None, fs=None, segment_s=None, overlap=None, window=None,
              detrend=None):
    """PSD di Welch con le impostazioni congelate del protocollo.

    La costante di normalizzazione e' irrilevante: si usano solo rapporti fra
    bande della stessa PSD. Nessuna dipendenza da scipy.
    """
    spec = rp.SPECTRAL
    fs = float(spec["sampling_hz"] if fs is None else fs)
    if t is not None:
        validate_sampling(t, rate, fs=fs)
    segment_s = float(spec["segment_s"] if segment_s is None else segment_s)
    overlap = float(spec["overlap_fraction"] if overlap is None else overlap)
    window = spec["window"] if window is None else window
    detrend = spec["detrend"] if detrend is None else detrend
    x = np.asarray(rate, dtype=float).reshape(-1)
    nper = int(round(segment_s * fs))
    if nper < 8:
        raise ShapeFeatureError("segmento di Welch troppo corto: " + str(nper))
    if len(x) < nper:
        raise ShapeFeatureError(
            "traccia piu corta del segmento di Welch (%d < %d)" % (len(x), nper))
    step = max(1, int(round(nper * (1.0 - overlap))))
    if window == "hann":
        win = np.hanning(nper)
    elif window == "hamming":
        win = np.hamming(nper)
    else:
        raise ShapeFeatureError("finestra di Welch non supportata: " + str(window))
    spectra = []
    start = 0
    while start + nper <= len(x):
        segment = x[start:start + nper]
        if detrend == "constant":
            segment = segment - segment.mean()
        spectra.append(np.abs(np.fft.rfft(segment * win)) ** 2)
        start += step
    if not spectra:
        raise ShapeFeatureError("nessun segmento di Welch utilizzabile")
    psd = np.mean(np.asarray(spectra), axis=0)
    freqs = np.fft.rfftfreq(nper, d=1.0 / fs)
    return freqs, psd


def band_powers(freqs, psd, bands=None, denominator=None):
    """(potenze relative, potenza del denominatore) con controlli espliciti."""
    bands = rp.SPECTRAL["bands_hz"] if bands is None else bands
    denominator = rp.SPECTRAL["denominator_hz"] if denominator is None else denominator
    freqs = np.asarray(freqs, dtype=float)
    psd = np.asarray(psd, dtype=float)
    if freqs.shape != psd.shape or not np.isfinite(psd).all():
        raise ShapeFeatureError("PSD non finita o con forma incoerente")
    # DC esclusa per costruzione: la banda parte da 0.5 Hz.
    mask = (freqs >= denominator[0]) & (freqs <= denominator[1])
    total = float(psd[mask].sum())
    if not np.isfinite(total) or total <= 0:
        raise ShapeFeatureError(
            "denominatore 0.5-8 Hz non finito o non positivo: " + str(total))
    values = []
    for lo, hi in bands:
        select = (freqs >= lo) & (freqs < hi)
        values.append(float(psd[select].sum()) / total)
    return values, total


def spectral_features(t, rate):
    """Dizionario con le 4 potenze relative (o None + motivo)."""
    keys = list(rp.BAND_KEYS)
    if t is None:
        return ({key: None for key in keys}, None,
                "tempi della traccia assenti: campionamento non verificabile "
                "(il contratto richiede il passo dichiarato)")
    try:
        freqs, psd = welch_psd(rate, t=t)
        values, total = band_powers(freqs, psd)
    except ShapeFeatureError as exc:
        return {key: None for key in keys}, None, str(exc)
    except Exception as exc:  # pragma: no cover - difesa in profondita'
        return {key: None for key in keys}, None, type(exc).__name__ + ": " + str(exc)
    return {key: float(value) for key, value in zip(keys, values)}, total, None


# --------------------------------------------------------------------------- #
# 3. Riverberazioni sul profilo normalizzato
# --------------------------------------------------------------------------- #
def normalized_profile(profiles):
    """(griglia, profilo mediano normalizzato) calcolato dal QC morfologico.

    Nessun ripiego su una singola epoca: la metrica quantitativa delle
    riverberazioni e' definita sul PROFILO MEDIANO delle epoche accettate dal QC.
    Se il profilo mediano non esiste (nessuna epoca accettata) o non e' coerente
    con la griglia -1..+3 s, la metrica e' `null` con motivo esplicito.
    """
    grid = trace_utils.profile_grid()
    if not profiles or "normalized_median" not in profiles:
        raise ShapeFeatureError(
            "profilo mediano QC non disponibile (nessuna epoca accettata): "
            "riverberazioni non calcolabili senza cambiare la metrica definita")
    median = np.asarray(profiles["normalized_median"], dtype=float).reshape(-1)
    if median.shape != grid.shape:
        raise ShapeFeatureError(
            "profilo mediano QC su %d campioni invece dei %d della griglia -1..+3 s"
            % (median.shape[0], grid.shape[0]))
    if not np.isfinite(median).all():
        raise ShapeFeatureError("profilo mediano QC con valori non finiti")
    return grid, median


def stored_profile_mismatch(computed, stored):
    """Confronto di coerenza con un profilo salvato in precedenza (solo diagnosi).

    Il valore usato per la metrica e' sempre quello ricalcolato; questo controllo
    serve a NON mischiare in silenzio profili vecchi e nuovi.
    """
    if not stored or "normalized_median" not in stored:
        return None
    other = np.asarray(stored["normalized_median"], dtype=float).reshape(-1)
    if other.shape != np.asarray(computed).shape:
        return {"state": "shape_mismatch", "computed_samples": int(len(computed)),
                "stored_samples": int(other.shape[0]),
                "note": "il profilo salvato non ha la stessa griglia: non usato"}
    if not np.isfinite(other).all():
        return {"state": "stored_not_finite",
                "note": "il profilo salvato non e' finito: non usato"}
    difference = float(np.max(np.abs(other - np.asarray(computed, dtype=float))))
    if difference <= 1e-9:
        return None
    return {"state": "values_differ", "max_abs_diff": difference,
            "note": "profilo salvato diverso da quello ricalcolato: la metrica usa "
                    "il ricalcolo, la differenza resta registrata"}


def _local_maxima(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 3:
        return np.zeros(0, dtype=int)
    candidates = np.flatnonzero((values[1:-1] > values[:-2]) &
                                (values[1:-1] > values[2:])) + 1
    return candidates[np.isfinite(values[candidates])]


def _prominence(values, index):
    """Prominenza topografica standard del picco `index` sul profilo completo."""
    values = np.asarray(values, dtype=float)
    height = float(values[index])
    minima = []
    for step in (-1, 1):
        lowest = height
        position = index
        while True:
            position += step
            if position < 0 or position >= len(values):
                break
            if values[position] > height:
                break
            if values[position] < lowest:
                lowest = float(values[position])
        minima.append(lowest)
    return height - max(minima)


def find_reverberations(grid, profile):
    """Massimi locali che rispettano la regola congelata.

    Ritorna posizioni (s), altezze, prominenze e spaziature fra picchi accettati,
    ordinati nel tempo. La separazione minima e' applicata per altezza
    decrescente, come dichiarato nel protocollo.
    """
    grid = np.asarray(grid, dtype=float)
    profile = np.asarray(profile, dtype=float)
    if grid.shape != profile.shape:
        raise ShapeFeatureError("griglia e profilo con forme diverse")
    window = rp.REVERB["window_s"]
    candidates = []
    for index in _local_maxima(profile):
        position = float(grid[index])
        if position < window[0] or position > window[1]:
            continue
        height = float(profile[index])
        if height <= rp.REVERB["min_height"]:
            continue
        prominence = _prominence(profile, index)
        if prominence < rp.REVERB["min_prominence"]:
            continue
        candidates.append((position, height, prominence))
    if not candidates:
        return {"count": 0, "positions_s": [], "heights": [], "prominences": [],
                "spacings_s": []}
    candidates.sort(key=lambda item: (-item[1], item[0]))
    accepted = []
    for candidate in candidates:
        if all(abs(candidate[0] - other[0]) >= rp.REVERB["min_separation_s"]
               for other in accepted):
            accepted.append(candidate)
    accepted.sort(key=lambda item: item[0])
    positions = [item[0] for item in accepted]
    return {"count": len(accepted), "positions_s": positions,
            "heights": [item[1] for item in accepted],
            "prominences": [item[2] for item in accepted],
            "spacings_s": [positions[i + 1] - positions[i]
                           for i in range(len(positions) - 1)]}


# --------------------------------------------------------------------------- #
# Composizione
# --------------------------------------------------------------------------- #
def compute_new_features(t, rate, burst_times, burst_heights, label,
                         stored_profiles=None):
    """Tutte le feature nuove per una traccia, con motivi espliciti per i mancanti.

    Il profilo QC usato dalle riverberazioni e' sempre ricalcolato dalla traccia
    con `quality_core` (stessa pipeline per riferimento e simulazioni).
    `stored_profiles` (es. `quality_profiles.npz` salvato in precedenza) serve solo
    al controllo di coerenza: non viene mai usato come valore della metrica.
    """
    record = {"state": "evaluated", "reasons": [], "label": label}
    shape, computed_profiles, summary = shape_from_quality(
        t, rate, burst_times, burst_heights, label)
    record["shape"] = shape
    record["qc_state"] = summary.get("state")
    record["qc_accepted_epochs"] = summary.get("qc_accepted_epochs")
    if all(value is None for value in shape.values()):
        record["state"] = "partial"
        record["reasons"].append("metriche di forma non calcolabili: " +
                                 str(summary.get("state") or summary.get("error")))
    bands, denominator, band_error = spectral_features(t, rate)
    record["bands"] = bands
    record["band_denominator"] = denominator
    if band_error:
        record["state"] = "partial"
        record["reasons"].append("potenze di banda: " + band_error)
    try:
        grid, profile = normalized_profile(computed_profiles)
        reverb = find_reverberations(grid, profile)
        record["profile_source"] = "computed_quality_core.normalized_median"
        record["profile_samples"] = int(len(profile))
        record["profile_available"] = True
        mismatch = stored_profile_mismatch(profile, stored_profiles)
        if mismatch:
            record["stored_profile_mismatch"] = mismatch
    except ShapeFeatureError as exc:
        reverb = {"count": None, "positions_s": [], "heights": [], "prominences": [],
                  "spacings_s": []}
        record["profile_source"] = None
        record["profile_samples"] = 0
        record["profile_available"] = False
        record["state"] = "partial"
        record["reasons"].append("riverberazioni: " + str(exc))
    record["reverb"] = reverb
    return record


def features_from_folder(folder, label, stored_profiles=None):
    """Feature nuove di un task a partire dagli artefatti salvati nella sua cartella."""
    folder = Path(folder)
    t, rate, peaks, heights = load_rate_trace(folder)
    if stored_profiles is None:
        stored_profiles = load_quality_profiles(folder)
    return compute_new_features(t, rate, peaks, heights, label,
                                stored_profiles=stored_profiles)


def reference_features(target_dir, label="riferimento"):
    """Feature nuove del riferimento, con la STESSA funzione dei candidati."""
    target_dir = Path(target_dir)
    trace_path = target_dir / "reference_trace.npz"
    if not trace_path.is_file():
        raise ShapeFeatureError("reference_trace.npz assente in " + str(target_dir))
    with np.load(trace_path) as archive:
        t = np.asarray(archive["t"], dtype=float)
        rate = np.asarray(archive["rate"], dtype=float)
        peaks = (np.asarray(archive["burst_times"], dtype=float)
                 if "burst_times" in archive.files else np.zeros(0, dtype=float))
        heights = (np.asarray(archive["burst_heights"], dtype=float)
                   if "burst_heights" in archive.files else np.zeros(0, dtype=float))
    stored = load_quality_profiles(target_dir)
    record = compute_new_features(t, rate, peaks, heights, label,
                                  stored_profiles=stored)
    record["source"] = str(trace_path)
    return record


def flatten_new_features(record):
    """Dizionario piatto feature -> valore (None se mancante) per CSV e confronti."""
    flat = {}
    for key in rp.SHAPE_KEYS:
        flat[key] = (record.get("shape") or {}).get(key)
    for key in rp.BAND_KEYS:
        flat[key] = (record.get("bands") or {}).get(key)
    reverb = record.get("reverb") or {}
    flat["reverb_count"] = reverb.get("count")
    heights = reverb.get("heights") or []
    flat["reverb_max_height"] = float(max(heights)) if heights else (
        None if reverb.get("count") is None else 0.0)
    positions = reverb.get("positions_s") or []
    flat["reverb_first_time_s"] = float(positions[0]) if positions else (
        None if reverb.get("count") is None else None)
    spacings = reverb.get("spacings_s") or []
    flat["reverb_mean_spacing_s"] = (float(np.mean(spacings)) if spacings else None)
    return flat


def finite_summary(values):
    """Conteggi di finitezza/mancanti per una lista di valori (mai zero inventato)."""
    array = np.asarray([np.nan if value is None else value for value in values],
                       dtype=float)
    finite = array[np.isfinite(array)]
    return {"n_total": int(len(array)), "n_finite": int(finite.size),
            "n_missing": int(len(array) - finite.size),
            "min": float(finite.min()) if finite.size else None,
            "median": float(np.median(finite)) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
            "q05": float(np.percentile(finite, 5)) if finite.size else None,
            "q25": float(np.percentile(finite, 25)) if finite.size else None,
            "q75": float(np.percentile(finite, 75)) if finite.size else None,
            "q95": float(np.percentile(finite, 95)) if finite.size else None}


def percentile_position(value, distribution):
    """Percentile empirico del valore nella distribuzione (dati finiti)."""
    array = np.asarray([np.nan if item is None else item for item in distribution],
                       dtype=float)
    array = array[np.isfinite(array)]
    if value is None or not np.isfinite(value) or not array.size:
        return None
    return float(100.0 * np.mean(array < float(value)))
