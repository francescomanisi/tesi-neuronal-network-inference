#!/usr/bin/env python3
"""Test della misura: una simulazione "vista" come la registrazione MEA del riferimento.

Il riferimento Demo 2 e la somma di 64 canali MEA, tutti caricati come
`exc_spikes` (convenzione di `organoid_utils`); le simulazioni sommano migliaia di
neuroni eccitatori e inibitori. Se parte della differenza di forma (rapporto
medio/picco, sottopicchi, variabilita, spettro) dipende da questa differenza di
misura, deve ridursi quando la simulazione viene osservata allo stesso modo.

Varianti, tutte analizzate con le STESSE opzioni del riferimento:

- `completa`: tutti i neuroni, come nel PPC (controllo);
- `neuroni64`: 64 neuroni singoli estratti a caso fra tutte le popolazioni;
- `canali64`: 64 canali multi-unita; ogni canale unisce k neuroni distinti, con k
  calibrato perche il rate medio per canale sia quello del riferimento.

Ogni variante sottocampionata e ripetuta con semi diversi. Nessuna simulazione
nuova: si usano gli spike gia salvati in `simulation_raw.pickle`.
"""
from copy import deepcopy

import numpy as np

import fc_names
import spectral_check as sc

N_CHANNELS = 64
T_END = 200.1
WINDOW = (5.1, 200.1)
VARIANTS = ("completa", "neuroni64", "canali64")


def population_units(spikes):
    """[(popolazione, unita, tempi)] per tutte le chiavi `<pop>_spikes`."""
    units = []
    for key in sorted(spikes):
        if key == "t_end" or not key.endswith("_spikes") or not isinstance(spikes[key], dict):
            continue
        for unit in sorted(spikes[key], key=str):
            units.append((key, unit, np.asarray(spikes[key][unit], dtype=float)))
    if not units:
        raise ValueError("Nessuna popolazione di spike nel risultato")
    return units


def spike_rate_per_unit(trains, window=WINDOW):
    duration = window[1] - window[0]
    counts = [int(np.sum((t >= window[0]) & (t < window[1]))) for t in trains]
    return float(np.mean(counts)) / duration if counts else 0.0


def reference_channel_rate(reference_spikes, window=WINDOW):
    trains = [np.asarray(v, dtype=float) for v in reference_spikes["exc_spikes"].values()]
    return spike_rate_per_unit(trains, window), len(trains)


def calibrate_k(sim_rate_per_neuron, ref_rate_per_channel, n_units, n_channels=N_CHANNELS):
    """Neuroni per canale perche il rate per canale coincida con il riferimento."""
    if sim_rate_per_neuron <= 0:
        return 1
    k = int(round(ref_rate_per_channel / sim_rate_per_neuron))
    return int(min(max(k, 1), max(1, n_units // n_channels)))


def observe(spikes, variant, rng, ref_rate_per_channel=None, n_channels=N_CHANNELS):
    """Dizionario di spike nella convenzione del riferimento (solo `exc_spikes`)."""
    if variant == "completa":
        out = {key: deepcopy(value) for key, value in spikes.items() if key != "t_end"}
        out["t_end"] = T_END
        return out, {"variant": variant, "units": None, "k": None}
    units = population_units(spikes)
    if variant == "neuroni64":
        pick = rng.choice(len(units), size=min(n_channels, len(units)), replace=False)
        channels = {i: np.sort(units[j][2]) for i, j in enumerate(pick)}
        info = {"variant": variant, "units": int(len(pick)), "k": 1}
    elif variant == "canali64":
        rate = spike_rate_per_unit([u[2] for u in units])
        k = calibrate_k(rate, ref_rate_per_channel or rate, len(units), n_channels)
        pick = rng.choice(len(units), size=min(n_channels * k, len(units)), replace=False)
        channels = {}
        for c in range(n_channels):
            members = pick[c * k:(c + 1) * k]
            if not len(members):
                break
            channels[c] = np.sort(np.concatenate([units[j][2] for j in members]))
        info = {"variant": variant, "units": int(len(pick)), "k": int(k),
                "sim_rate_per_neuron_hz": rate,
                "ref_rate_per_channel_hz": ref_rate_per_channel}
    else:
        raise ValueError("Variante sconosciuta: " + str(variant))
    return {"exc_spikes": channels, "t_end": T_END}, info


def summarize(computed, quality_analyze, label):
    """Feature, spettro e metriche di forma da un risultato di compute_summary_features."""
    row = {}
    frame = computed.get("summary_bursts")
    if frame is not None and len(frame) == 1:
        values = frame.iloc[0].to_dict()
        for name in fc_names.FEATURES_ALL:
            value = values.get(name)
            row[name] = float(value) if value is not None and np.isfinite(value) else None
    else:
        for name in fc_names.FEATURES_ALL:
            row[name] = None
    psd_frame = computed.get("summary_psd")
    if psd_frame is not None and "exc_rate" in psd_frame.index:
        f_axis = sc.f_axis_from_columns(list(psd_frame.columns))
        psd = np.asarray(psd_frame.loc["exc_rate"].to_numpy(), dtype=float).reshape(1, -1)
        row["dynamic_range"] = float(sc.dynamic_range(psd, f_axis)[0])
        for name, value in zip(sc.band_names(), sc.band_powers(psd, f_axis)[0]):
            row[name] = float(value) if np.isfinite(value) else None
    shape = {key: None for key in fc_names.SHAPE_KEYS}
    try:
        summary, _, _, _, _ = quality_analyze(computed["pop_rates"],
                                              computed["summary_burst_stats"], label)
        if summary.get("state") == "qc_comparable":
            shape = {key: summary.get(key + "_median") for key in fc_names.SHAPE_KEYS}
        row["qc_state"] = summary.get("state")
    except Exception as exc:
        row["qc_state"] = "quality_failed: " + type(exc).__name__
    row.update({"shape." + key: value for key, value in shape.items()})
    return row


def analyse_variants(spikes, options, compute, quality_analyze, ref_rate_per_channel,
                     repeats=3, seed=0, analysis_seed=2026093003, label="sim"):
    """Righe di risultato per la variante completa e per ogni ripetizione sottocampionata."""
    rows = []
    for variant in VARIANTS:
        n_rep = 1 if variant == "completa" else repeats
        for rep in range(n_rep):
            rng = np.random.default_rng([seed, VARIANTS.index(variant), rep])
            observed, info = observe(spikes, variant, rng, ref_rate_per_channel)
            np.random.seed(int(analysis_seed))
            try:
                computed = compute(observed, options)
                row = summarize(computed, quality_analyze, label + "_" + variant)
                row["error"] = None
            except Exception as exc:
                row = {"error": type(exc).__name__ + ": " + str(exc)}
            row.update(info)
            row["repeat"] = rep
            rows.append(row)
    return rows


def toward_reference(full, variant, reference):
    """Quota della distanza dal riferimento recuperata osservando come MEA.

    1 = la variante coincide con il riferimento, 0 = nessun cambiamento,
    negativo = la variante si allontana. None se non calcolabile.
    """
    if full is None or variant is None or reference is None:
        return None
    distance = abs(full - reference)
    if distance == 0:
        return None
    return float((distance - abs(variant - reference)) / distance)
