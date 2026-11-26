#!/usr/bin/env python3
"""Osservazione: raggruppamento simulazioni in 60 canali e lettura dei reali UTSA.

Due sorgenti, UNA sola convenzione numerica (vedi `mk1_backend`):

* simulazioni: gli spike del simulatore vengono passati per il raggruppamento
  deterministico in 60 canali multiunita gia usato come proxy MEA
  (`procedura.mea_view`, seme dichiarato e fisso). Non e una calibrazione fisica
  degli elettrodi: e un modello di osservazione proxy, e il report lo dichiara.
* registrazioni reali UTSA: i 60 elettrodi dei file SpiQ sono i canali
  (`spiq_io.read_spikes`), nessun raggruppamento.

La griglia di arrotondamento degli spike e una sola regola dichiarata:
`np.round(t*spike_fs)/spike_fs` con la frequenza di campionamento della
registrazione per i reali e la frequenza MEA dichiarata per le simulazioni.
"""
import json
from pathlib import Path

import numpy as np

import procedura as pr
import spiq_io

N_CHANNELS = pr.N_CHANNELS
OBSERVATION_SEED = 20261015
SIM_SPIKE_FS = 25000.0
BENCHMARK_DURATION_S = 200.1
DURATION_ATOL = 1e-6


class ObservationError(ValueError):
    pass


# --------------------------------------------------------------------- simulazioni
def group_to_channels(simulation_spikes, seed=OBSERVATION_SEED, n_channels=N_CHANNELS):
    """Spike del simulatore -> canali multiunita, con le regole di `procedura`."""
    if not isinstance(simulation_spikes, dict) or "t_end" not in simulation_spikes:
        raise ObservationError("Spike di simulazione senza chiave t_end")
    grouped, info = pr.mea_view(simulation_spikes, seed, n_channels)
    channels = [grouped["exc_spikes"][key] for key in sorted(grouped["exc_spikes"])]
    if not channels:
        raise ObservationError("Raggruppamento in canali vuoto")
    info = {**info, "seed": int(seed), "requested_channels": int(n_channels),
            "observation_model": ("proxy deterministica: k neuroni per canale, "
                                  "nessuna calibrazione fisica degli elettrodi")}
    return channels, info


def parse_simulation_raw(path):
    """Output grezzo del simulatore -> (spike, durata, parametri), o motivo esplicito.

    Nessuna correzione silenziosa: un raw con durata diversa da 200.1 s o con
    `early_stopped` non e una riga del cohort, e il motivo viene riportato.
    """
    import pickle
    path = Path(path)
    if not path.is_file():
        raise ObservationError("Raw di simulazione assente: " + str(path))
    with path.open("rb") as handle:
        raw = pickle.load(handle)
    if not isinstance(raw, (tuple, list)) or len(raw) != 3:
        raise ObservationError("Tupla del simulatore in formato inatteso: " + str(path))
    params, spikes, _ = raw
    try:
        duration = float(params["params_settings"]["sim_time"])
    except (KeyError, TypeError) as exc:
        raise ObservationError("Parametri del raw senza sim_time: " + str(exc)) from exc
    if not isinstance(spikes, dict) or not spikes:
        return None, duration, params, "simulator_empty_return"
    if bool(params["params_analysis"].get("early_stopped", False)):
        return None, duration, params, "early_stopped"
    if not np.isclose(duration, BENCHMARK_DURATION_S, rtol=0, atol=DURATION_ATOL):
        return None, duration, params, "duration_mismatch"
    out = {}
    for population, units in spikes.items():
        if population == "t_end":
            continue
        if not str(population).endswith("_spikes") or not isinstance(units, dict):
            raise ObservationError("Popolazione non riconosciuta nel raw: " + str(population))
        clean = {}
        for unit, train in units.items():
            values = np.sort(np.asarray(train, dtype=float))
            if not np.isfinite(values).all() or (values < 0).any() or (values >= duration).any():
                raise ObservationError("Tempi di spike non validi in " + str(population))
            clean[unit] = values
        out[population] = clean
    out["t_end"] = duration
    return out, duration, params, None


# Unita SI usate per normalizzare le grandezze con unita (brian2 Quantity):
# il valore canonico e la grandezza in unita base, cosi "1 ms" e "0.001 s"
# coincidono e "1 ms" contro "1 s" NON coincide.
_SI_UNITS = ("second", "siemens", "farad", "volt", "amp", "Hz", "meter", "coulomb",
             "ohm")


def canonical_scalar(value):
    """Valore canonico di una foglia di parametro: numero, unita e dimensione.

    `brian2.Quantity` (anche dentro array 0-d) e normalizzata in unita SI con la
    dimensione registrata a parte: due valori con la stessa dimensione ma unita
    diverse (ms contro s) restano distinguibili, e una dimensione diversa e
    un'identita diversa. Nessun parametro con unita viene piu saltato.
    """
    if isinstance(value, (bool, np.bool_)):
        return None
    dimension=getattr(value,"dim",None)
    if dimension is not None:
        if np.asarray(value).size!=1: return None
        try: number=float(value)
        except (TypeError,ValueError): number=float(value.magnitude)
        return {"kind":"quantity","value":number,"unit":"SI","dim":str(dimension)}
    array=np.asarray(value)
    if array.size!=1 or array.dtype.kind not in "iuf": return None
    return {"kind":"number","value":float(array.reshape(-1)[0]),"unit":None,"dim":None}


def numeric_leaves(payload, prefix=""):
    """Foglie numeriche (inclusi Quantity e array 0-d) di un dizionario."""
    flat = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            flat.update(numeric_leaves(value, prefix + "/" + str(key)))
    else:
        canonical = canonical_scalar(payload)
        if canonical is not None:
            flat[prefix] = canonical
    return flat


IDENTITY_EXCLUDED = ("random_seed", "batch_seed", "sim_time", "seed")
PARAMETER_GROUPS = ("params_net", "params_Epop", "params_Ipop")


def identity_signature(params):
    """Impronta canonica dei parametri fisici di una riga (28 valori + rete)."""
    flat = {}
    for group in PARAMETER_GROUPS:
        if isinstance(params.get(group), dict):
            flat.update(numeric_leaves(params[group], group))
    return {key: value for key, value in flat.items()
            if not any(key.endswith("/" + skip) for skip in IDENTITY_EXCLUDED)}


def prior_field_key(name):
    """`params_Epop.C` -> chiave della firma `params_Epop/C`."""
    return str(name).replace(".", "/", 1)


def missing_prior_fields(signature, theta_names=None):
    """Campi dei 28 parametri assenti dalla firma: un'omissione non e silenziosa."""
    import feature_contract as fc
    theta_names = list(theta_names or fc.THETA_NAMES)
    return [name for name in theta_names if prior_field_key(name) not in signature]


def simulator_signature(params):
    """Firma attesa DOPO la costruzione della rete ufficiale.

    adaptive_exp_net_clustered aggiunge Q_ge_out=Q_ge e
    Q_ge_in=Q_ge*R_Qe2e solo con n_clusters>=2 e R_pe2e!=1.
    Non sono nuovi parametri del prior: le formule vengono verificate anziche
    ignorare queste due chiavi (o tutti i campi aggiunti dal simulatore).
    """
    signature = identity_signature(params)
    net = params.get("params_net") or {}
    settings = params.get("params_settings") or {}
    derived = []
    if (settings.get("network_type") == "adex_clustered" and
            "n_clusters" in net and float(net["n_clusters"]) >= 2 and
            float(net["R_pe2e"]) != 1):
        pop = params["params_Epop"]
        values = (("Q_ge_out", pop["Q_ge"], "params_Epop.Q_ge"),
                  ("Q_ge_in", pop["Q_ge"]*net["R_Qe2e"],
                   "params_Epop.Q_ge * params_net.R_Qe2e"))
        for name, value, formula in values:
            canonical = canonical_scalar(value)
            if canonical is None or not np.isfinite(canonical["value"]):
                raise ObservationError("Peso sinaptico derivato non finito: " + name)
            field = "params_Epop/" + name
            signature[field] = canonical
            derived.append({"field": field, "formula": formula, "expected": canonical})
    return signature, derived


def compare_physics(left, right, rtol=1e-9, atol=0.0):
    """Confronto stretto fra due firme fisiche; elenca le differenze."""
    keys = sorted(set(left) | set(right))
    differences = []
    for key in keys:
        a, b = left.get(key), right.get(key)
        if a is None or b is None:
            differences.append({"field": key, "left": a, "right": b})
            continue
        if a.get("dim") != b.get("dim") or a.get("kind") != b.get("kind"):
            differences.append({"field": key, "left": a, "right": b,
                                "reason": "dimensione o tipo diversi"})
            continue
        if not np.isclose(float(a["value"]), float(b["value"]), rtol=rtol, atol=atol):
            differences.append({"field": key, "left": a, "right": b,
                                "reason": "valore diverso in unita base"})
    return differences


def seeds_from_params(params):
    settings = params.get("params_settings") or {}
    return {"random_seed": settings.get("random_seed"),
            "batch_seed": settings.get("batch_seed"),
            "sim_time": settings.get("sim_time"),
            "early_stopped": bool((params.get("params_analysis") or {}).get(
                "early_stopped", False))}


# --------------------------------------------------------------------- reali UTSA
def load_utsa_inputs(path=None):
    """Gli 8 ingressi UTSA fissi, nell'ordine del file congelato."""
    path = Path(path) if path else (Path(__file__).resolve().parent / "UTSA_INPUTS.json")
    entries = json.loads(path.read_text(encoding="utf-8"))
    if len(entries) != 8:
        raise ObservationError("Attesi 8 ingressi UTSA fissi, trovati " +
                               str(len(entries)))
    for entry in entries:
        if "id" not in entry or "path" not in entry:
            raise ObservationError("Ingresso UTSA senza id/path: " + repr(entry))
    return entries, str(path.resolve())


def condition_label(recording_id):
    """Etichetta provvisoria della condizione, dal nome del file.

    Le etichette dei nomi sono provvisorie e non provano l'effetto del farmaco:
    servono solo a scegliere le tre condizioni a priorita fissa.
    """
    lowered = str(recording_id).lower()
    if "cgp" in lowered:
        return "CGP"
    if "bic" in lowered:
        return "Bic"
    if "base" in lowered:
        return "Base"
    if "baclofen" in lowered:
        return "Baclofen"
    if "gaba" in lowered:
        return "GABA"
    if "nmda" in lowered:
        return "NMDA"
    if "ampa" in lowered or "apv" in lowered:
        return "AMPA+APV"
    if "glutamate" in lowered:
        return "Glutamate"
    return "sconosciuta"


def load_recording(folder):
    """Registrazione SpiQ -> (canali in secondi, fs, durata, metadati, import)."""
    folder = Path(folder)
    meta = spiq_io.read_meta(folder)
    trains, info = spiq_io.read_spikes(folder, meta)
    if meta["nchans"] and len(trains) != meta["nchans"]:
        raise ObservationError("Canali letti diversi da Nchans in " + str(folder))
    return trains, float(meta["fs"]), float(meta["duration_s"]), meta, info


def segment_channels(trains, start_s, length_s):
    """Spike in [start, start+length) riportati a zero: stesso taglio per ogni blocco."""
    return spiq_io.segment(trains, float(start_s), float(length_s))


def block_starts(duration_s, length_s=BENCHMARK_DURATION_S):
    """Inizio dei blocchi NON sovrapposti di 200.1 s; l'ultimo blocco incompleto non c'e."""
    return spiq_io.segment_starts(float(duration_s), float(length_s))


PRIMARY_BLOCK_INDEX = 4


def primary_block_window(index=PRIMARY_BLOCK_INDEX, length_s=BENCHMARK_DURATION_S):
    """Finestra del blocco di condizionamento primario, scelta a priori."""
    index = int(index)
    return [index * float(length_s), (index + 1) * float(length_s)]
