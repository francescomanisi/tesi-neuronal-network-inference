#!/usr/bin/env python3
"""Unico backend numerico MK1 per simulazioni raggruppate e dati reali.

Fonte delle opzioni: **solo** `demo2_data/5065886_MK1_params_dict_analysis_updated.pickle`
(SHA `fed970...`). Il file `target/analysis_options.pickle` prodotto dal run NSF
e una copia DERIVATA (`analysis_window` resa esplicita, `do_pca` disattivato): i
suoi byte differiscono, non e un'opzione MK1 valida, e viene usato solo come
provenienza. Il costruttore rifiuta esplicitamente quel file, con un messaggio che
spiega perche.

Perche esiste: le analisi precedenti (job 145197, esperimento ibrido) usavano due
convenzioni diverse per le stesse feature:

* `source_rates` sui dati simulati (dt_bin = dt_poprate, solo ramo `exc`,
  smoothing dell'autore);
* backend reale MK1 sui dati MEA, con spike riportati alla griglia di campionamento
  della registrazione.

Qui il backend e UNO SOLO e viene applicato identicamente a:

* spike simulati passati per il raggruppamento deterministico in 60 canali
  multiunita (`procedura.mea_view`), la stessa convenzione proxy dei dati reali;
* canali reali (elettrodi) letti dai file SpiQ.

Catena numerica congelata, senza soglie nuove e senza ibridi:

1. spike -> griglia di campionamento con `np.round(t*fs)/fs` (stesso
   arrotondamento per simulazioni e reali);
2. rate ufficiale AutoMIND con `compute_poprate_from_spikes` + smoothing
   dell'autore (`smooth_std`), `dt` = dt_poprate; il RATE E' A SEGNO e non viene
   mai tagliato: si registrano minimo e numero di campioni negativi;
3. eventi con il rilevatore v4.2 congelato (due scale, breve e lunga) sui conteggi
   per canale a 100 ms;
4. ancoraggio v2 (`procedura.anchor_indices_v2`): massimo locale con prominenza
   massima entro [inizio-0.3, fine+0.3] s;
5. formule dell'autore (`burst_from_indices`: `peak_prominences` + `peak_widths`
   con `rel_height` ufficiale, stessi kernel) e `compute_burst_summaries` per le
   quattro feature temporali.

Le quattro feature sono `feature_contract.FEATURES_4`; le due morfologiche non
sono usate da questo pilota (nessuna piscina selezionata per morfologia).
"""
import hashlib
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np

import detector_v42
import feature_contract as fc
import procedura as pr

AUTHOR_MK1_SHA = "fed9705649ad395e495491f534a94977368fdbc7759495f318f13bc83420f38f"
AUTHOR_MK1_PATH = ("/scratch1/fmanisi/automind_sara_test/demo2_data/"
                   "5065886_MK1_params_dict_analysis_updated.pickle")
MK1_SOURCE_FILE = "spikes_summary_official.py"
KERNEL_WINDOW = [-500, 2500]

# Semi dichiarati: il rumore 1e-7 di AutoMIND (aggiunto due volte: detection e
# misure) e le surrogate di v4.2 dipendono dal generatore globale di numpy.
DETECTION_SEED = 20241121
MEASURE_SEED = 20261013

# Contratto degli esiti dell'estrazione (unico per simulazioni e reali):
#   `measured`                 -> le quattro feature sono calcolate e nel dominio
#   `insufficient_bursts`      -> meno di due burst ancorati: statistica non definita
#   `insufficient_statistic`   -> la statistica non e definita su una traccia completa
#                                 (es. deviazione nulla: CV non calcolabile)
#   `excluded_feature_domain`  -> le feature esistono ma cadono fuori dal dominio
#                                 del contratto
# Sono tutti esiti LEGITTIMI di una traccia completa. I guasti tecnici restano
# distinti (`BackendError`, popolazioni vuote, durata incoerente, chiavi di
# feature assenti): un'estrazione malformata non viene mai mascherata da esclusione.
MEASURED = "measured"
LEGITIMATE_OUTCOMES = (MEASURED, "no_bursts_legitimate", "insufficient_bursts",
                       "insufficient_statistic", "excluded_feature_domain")


def _finite_or_none(value):
    return float(value) if value is not None and np.isfinite(value) else None


class BackendError(ValueError):
    pass


def derived_options_reason(options):
    """Perche un dizionario di analisi derivato NON e un'opzione MK1 valida."""
    analysis = options.get("params_analysis") or {}
    window = analysis.get("analysis_window")
    reasons = []
    if isinstance(window, (list, tuple)) and len(window) == 2 and window[1] is not None:
        reasons.append("analysis_window resa esplicita (" + repr(list(window)) + ")")
    if analysis.get("do_pca") is False:
        reasons.append("do_pca disattivato")
    return "; ".join(reasons)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def as_seconds(value, unit_s=None, seconds=None):
    """Valore temporale -> secondi (float).

    Il dizionario dell'autore puo contenere `brian2.Quantity` (le unita sono
    dichiarate dal pacchetto AutoMIND) oppure numeri puri in secondi. Le due
    possibilita vengono normalizzate a secondi: le funzioni dell'autore
    documentano `dt`, `dt_bin`, `smooth_std` e le finestre di burst in secondi e
    le usano dentro `int(valore/dt)`, che richiede un numero puro.
    """
    if value is None:
        return None
    if hasattr(value, "magnitude") or type(value).__name__ == "Quantity":
        if seconds is None:
            import brian2
            seconds = brian2.second
        return float(value / seconds)
    return float(value)


def load_official_module(path=None):
    """Carica `spikes_summary_official.py` (copia congelata, hash in FROZEN_SOURCES).

    L'import e differito: `spikes_summary_official` importa scipy, che non e
    disponibile nell'ambiente locale di preparazione, e questo modulo deve restare
    importabile per i test locali senza stack scientifico.
    """
    path = Path(path) if path else (Path(__file__).resolve().parent / MK1_SOURCE_FILE)
    if not path.is_file():
        raise BackendError("Copia congelata delle funzioni dell'autore assente: " + str(path))
    spec = importlib.util.spec_from_file_location("pilota_frozen_author_spikes", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        raise BackendError(
            "Le funzioni dell'autore richiedono scipy, non disponibile in questo "
            "ambiente: " + str(exc) + ". L'estrazione reale avviene solo "
            "nell'ambiente HPC.") from exc
    return module


def analysis_noise(n, seed=MEASURE_SEED):
    """Rumore identico a quello di `get_popburst_peaks` dopo `np.random.seed(seed)`."""
    np.random.seed(int(seed))
    return np.random.normal(0, 1e-7, size=int(n))


def burst_from_indices(rate, fs, indices, kwargs, ss, noise):
    """Stesso dizionario di `get_popburst_peaks`, ma con i picchi imposti (v4.2+v2)."""
    from scipy import signal
    pk = np.asarray(sorted(int(value) for value in indices), dtype=int)
    x = np.asarray(rate, dtype=float) + noise
    if len(pk):
        proms = signal.peak_prominences(x, pk, wlen=int(kwargs["burst_wlen"] * fs))
        widths = signal.peak_widths(x, pk, rel_height=kwargs["burst_rel_height"],
                                   prominence_data=proms)
    else:
        widths = (np.array([]), np.array([]), np.array([]), np.array([]))
    window = [int(kwargs["burst_win"][0] * fs), int(kwargs["burst_win"][1] * fs)]
    kernels = ss._collect_epochs(np.asarray(rate, dtype=float), pk, window, False)
    return {"burst_times": pk / fs, "burst_heights": np.asarray(rate, dtype=float)[pk],
            "burst_kernels": kernels, "burst_widths": widths[0] / fs,
            "burst_width_heights": widths[1],
            "burst_width_ips": (np.vstack([ips for ips in zip(widths[2], widths[3])]) / fs
                                if widths[2].any() else [])}


def extract_features(burst, ss, names=fc.FEATURES_4):
    """Le quattro formule dell'autore, dal dizionario di burst ancorato."""
    if len(burst["burst_kernels"]) < 2:
        return None, {"state": "insufficient_bursts",
                      "reason": ("meno di due burst completi: nessuna larghezza/IBI "
                                 "calcolabile con le formule dell'autore")}
    frame = ss.compute_burst_summaries(burst)
    row = frame.iloc[0].to_dict()
    missing = [name for name in names if name not in row]
    if missing:
        # Contratto dell'estrattore violato: guasto tecnico, non esclusione.
        raise BackendError("Feature dell'autore assenti: " + ", ".join(missing))
    values = np.asarray([row[name] for name in names], dtype=float)
    if not np.isfinite(values).all():
        nonfinite = [name for name, value in zip(names, values)
                     if not np.isfinite(value)]
        return None, {
            "state": "insufficient_statistic",
            "reason": ("statistica non definita su una traccia completa (IBI o "
                       "deviazione degenere): " + ", ".join(nonfinite)),
            "nonfinite_features": nonfinite,
            "values": {name: (None if not np.isfinite(value) else float(value))
                       for name, value in zip(names, values)}}
    if not fc.valid_mask(values[None, :], names)[0]:
        outside = []
        for name, value in zip(names, values):
            spec = fc.TRANSFORMS[name]
            if spec["kind"] == "log10" and not value > 0:
                outside.append(name + " (log10 richiede > 0)")
            elif spec["lower"] is not None and value < spec["lower"]:
                outside.append(name + " (< limite inferiore)")
            elif spec["upper"] is not None and value > spec["upper"]:
                outside.append(name + " (> limite superiore)")
        return None, {
            "state": "excluded_feature_domain",
            "reason": ("feature calcolate ma fuori dal dominio del contratto: " +
                       ", ".join(outside)),
            "values": {name: float(value) for name, value in zip(names, values)}}
    return {name: float(value) for name, value in zip(names, values)}, {"state": MEASURED}


class Backend:
    """Backend MK1 congelato: rate a segno, v4.2, ancoraggio v2, formule dell'autore."""

    def __init__(self, options_path, expected_sha=AUTHOR_MK1_SHA, ss=None):
        if not expected_sha:
            raise BackendError("Hash SHA256 obbligatorio: nessun pickle fidato senza hash")
        options_path = Path(options_path)
        if not options_path.is_file():
            raise BackendError("Dizionario di analisi MK1 assente: " + str(options_path))
        observed = sha256(options_path)
        if observed != expected_sha:
            derived = ""
            try:
                with options_path.open("rb") as handle:
                    derived = derived_options_reason(pickle.load(handle))
            except Exception:
                derived = ""
            hint = (". Il file sembra l'artefatto DERIVATO del run NSF (" + derived +
                    "): le opzioni MK1 devono venire da "
                    "demo2_data/5065886_MK1_params_dict_analysis_updated.pickle. "
                    "Il derivato serve solo come provenienza.") if derived else ""
            raise BackendError("SHA256 del dizionario MK1 diverso dall'atteso: " +
                               observed + hint)
        with options_path.open("rb") as handle:
            self.options = pickle.load(handle)
        try:
            settings = self.options["params_analysis"]
            dt_poprate = settings["dt_poprate"]
            dt_bin = self.options["params_settings"]["dt"]
        except (KeyError, TypeError) as exc:
            raise BackendError("Dizionario MK1 senza dt/dt_poprate: " + str(exc)) from exc
        if set(settings.get("pop_sampler") or {}) != {"exc"}:
            raise BackendError(
                "Atteso il campionatore MK1 completo sulla sola popolazione 'exc': " +
                repr(settings.get("pop_sampler")))
        # brian2.second e l'unita "1 s": le Quantities del dizionario vengono
        # convertite a secondi puri, come fa il backend verificato del job ibrido.
        self.dt = as_seconds(dt_poprate)
        self.dt_bin = as_seconds(dt_bin)
        if not 0 < self.dt_bin <= self.dt:
            raise BackendError("Passi temporali del dizionario MK1 incoerenti")
        # Guardia di unita: il rate MK1 e su griglia di millisecondi. Un valore
        # "1.0" al posto di "0.001" (millisecondi interpretati come secondi)
        # sarebbe un errore silenzioso, quindi viene rifiutato esplicitamente.
        if self.dt > 0.05 or self.dt_bin > 0.05:
            raise BackendError(
                "dt/dt_bin fuori scala per un rate in secondi (dt=" + str(self.dt) +
                " s, dt_bin=" + str(self.dt_bin) + " s): le unita del dizionario "
                "vanno dichiarate, non interpretate.")
        ratio = self.dt / self.dt_bin
        if abs(ratio - round(ratio)) > 1e-9 or round(ratio) < 1:
            raise BackendError("dt/dt_bin non e un intero >= 1: " + str(ratio))
        self.settings = settings
        self.smooth_std_s = as_seconds(settings.get("smooth_std"))
        if self.smooth_std_s is not None and not 0 < self.smooth_std_s <= 0.1:
            raise BackendError(
                "smooth_std fuori scala (0, 0.1] s: " + str(self.smooth_std_s) +
                ". Un valore in millisecondi passato come secondi distorcerebbe "
                "lo smoothing: le unita vanno dichiarate.")
        self.kwargs = {key: value for key, value in settings.items() if "burst_" in key}
        for key in ("burst_wlen", "min_burst_distance"):
            if key in self.kwargs:
                self.kwargs[key] = as_seconds(self.kwargs[key])
        if "burst_win" in self.kwargs:
            self.kwargs["burst_win"] = [as_seconds(value)
                                        for value in self.kwargs["burst_win"]]
        # Only require fields used by our anchoring/measurement path. The
        # author's separate detector names its distance min_burst_distance;
        # it is not a v4.2 measurement dependency and must not be fabricated.
        required = ("burst_wlen", "burst_win", "burst_rel_height")
        missing = [key for key in required if key not in self.kwargs]
        if missing:
            raise BackendError("Parametri di burst assenti dal dizionario MK1: " +
                               ", ".join(missing))
        self.kwargs["verbose"] = False
        self.options_sha256 = observed
        self.options_path = str(options_path.resolve())
        self.ss = ss if ss is not None else load_official_module()
        self.source_sha256 = sha256(Path(__file__).resolve().parent / MK1_SOURCE_FILE)
        self.provenance = {
            "options_path": self.options_path, "options_sha256": observed,
            "source_file": MK1_SOURCE_FILE, "source_sha256": self.source_sha256,
            "dt_s": self.dt, "dt_bin_s": self.dt_bin,
            "smooth_std_s": self.smooth_std_s,
            "detection": {"detector": "v4.2 (breve 0.1/min + lunga 0.025/min)",
                          "bin_s": detector_v42.CONFIG["short"]["bin_s"],
                          "seed": DETECTION_SEED},
            "anchor": {"method": "procedura.anchor_indices_v2",
                       "pad_s": pr.PAD_S, "measure_seed": MEASURE_SEED},
            "formulas": ("peak_prominences + peak_widths rel_height ufficiale e "
                         "compute_burst_summaries dell'autore"),
            "signed_rate_retained": True,
        }

    # ------------------------------------------------------------------ rate
    def rate(self, trains, spike_fs, duration):
        """Rate ufficiale (a segno) e griglia temporale, con l'arrotondamento reale."""
        duration = float(duration)
        spike_fs = float(spike_fs)
        if duration <= 0 or spike_fs <= 0:
            raise BackendError("Durata o frequenza di campionamento non positive")
        converted = {"exc_spikes": {str(index): np.round(np.asarray(train, dtype=float)
                                                        * spike_fs) / spike_fs
                                    for index, train in enumerate(trains)}}
        np.random.seed(int(DETECTION_SEED))
        rates = self.ss.compute_poprate_from_spikes(
            converted, t_collect=(0.0, duration), dt=self.dt, dt_bin=self.dt_bin,
            pop_sampler={"exc": None}, smooth_std=self.smooth_std_s)
        rate = np.asarray(self.ss.compute_average_pop_rates(rates, {"exc": None}),
                          dtype=float)
        t = np.asarray(rates["t_ds"], dtype=float)
        if t.shape != rate.shape or not np.isfinite(rate).all():
            raise BackendError("Rate ufficiale con forma o valori inattesi")
        return t, rate

    # ---------------------------------------------------------------- eventi
    def events(self, trains, duration):
        """Eventi v4.2 congelati sui conteggi per canale a 100 ms."""
        np.random.seed(int(DETECTION_SEED))
        return detector_v42.detect(trains, float(duration))

    # ------------------------------------------------------------ estrazione
    def extract(self, trains, spike_fs, duration, seed=MEASURE_SEED):
        """Estrazione completa: rate, eventi v4.2, ancoraggio v2, quattro formule.

        Restituisce `(record, trace)`: `record` e serializzabile in JSON, `trace`
        contiene gli array della traccia di rate, che vengono salvati a parte e
        non finiscono nel JSON.
        """
        duration = float(duration)
        t, rate = self.rate(trains, spike_fs, duration)
        fs = 1.0 / float(t[1] - t[0])
        detection = self.events(trains, duration)
        noise = analysis_noise(len(rate), seed)
        anchors, rejections = pr.anchor_indices_v2(
            detection["events"], rate, fs, self.kwargs["burst_wlen"], noise)
        burst = burst_from_indices(rate, fs, anchors, self.kwargs, self.ss, noise)
        features, outcome = extract_features(burst, self.ss)
        if outcome["state"] == "insufficient_bursts" and len(anchors) == 0:
            outcome = {"state": "no_bursts_legitimate",
                       "reason": ("nessun burst ancorato nella traccia: esclusione "
                                  "matematica, non un guasto tecnico")}
        record = {
            "state": outcome["state"], "outcome": outcome,
            "legitimate_outcome": outcome["state"] in LEGITIMATE_OUTCOMES,
            "features": features, "feature_order": list(fc.FEATURES_4),
            "rate": {"samples": int(len(rate)), "dt_s": float(1.0 / fs),
                     "dt_bin_s": self.dt_bin, "first_t_s": float(t[0]),
                     "last_t_s": float(t[-1]), "min": float(rate.min()),
                     "max": float(rate.max()),
                     "negative_samples": int((rate < 0).sum())},
            "burst": {"anchored": int(len(anchors)),
                      "times_s": [float(value / fs) for value in anchors],
                      "frequency_hz": len(anchors)/duration,
                      "frequency_per_min": 60*len(anchors)/duration,
                      "frequency_definition": "all anchored peaks / observed duration, not 1/meanIBI",
                      "heights": [float(value) for value in burst["burst_heights"]]},
            "detection": {"v42_total": int(detection["summary"]["events"]),
                          "short_events": int(detection["summary"]["short_events"]),
                          "long_added": int(detection["summary"]["long_added"]),
                          "active_channels": int(detection["summary"]["active_channels"]),
                          "total_channels": int(detection["summary"]["total_channels"]),
                          "P_threshold_short": _finite_or_none(detection["summary"]["P_threshold_short"]),
                          "P_threshold_long": _finite_or_none(detection["summary"]["P_threshold_long"])},
            "anchor_rejections": rejections,
            "anchor_rejected_count": int(len(rejections)),
            "provenance": {**self.provenance, "spike_fs_hz": float(spike_fs),
                           "duration_s": duration, "measure_seed": int(seed)},
        }
        trace = {"t": t, "rate": rate,
                 "burst_times": np.asarray([value / fs for value in anchors], dtype=float),
                 "burst_heights": np.asarray(burst["burst_heights"], dtype=float)}
        return record, trace

    def dump_provenance(self):
        return json.loads(json.dumps(self.provenance))
