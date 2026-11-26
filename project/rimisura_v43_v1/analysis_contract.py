#!/usr/bin/env python3
"""Contratto di `compute_summary_features` verificato sul sorgente AutoMIND pinnato.

Sorgente di riferimento (checkout locale del commit
`43dceb5c4ca8cdada7a6d9014ebdf7697a599c53`,
`automind/utils/analysis_utils.py`):

```python
def compute_summary_features(spikes, params_dict):
    if "t_end" in spikes.keys():
        t_end = spikes["t_end"]
    else:
        t_end = 200.1
    ...
    pop_rates_raw = spikes_summary.compute_poprate_from_spikes(
        spikes, t_collect=(0, t_end), dt=dt, dt_bin=dt, ...)
```

Conseguenze applicate qui, senza assumere nulla:

- la durata dell'analisi viene dalla chiave `t_end` del dizionario degli spike
  quando esiste, altrimenti dal default letterale del sorgente;
- per una simulazione la chiave `t_end` NON viene scritta a mano: viene presa la
  durata effettivamente richiesta e usata dal simulatore (`params_settings.sim_time`
  convertita in secondi) e, se il dizionario porta gia un `t_end` proprio, i due
  valori devono coincidere entro tolleranza. Una discordanza e un fallimento
  tecnico esplicito, non un'analisi silenziosa su una durata ipotizzata;
- per il riferimento la finestra e una scelta dichiarata (primi 200.1 s della
  registrazione), resa esplicita anche in `params_analysis.analysis_window` e
  verificata contro i dati.
"""
import numpy as np

T_END_DEFAULT = 200.1
T_END_TOLERANCE = 1e-6
PINNED_SOURCE = "work/automind_official_alignment/automind/utils/analysis_utils.py"
PINNED_SOURCE_MARKERS = ('if "t_end" in spikes.keys():', 't_end = spikes["t_end"]',
                         "t_end = 200.1")


class AnalysisContractError(ValueError):
    pass


def resolve_t_end(spikes, duration_s=None, expected_s=T_END_DEFAULT,
                  tolerance=T_END_TOLERANCE):
    """t_end coerente con il contratto del sorgente; discordanze = errore esplicito."""
    expected_s = float(expected_s)
    reported = spikes.get("t_end") if isinstance(spikes, dict) else None
    record = {"expected_s": expected_s, "tolerance_s": float(tolerance),
              "contract": "compute_summary_features: spikes['t_end'] se presente, "
                          "altrimenti il default letterale del sorgente",
              "pinned_source": PINNED_SOURCE}
    if duration_s is not None:
        duration_s = float(duration_s)
        record["duration_from_simulation_params_s"] = duration_s
        if abs(duration_s - expected_s) > float(tolerance):
            raise AnalysisContractError(
                "Durata del simulatore diversa dalla finestra comune: " +
                str(duration_s) + " s invece di " + str(expected_s) + " s")
    if reported is not None:
        reported = float(reported)
        record["spikes_t_end_s"] = reported
        record["source"] = "spikes['t_end']"
        if duration_s is not None and abs(reported - duration_s) > float(tolerance):
            raise AnalysisContractError(
                "Il dizionario degli spike dichiara t_end=" + str(reported) +
                " s ma il simulatore ha usato " + str(duration_s) + " s: analisi "
                "interrotta invece di scegliere una delle due durate")
        if abs(reported - expected_s) > float(tolerance):
            raise AnalysisContractError(
                "t_end degli spike diverso dalla finestra comune: " + str(reported))
        return reported, record
    if duration_s is None:
        raise AnalysisContractError(
            "Nessun t_end negli spike e nessuna durata verificata disponibile: "
            "nessuna durata ipotizzata")
    record["source"] = "durata verificata dai parametri del simulatore"
    return expected_s, record


def assert_analysis_window(params_analysis, expected_window):
    """La finestra di analisi usata deve essere quella dichiarata, non un default."""
    window = params_analysis.get("analysis_window")
    if not window or len(window) != 2:
        raise AnalysisContractError("analysis_window assente o malformata: " + repr(window))
    observed = [None if value is None else float(value) for value in window]
    expected = [None if value is None else float(value) for value in expected_window]
    if observed != expected:
        raise AnalysisContractError(
            "Finestra di analisi diversa da quella dichiarata: " + repr(observed) +
            " invece di " + repr(expected))
    return observed


def verify_pinned_source(path):
    """Verifica testuale del contratto sul sorgente pinnato (se disponibile)."""
    from pathlib import Path
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("sorgente AutoMIND pinnato assente: " + str(path))
    text = path.read_text(encoding="utf-8")
    missing = [marker for marker in PINNED_SOURCE_MARKERS if marker not in text]
    if missing:
        raise AnalysisContractError(
            "Il sorgente pinnato non contiene il contratto atteso sul t_end: " +
            ", ".join(missing))
    return {"path": str(path), "markers_found": len(PINNED_SOURCE_MARKERS),
            "contract": "t_end da spikes['t_end'] oppure default 200.1"}


def summarize_duration(duration_s):
    """Arrotondamento sicuro per i report (nessun valore inventato)."""
    if duration_s is None:
        return None
    return float(np.round(float(duration_s), 6))
