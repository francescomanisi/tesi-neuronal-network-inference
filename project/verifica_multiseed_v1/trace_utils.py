#!/usr/bin/env python3
"""Traccia di rate comune a riferimento e simulazioni, con finestre di burst.

Nessuna inferenza e nessun giudizio: questi helper servono solo a mettere
riferimento e simulazione sulla STESSA griglia temporale prima di disegnarli.

Definizione congelata della traccia armonizzata:
- bin 1 ms (dt = 0.001 s) via `spikes_summary.bin_population_spikes` ufficiale;
- smoothing gaussiano 5 ms (`smooth_std` = 0.005 s), come la configurazione
  `params_analysis` del riferimento;
- orizzonte esplicito [0, 200.1) per entrambi i rami.

La finestra dei burst e invece un ingrandimento locale in unita native: i picchi
vengono scelti per rango (altezza mediana fra i picchi accettati), mai per
somiglianza con il riferimento.
"""
import numpy as np

import legacy_core

T_END = 200.1
DT = 0.001
SMOOTH_STD = 0.005
ZOOM_HALF_S = 1.0
ZOOM_DT = 0.001
# Finestra dell'epoca di `quality_core` (legacy_core.GRID): -1 s .. +3 s dal picco.
# I profili normalizzati salvati in quality_profiles.npz sono su QUESTA griglia
# (4001 campioni), non su `zoom_grid()` (2001 campioni): in nsf_ricostruzione_v1 i
# pannelli dei profili usavano la seconda e il renderer scartava le curve.
EPOCH_PRE_S = 1.0
EPOCH_POST_S = 3.0


class ProfileGridError(ValueError):
    pass


def profile_grid():
    """Griglia dei profili normalizzati: identica a `legacy_core.GRID`."""
    return np.asarray(legacy_core.GRID, dtype=float).copy()


def epoch_grid(pre_s=EPOCH_PRE_S, post_s=EPOCH_POST_S, dt=ZOOM_DT):
    """Griglia relativa al picco da -pre_s a +post_s (zoom nativo)."""
    n_pre, n_post = int(round(pre_s / dt)), int(round(post_s / dt))
    return np.arange(-n_pre, n_post + 1, dtype=float) * dt


class TraceError(ValueError):
    pass


def truncate_spikes(spikes, t_end=T_END):
    """Copia degli spike con solo i tempi < t_end e `t_end` aggiornato."""
    if not isinstance(spikes, dict):
        raise TraceError("Serie di spike non in formato dizionario")
    out = {}
    for key, value in spikes.items():
        if key == "t_end":
            continue
        if not isinstance(value, dict):
            raise TraceError("La chiave " + str(key) + " non contiene un dizionario di serie")
        out[key] = {
            unit: np.asarray(train, dtype=float)[np.asarray(train, dtype=float) < t_end]
            for unit, train in value.items()
        }
    out["t_end"] = float(t_end)
    return out


def population_series(spikes, population="exc"):
    """Dizionario unit -> spike times di una singola popolazione."""
    key = population + "_spikes"
    if key not in spikes:
        raise TraceError("Popolazione assente nella serie: " + key)
    return spikes[key]


def harmonized_rate(series, bin_population_spikes, t_start=0.0, t_end=T_END,
                    dt=DT, smooth_std=SMOOTH_STD):
    """Rate di popolazione sulla griglia comune, con la funzione ufficiale."""
    t, rate = bin_population_spikes(series, t_start=t_start, t_end=t_end, dt=dt,
                                    return_fr=True, smooth_std=smooth_std,
                                    downsample_factor=None)
    t = np.asarray(t, dtype=float)
    rate = np.asarray(rate, dtype=float)
    if t.shape != rate.shape or t.ndim != 1 or len(t) < 2:
        raise TraceError("Traccia di rate ufficiale con forma inattesa")
    if not np.isfinite(t).all() or not np.isfinite(rate).all():
        raise TraceError("Traccia di rate ufficiale non finita")
    if (rate < 0).any():
        raise TraceError("Traccia di rate negativa")
    return t, rate


def validate_trace(t, rate, dt=DT, min_last_s=199.99):
    """Traccia ufficiale su griglia regolare che arriva almeno a `min_last_s`."""
    t = np.asarray(t, dtype=float)
    rate = np.asarray(rate, dtype=float)
    if t.ndim != 1 or rate.ndim != 1 or t.shape != rate.shape or len(t) < 2:
        raise TraceError("Traccia di rate con forma incoerente")
    if not np.isfinite(t).all() or not np.isfinite(rate).all():
        raise TraceError("Traccia di rate non finita")
    if (rate < 0).any():
        raise TraceError("Traccia di rate negativa")
    if not np.allclose(np.diff(t), dt, rtol=0, atol=1e-9):
        raise TraceError("Traccia di rate con passo diverso da 1 ms")
    if float(t[-1]) < float(min_last_s):
        raise TraceError("Traccia di rate troppo corta: ultimo campione " + str(float(t[-1])))
    return t, rate


def zoom_grid(half_s=ZOOM_HALF_S, dt=ZOOM_DT):
    return np.arange(-half_s, half_s + dt / 2.0, dt)


def rank_peak(peaks, heights, rank="median"):
    """Picco scelto per rango (default: altezza mediana). Nessun fit al riferimento."""
    peaks = np.asarray(peaks, dtype=float)
    heights = np.asarray(heights, dtype=float)
    if peaks.ndim != 1 or heights.ndim != 1 or peaks.shape != heights.shape:
        raise TraceError("Picchi/altezze con forma incoerente")
    if len(peaks) == 0:
        return None
    finite = np.isfinite(peaks) & np.isfinite(heights)
    peaks, heights = peaks[finite], heights[finite]
    if len(peaks) == 0:
        return None
    order = np.argsort(heights, kind="stable")
    if rank == "max":
        return float(peaks[order[-1]])
    if rank == "median":
        return float(peaks[order[len(order) // 2]])
    raise TraceError("Rango del picco non riconosciuto: " + str(rank))


def window_around(t, rate, center, half_s=ZOOM_HALF_S, dt=ZOOM_DT, pre_s=None,
                  post_s=None):
    """Finestra in unita native intorno a `center`, interpolata sulla griglia locale.

    Con `pre_s`/`post_s` la finestra e asimmetrica (es. -1..+3 s come l'epoca).
    """
    if center is None:
        return None, None
    t = np.asarray(t, dtype=float)
    rate = np.asarray(rate, dtype=float)
    if pre_s is not None or post_s is not None:
        rel = epoch_grid(half_s if pre_s is None else pre_s,
                         half_s if post_s is None else post_s, dt)
    else:
        rel = zoom_grid(half_s, dt)
    absolute = center + rel
    if absolute[0] < t[0] or absolute[-1] > t[-1]:
        return None, None
    return rel, np.interp(absolute, t, rate)


def profile_band(profiles, prefix="normalized", grid=None):
    """(q25, mediana, q75) del profilo allineato, o None se non disponibile.

    Con `grid` la lunghezza e verificata: un profilo su una griglia diversa e un
    errore esplicito (`ProfileGridError`), non una curva scartata in silenzio.
    """
    if not profiles:
        return None
    keys = (prefix + "_q25", prefix + "_median", prefix + "_q75")
    if any(key not in profiles for key in keys):
        return None
    band = tuple(np.asarray(profiles[key], dtype=float).reshape(-1) for key in keys)
    if grid is not None:
        expected = len(grid)
        lengths = sorted({len(item) for item in band})
        if lengths != [expected]:
            raise ProfileGridError(
                "Profilo con %s campioni, griglia con %d (-%.3g..+%.3g s)" % (
                    "/".join(str(n) for n in lengths), expected, -float(grid[0]),
                    float(grid[-1])))
    return band


def downsample_for_plot(t, y, max_points=6000):
    """Sottocampionamento deterministico solo per la resa grafica."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(t) <= max_points:
        return t, y
    step = int(np.ceil(len(t) / float(max_points)))
    return t[::step], y[::step]
