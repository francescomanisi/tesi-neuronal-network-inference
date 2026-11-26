#!/usr/bin/env python3
"""Costanti e primitive condivise della diagnostica descrittiva dei burst.

Copia ridotta e congelata di `outputs/valutazione_finale_v1/legacy_core.py`
(hash della fonte in FROZEN_SOURCES.json): sono mantenute SOLO le costanti e le
funzioni usate da `quality_core.py` (GRID, START, END, DT, validate_rate,
crossing). Il resto della fonte originale -- lettura di pickle, plotting,
tar/gz e l'orchestrazione del benchmark -- non e usato da questo pacchetto e non
viene ricopiato qui.

Nessuna inferenza, nessuna simulazione, nessuna soglia: solo la griglia comune
(-1 s .. +3 s dal picco, passo 1 ms) e la finestra di confronto 5.1-200 s.
"""
import numpy as np

START, END, DT = 5.1, 200.0, 0.001
GRID = np.arange(-1000, 3001, dtype=float) * DT


def validate_rate(t, y):
    """Rate su griglia 1 ms che copre la finestra comune fino a 200 s."""
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    if t.ndim != 1 or y.ndim != 1 or len(t) != len(y) or len(t) < 2:
        raise ValueError("Rate o asse temporale non monodimensionale/coerente")
    if not np.isfinite(t).all() or not np.isfinite(y).all() or not (np.diff(t) > 0).all():
        raise ValueError("Rate non finito o asse temporale non strettamente crescente")
    if t[0] > START or t[-1] < END - 1.1 * DT:
        raise ValueError("Rate non copre la finestra comune fino a 200 s")
    if not np.allclose(np.diff(t), DT, rtol=0, atol=1e-9):
        raise ValueError("Campionamento del rate diverso da 1 ms")
    return t, y


def crossing(grid, profile, level, side):
    """Attraversamento del livello piu vicino al picco; interpolazione lineare."""
    zero = int(np.argmin(abs(grid)))
    if side == "left":
        indices = np.where((profile[:zero] <= level) & (profile[1:zero + 1] > level))[0]
        i = int(indices[-1]) if len(indices) else None
    else:
        indices = np.where((profile[zero:-1] > level) & (profile[zero + 1:] <= level))[0]
        i = zero + int(indices[0]) if len(indices) else None
    if i is None:
        return float("nan")
    return float(grid[i] + (level - profile[i]) / (profile[i + 1] - profile[i])
                 * (grid[i + 1] - grid[i]))
