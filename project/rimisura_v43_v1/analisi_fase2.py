"""Analisi della fase 2: CV dopo 20 s, vicini per D_late e parametri irregolari contro metronomici.

Stesse regole di outputs/analisi_cv_transiente/vicini_e_parametri.py (fissate prima di quei risultati):
righe con almeno 4 burst dopo 20 s; irregolare se CV dopo 20 s >= 0,3, metronomo se < 0,1; parametri
normalizzati ai limiti del prior; AUC = P(parametro piu alto nelle irregolari) con IC95% da 500
bootstrap (generatore default_rng(0), stesso ordine di estrazione); D_late = somma |log10(sim/reale)|
su IBI dopo 20 s, CV dopo 20 s, larghezza e offset (intera traccia). Qui le stesse funzioni sono
applicate alle misure v4.2 (riferimento 147140) e v4.3 (questo job).
"""
import json
import re
from pathlib import Path

import numpy as np

import misure_dopo20 as md

HERE = Path(__file__).resolve().parent


def prior_limits(path=HERE / "PRIOR_CONTRACT.json"):
    prior = json.loads(Path(path).read_text(encoding="utf-8"))
    names = list(prior["names"])
    limits = [tuple(map(float, m)) for m in
              re.findall(r"Uniform\(low: ([-\d.e]+), high: ([-\d.e]+)\)", prior["distribution"])]
    if len(names) != 28 or len(limits) != 28:
        raise ValueError("PRIOR_CONTRACT.json: attesi 28 nomi e 28 limiti")
    short = [n.split(".")[-1] + ("_I" if "Ipop" in n else "") for n in names]
    return names, short, limits


def late_rows(rows, min_late=4):
    """Righe con tempi e almeno `min_late` burst dopo 20 s; ordine di ingresso conservato.

    Ogni riga in ingresso: dict(task, theta, times_s, features, split, ...).
    """
    out = []
    for r in rows:
        times = r.get("times_s")
        if not times:
            continue
        late = md.late_stats(times)
        if late["n_late"] < min_late:
            continue
        f = r.get("features") or {}
        out.append(dict(r, n_late=late["n_late"], ibi_late=late["ibi_late"],
                        cv_late=np.nan if late["cv_late"] is None else late["cv_late"],
                        cv2_late=np.nan if late["cv2_late"] is None else late["cv2_late"],
                        width=f.get("burst_width_mean"), offset=f.get("burst_offset_time_mean")))
    return out


def auc(a, b):
    """P(valore in a > valore in b): 0,5 = nessuna differenza (ranghi, come nel riferimento)."""
    allv = np.r_[a, b]
    ranks = allv.argsort().argsort() + 1.
    return float((ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def parameter_auc(rows, irregular=0.3, metronome=0.1, n_boot=500, seed=0, prior_path=HERE / "PRIOR_CONTRACT.json"):
    names, short, limits = prior_limits(prior_path)
    irr = [r for r in rows if r["cv_late"] >= irregular]
    reg = [r for r in rows if r["cv_late"] < metronome]
    result = dict(n_irregolari=len(irr), n_metronomi=len(reg), n_intermedi=len(rows) - len(irr) - len(reg),
                  n_righe=len(rows), parametri=[])
    if len(irr) < 2 or len(reg) < 2:
        result["nota"] = "troppo poche reti irregolari o metronomiche per l'AUC"
        return result

    def unit(rs):
        return np.array([[(x - lo) / (hi - lo) for x, (lo, hi) in zip(r["theta"], limits)] for r in rs])
    xi, xr = unit(irr), unit(reg)
    rng = np.random.default_rng(seed)
    stats = []
    for j, n in enumerate(short):
        a = auc(xi[:, j], xr[:, j])
        boot = [auc(xi[rng.integers(0, len(xi), len(xi)), j], xr[rng.integers(0, len(xr), len(xr)), j])
                for _ in range(n_boot)]
        stats.append(dict(param=n, nome=names[j], auc=a,
                          ic95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                          mediana_irregolari=float(np.median([r["theta"][j] for r in irr])),
                          mediana_metronomi=float(np.median([r["theta"][j] for r in reg]))))
    stats.sort(key=lambda s: -abs(s["auc"] - .5))
    result["parametri"] = stats
    return result


def neighbours(rows, target, k=10):
    """Primi k per D_late (somma |log10|) rispetto a un bersaglio {ibi, cv_after20, width, offset}."""
    scored = []
    for r in rows:
        cv = None if not np.isfinite(r["cv_late"]) else r["cv_late"]
        d = md.d_late(r["ibi_late"], cv, r["width"], r["offset"], target)
        if d is not None and np.isfinite(d):
            scored.append((d, r))
    scored.sort(key=lambda x: x[0])
    return [dict(task=r["task"], D_late=d, ibi_late=r["ibi_late"], cv_late=r["cv_late"], width=r["width"],
                 offset=r["offset"], n_late=r["n_late"], split=r.get("split"))
            for d, r in scored[:k]]


def cv_counts(rows, irregular=0.3, metronome=0.1):
    cvs = np.array([r["cv_late"] for r in rows], float)
    cvs = cvs[np.isfinite(cvs)]
    return {"n": int(len(cvs)), "irregolari": int((cvs >= irregular).sum()),
            "metronomi": int((cvs < metronome).sum()),
            "mediana": float(np.median(cvs)) if len(cvs) else None}
