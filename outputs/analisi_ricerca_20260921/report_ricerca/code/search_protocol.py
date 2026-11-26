"""Protocollo fissato prima dei nuovi risultati: nessun training."""
import numpy as np

FEATURES = ["burst_interval_mean", "burst_interval_cv", "burst_width_mean", "burst_offset_time_mean"]
ARMS = [("ordinary", 1, 2026092201), ("high_density", 200, 2026092202)]
N_PER_ARM = 50
DISCOVERY_SEEDS = list(range(310001, 310051))
VALIDATION_SEEDS = [910001, 910002, 910003]
PROTOCOL = {
    "version": 1, "training": False, "dataset": "Riferimento ufficiale Demo 2; nessun dato UTSA",
    "discovery": {"n_per_arm": N_PER_ARM, "arms": ARMS, "simulation_seeds_paired_between_arms": DISCOVERY_SEEDS},
    "conditioning": "Stesso posterior originale, stesso vettore a 4 feature del riferimento completo 250 s; verifica numerica prima di campionare.",
    "evaluation": "Rate armonizzato: popolazione exc, bin 1 ms, smoothing 5 ms, orizzonte 200 s. Picchi in [5.1,200), profili completi [-1,3] s; detector originale invariato.",
    "timing_evaluation": "Stesse definizioni delle quattro feature, ricalcolate per TUTTI i circuiti e il target sulla finestra comune. Questi valori non sostituiscono il vettore usato per condizionare il posterior.",
    "eligibility": "Simulazione completa, almeno 3 picchi e 3 epoche morfologiche utilizzabili; quattro feature finite e positive. Questa e valutabilita, non una soglia di buon fit.",
    "score": {
        "timing": "media dei quattro |ln(feature/target)| / ln(1.25)",
        "height": "|ln(altezza_mediana/altezza_mediana_target)| / ln(1.25)",
        "shape": "RMSE dei profili mediani normalizzati / 0.1",
        "augmented": "(timing + height + shape)/3",
        "meaning": "25% e 0.1 sono scale di bilanciamento fissate a priori, non tolleranze validate o probabilita. Esportate anche le misure separate e la frontiera di Pareto.",
    },
    "selection": "Per ogni braccio: migliore sulle sole quattro feature e primi due sullo score esteso. Deduplicazione degli ID. Nessuna scelta manuale dopo aver visto le figure.",
    "validation": {"seeds": VALIDATION_SEEDS, "baseline": "Parametri originali del candidato 1 del job 142465, anch'essi risimulati con gli stessi nuovi seed", "max_new_simulations": 121},
    "limits": "Tre seed verificano solo stabilita stocastica, non generalizzazione a nuove registrazioni. Rate per elettrodo e per neurone non equivalenti; altezza e esplorativa. Nessuna garanzia di miglioramento. Posterior e simulatore restano invariati.",
}


def timing_features(bursts):
    times = np.asarray(bursts.get("burst_times", []), dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Tempi di picco non validi")
    mask = (times >= 5.1) & (times < 200)
    if mask.sum() < 3:
        return None
    widths = np.asarray(bursts["burst_widths"], dtype=float)
    ips = np.asarray(bursts["burst_width_ips"], dtype=float)
    if widths.shape != times.shape or ips.shape != (len(times), 2):
        raise ValueError("Larghezze dei burst incoerenti")
    selected = times[mask]
    intervals = np.diff(selected)
    values = np.array([intervals.mean(), intervals.std()/intervals.mean(), widths[mask].mean(), (ips[mask, 1]-selected).mean()])
    return values if np.isfinite(values).all() and (values > 0).all() else None


def scores(values, height, shape_rmse, target_values, target_height):
    values, target_values = np.asarray(values, float), np.asarray(target_values, float)
    if values.shape != (4,) or target_values.shape != (4,):
        raise ValueError("Attese quattro caratteristiche")
    if not np.isfinite(values).all() or not np.isfinite(target_values).all() or (values <= 0).any() or (target_values <= 0).any():
        raise ValueError("Caratteristiche non positive/finite")
    if not np.isfinite([height, target_height, shape_rmse]).all() or min(height, target_height) <= 0 or shape_rmse < 0:
        raise ValueError("Misure di forma o altezza non valide")
    timing = float(np.mean(np.abs(np.log(values/target_values))) / np.log(1.25))
    amplitude = float(abs(np.log(height/target_height)) / np.log(1.25))
    shape = float(shape_rmse / .1)
    return {"timing_score": timing, "height_score": amplitude, "shape_score": shape,
            "augmented_score": (timing+amplitude+shape)/3}


def eligible(row):
    return row.get("eligible", False) and row.get("state") == "evaluated" and all(isinstance(row.get(k), (int, float)) and np.isfinite(row[k]) for k in ("timing_score", "height_score", "shape_score", "augmented_score"))


def select(rows):
    selected = {}
    for arm, _, _ in ARMS:
        available = [r for r in rows if r.get("arm") == arm and eligible(r)]
        for criterion, n in (("timing_score", 1), ("augmented_score", 2)):
            for row in sorted(available, key=lambda r: (r[criterion], r["candidate_id"]))[:n]:
                record = selected.setdefault(row["candidate_id"], {"candidate_id": row["candidate_id"], "arm": arm, "selected_by": []})
                record["selected_by"].append(criterion)
    return list(selected.values())


def pareto_ids(rows):
    available = [r for r in rows if eligible(r)]
    out = []
    for a in available:
        va = np.array([a[k] for k in ("timing_score", "height_score", "shape_score")])
        dominated = False
        for b in available:
            vb = np.array([b[k] for k in ("timing_score", "height_score", "shape_score")])
            if (vb <= va).all() and (vb < va).any():
                dominated = True
                break
        if not dominated:
            out.append(a["candidate_id"])
    return out
