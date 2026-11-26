"""Protocollo fissato prima dei nuovi risultati: nessun training."""
import numpy as np

FEATURES = ["burst_interval_mean", "burst_interval_cv", "burst_width_mean", "burst_offset_time_mean"]
ARMS = [("prior", 1, 2026092301)]
N_PER_ARM = 200
DISCOVERY_SEEDS = list(range(410001, 410201))
VALIDATION_SEEDS = [920001, 920002, 920003]
PROTOCOL = {
    "version": "prior_pilot_1", "training": False, "dataset": "Riferimento ufficiale Demo 2; nessun dato UTSA",
    "discovery": {"n_per_arm": N_PER_ARM, "arms": ARMS, "simulation_seeds_paired_between_arms": DISCOVERY_SEEDS},
    "conditioning": "NESSUN condizionamento o campionamento dal posterior. 200 estrazioni indipendenti dal file prior originale, con nomi, unita e margini confrontati con i metadati del posterior. Il posterior viene letto solo per verificare compatibilita e riferimento.",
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
    "selection": "Sul prior: primo sulle quattro feature, primi due per forma normalizzata, primi due sullo score esteso; massimo cinque circuiti deduplicati. La selezione per sola forma mantiene visibili eventuali peggioramenti degli altri aspetti.",
    "validation": {"seeds": VALIDATION_SEEDS, "baseline": "old_001, high_density_018 e high_density_043 congelati dai precedenti esperimenti; tutti ripetuti con gli stessi tre NUOVI semi", "max_new_simulations": 224},
    "limits": "Pilota casuale di 200 campioni in 28 dimensioni: un esito negativo non esclude profili migliori nel prior. Arresti anticipati originali mantenuti e riportati come osservazioni censurate, non assenza dimostrata di burst. Tre seed non dimostrano generalizzazione. Rate per elettrodo e per neurone non equivalenti; altezza esplorativa. Questo e screening dal prior, non ABC calibrato, ottimizzazione adattiva o nuovo posterior.",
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
        for criterion, n in (("timing_score", 1), ("shape_score", 2), ("augmented_score", 2)):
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
