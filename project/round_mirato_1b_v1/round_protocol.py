#!/usr/bin/env python3
"""Protocollo CONGELATO del round mirato v1 (job 1: dataset, nessun training).

Le definizioni qui dentro sono dichiarate PRIMA di vedere i risultati e non
dipendono dai dati osservati:

- selezione deterministica di 1000 righe accettate con sottopicchi + 500 righe
  accettate senza sottopicchi (con shortfall esplicito, mai duplicazione);
- 500 perturbazioni bilanciate su 6 centri (`vicini_6feature` ranghi 5, 6, 12,
  13, 23, 30) e 2 sigma (0.05 e 0.10) nello spazio unitario del prior, con clip
  ai limiti e semi nuovi dichiarati;
- potenza relativa di banda calcolata con Welch sulle stesse impostazioni per
  riferimento e simulazioni, denominatore 0.5-8 Hz, DC esclusa, denominatore
  finito e positivo obbligatorio;
- conteggio delle riverberazioni sul profilo mediano normalizzato con la regola
  esplicita (massimi locali in 0.6..2.5 s, altezza > 0.3, prominenza >= 0.1,
  separazione minima 0.25 s);
- metriche di forma riprese da `quality_core` (rise_10_90, decay_90_10,
  width_50, late_area_fraction, occupancy80, time_above50_postpeak,
  tail_level_2p5_3);
- etichette descrittive per il classificatore e scale fisiche dichiarate per la
  distanza di forma (pesi uguali, mai ottimizzati dopo i risultati).

`PROTOCOL_ROUND.json` e' l'artefatto verificabile: il test
`test_pacchetto_round.py` controlla che il file corrisponda a questo modulo. Un
file diverso significa che il protocollo e' stato modificato dopo il congelamento.
"""
import json
from pathlib import Path

PROTOCOL_NAME = "round_mirato_1"
PROTOCOL_FILE = "PROTOCOL_ROUND.json"

# Le 6 feature ufficiali (ordine del contratto) e i 4 gruppi di feature nuove.
SIX_FEATURES = ("burst_interval_mean", "burst_interval_cv", "burst_width_mean",
                "burst_offset_time_mean", "burst_mean_fr_mean",
                "burst_numsubpeaks_mean")

SHAPE_KEYS = ("rise_10_90_s", "decay_90_10_s", "width_50_s", "late_area_fraction",
              "occupancy80_first_second", "time_above50_postpeak_s",
              "tail_level_2p5_3")

BAND_KEYS = ("relpow_0.5_1Hz", "relpow_1_2Hz", "relpow_2_4Hz", "relpow_4_8Hz")

REVERB_KEYS = ("reverb_count", "reverb_max_height", "reverb_first_time_s",
               "reverb_mean_spacing_s")

NEW_FEATURE_KEYS = SHAPE_KEYS + BAND_KEYS + REVERB_KEYS

DATASET = {
    "stratum_with_subpeaks": 1000,
    "stratum_without_subpeaks": 500,
    "subpeak_feature": "burst_numsubpeaks_mean",
    "subpeak_rule": "> 0",
    "seed": 20261002,
    "sampling": "campionamento uniforme senza reimmissione, seme congelato; ogni "
                "riga selezionata porta la probabilita di inclusione del suo strato",
    "shortfall_rule": "se uno strato non ha abbastanza righe, lo shortfall e "
                      "registrato e colmato in modo deterministico con righe "
                      "disponibili dell'altro strato, mai duplicando un row_id",
}

PERTURBATION = {
    "total": 500,
    "sigmas": (0.05, 0.10),
    "centers_group": "vicini_6feature",
    "centers_ranks": (5, 6, 12, 13, 23, 30),
    "seed": 20261003,
    "space": "box unitario del prior verificato: u = (theta - low) / (high - low)",
    "noise": "additiva gaussiana nello spazio unitario",
    "clip": "[0, 1] dopo il rumore, poi ritorno allo spazio fisico",
    "balance": "celle (centro x sigma) riempite per differenza massima 1, con "
               "riempimento deterministico del resto in ordine congelato",
    "nature": "questo misto con clipping e' una distribuzione PROPOSAL, non un "
              "campione da un futuro prior locale uniforme",
    "seeds": "random_seed e batch_seed nuovi, generati da un seme congelato e "
             "registrati per ogni task",
}

SPECTRAL = {
    "bands_hz": ((0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0)),
    "denominator_hz": (0.5, 8.0),
    "dc_excluded": True,
    "estimator": "Welch",
    "window": "hann",
    "segment_s": 4.096,
    "overlap_fraction": 0.5,
    "detrend": "constant",
    "sampling_hz": 1000.0,
    "requirement": "il denominatore 0.5-8 Hz deve essere finito e > 0; altrimenti "
                   "le potenze relative sono null con motivo esplicito",
    "output": "quota della potenza 0.5-8 Hz in ciascuna banda (somma <= 1), con le "
              "stesse impostazioni per riferimento e simulazioni",
}

REVERB = {
    "profile_grid_s": (-1.0, 3.0),
    "window_s": (0.6, 2.5),
    "min_height": 0.3,
    "min_prominence": 0.1,
    "min_separation_s": 0.25,
    "definition": "massimi locali del profilo mediano normalizzato ((rate-baseline)/"
                  "ampiezza) nella finestra, con altezza > 0.3, prominenza >= 0.1 e "
                  "separazione minima 0.25 s fra picchi accettati",
    "prominence": "prominenza topografica calcolata sul profilo completo; nessun "
                  "aggiustamento dopo aver visto i dati",
    "fallback": "NESSUN ripiego: se il profilo mediano QC non esiste (nessuna epoca "
                "accettata) il conteggio e' null con motivo. Usare una singola epoca "
                "cambierebbe la metrica definita.",
    "profile_pipeline": "il profilo e' ricalcolato dalla traccia con quality_core, con "
                        "la stessa pipeline per riferimento e simulazioni; un profilo "
                        "salvato in precedenza e' solo un controllo di coerenza e la "
                        "differenza resta registrata (mai usato come valore)",
    "status": "esplorativo",
}

LABELS = {
    "plateau": "occupancy80_first_second >= 0.5 (etichetta descrittiva di quality_core)",
    "riverberazione": "reverb_count >= 1 secondo la regola congelata",
    "spalla": "(occupancy80_first_second < 0.5) e (decay_90_10_s >= 0.5) e "
              "(tail_level_2p5_3 > 0.05): decadimento lento senza plateau",
    "nessuna": "nessuna delle precedenti",
    "priority": "plateau, poi riverberazione, poi spalla: le etichette sono "
                "descrittive e possono sovrapporsi; la priorita' rende la classe "
                "unica per il classificatore",
}

CLASSIFIER = {
    "model": "albero di decisione CART poco profondo, implementato in NumPy "
             "(nessuna dipendenza da scikit-learn)",
    "max_depth": 3,
    "min_samples_leaf": 20,
    "min_class_train": 20,
    "min_class_test": 10,
    "importance_repeats": 20,
    "importance_seed": 20261004,
    "split": "per circuito genitore: hash stabile di row_id (righe di training) o "
             "del row_id del centro (perturbazioni), 70% train / 30% holdout",
    "importance": "permutazione della singola feature sull'holdout, 20 ripetizioni "
                  "con seme congelato, calo di accuratezza bilanciata",
    "caveat": "descrittivo, non causale; le etichette dipendono da soglie "
              "esplorative e il piano dei campioni (proposal) confonde i confronti",
    "guard": "una classe con meno di min_class_train righe nel train o "
             "min_class_test nell'holdout viene esclusa e dichiarata; con meno di 2 "
             "classi utili la classificazione NON viene eseguita",
}

DISTANCE = {
    "rule": "distanza a pesi uguali su feature di forma, con scale fisiche "
            "dichiarate prima di vedere i risultati; nessun peso ottimizzato dopo",
    "missing": "un task con una qualunque feature di forma mancante e' escluso "
               "dalla classifica (resta nel denominatore del rapporto)",
    "scales": {
        "rise_10_90_s": 0.05,
        "decay_90_10_s": 0.05,
        "width_50_s": 0.05,
        "late_area_fraction": 0.1,
        "occupancy80_first_second": 0.1,
        "time_above50_postpeak_s": 0.5,
        "tail_level_2p5_3": 0.1,
        "reverb_count": 1.0,
        "reverb_max_height": 0.1,
        "relpow_0.5_1Hz": 0.05,
        "relpow_1_2Hz": 0.05,
        "relpow_2_4Hz": 0.05,
        "relpow_4_8Hz": 0.05,
    },
    "ranking": "20 task con distanza minore; i tempi sono mostrati a fianco, mai "
               "presentati come successo congiunto",
}

RESOURCES = {
    "partition": "ulow",
    "cpus": 8,
    "memory": "40G",
    "hours": 24,
    "estimate": "2000 task x 4-5 min di CPU = 133-167 ore di CPU; su 8 worker "
                "single-thread 16.7-20.8 ore di parete, piu il tempo di report",
    "threads_per_worker": 1,
    "note": "se la partizione rifiuta 8 CPU o 24 h, il launcher accetta "
            "--cpus/--hours configurabili senza cambiare il protocollo",
}

THRESHOLDS = {
    "flag_declared_before_run": True,
    "top_gallery": 20,
    "note": "nessuna soglia di successo: le distribuzioni si leggono con il "
            "riferimento sovrapposto e le percentuali empiriche non provano il "
            "supporto congiunto",
}

JOINT = {
    "temporal_threshold": 1.0,
    "shape_distance_threshold": 1.0,
    "rule": "un task e' 'temporalmente compatibile' se TUTTI e 4 gli errori di "
            "screening temporali (scale congelate del contratto) sono < 1.0; e' "
            "'vicino sulla forma' se la distanza a pesi uguali < 1.0; e' "
            "'compatibile congiunto' se valgono entrambe",
    "note": "flag descrittivo dichiarato PRIMA del run: NON e' un criterio di "
            "successo, non prova il supporto congiunto e non autorizza a "
            "dichiarare un miglioramento morfologico generale. I task con feature "
            "mancanti restano nel denominatore delle esclusioni.",
}

RESUME = {
    "fingerprint": ["input del run di riferimento (sha256 per file)",
                    "dizionario dei parametri (sha256 del pickle)",
                    "sha256 del prior e sha256 dei limiti verificati",
                    "copia immutabile del codice (sha256 di ogni file)",
                    "sha256 del protocollo", "sha256 del piano"],
    "lock": "file `.round_mirato.lock` con token del proprietario; un lock di un ALTRO "
            "host non viene toccato (fail closed); un lock dello stesso host e' "
            "recuperabile solo se il pid non e' vivo e solo con --recover-stale-lock; "
            "il rilascio avviene solo dal proprietario del token",
    "stop": "una richiesta di stop precedente viene archiviata e azzerata sotto lock, "
            "e solo dopo che il fingerprint di resume e' stato verificato",
    "disjoint": "la cartella del run non puo' coincidere col run di riferimento ne' "
                "esserne antenata o discendente; il controllo precede ogni scrittura",
    "no_writes": "nessuno stato viene scritto nel run prima di aver acquisito il lock",
}

EXPORT = {
    "order": "prima lo stato finale (run_status.json + job_exit.json), poi l'archivio: "
             "l'archivio condiviso contiene lo stato finale, non quello iniziale",
    "failure": "se l'export fallisce il processo esce NON zero e la diagnostica resta "
               "nel run",
    "diagnostic": "un guasto di preflight/preparazione/feature/rapporto produce "
                  "`round_mirato_diagnostica.tar.gz` con traceback e output parziali",
    "figures": "figure mancanti o problemi di specifica marcano il run come parziale e "
               "il traceback reale finisce nel rapporto",
    "coverage": "se NESSUNA feature obbligatoria e' calcolabile su tutto il dataset il "
                "run non puo' dichiararsi pulito",
}

GROUPS = ("training_with_subpeaks", "training_without_subpeaks",
          "perturbazione_sigma_005", "perturbazione_sigma_010")

GROUP_LABELS = {
    "training_with_subpeaks": "training con sottopicchi",
    "training_without_subpeaks": "training senza sottopicchi",
    "perturbazione_sigma_005": "perturbazioni sigma 0.05",
    "perturbazione_sigma_010": "perturbazioni sigma 0.10",
}


def group_label(record):
    """Raggruppamento condiviso da riassunti, figure e rapporto."""
    group = str(record.get("group"))
    if group == "training":
        return ("training_with_subpeaks" if record.get("stratum") == "with_subpeaks"
                else "training_without_subpeaks")
    if group == "perturbazione":
        return "perturbazione_sigma_%03d" % int(round(float(record.get("sigma")) * 100))
    return group


def as_dict():
    """Rappresentazione JSON del protocollo (tuples -> liste)."""
    return json.loads(json.dumps({
        "protocol": PROTOCOL_NAME,
        "objective": "dataset con tracce per il round mirato: 1000+500 righe di "
                     "training risimulate, 500 perturbazioni, nessun training",
        "new_training": False,
        "six_features": list(SIX_FEATURES),
        "new_features": list(NEW_FEATURE_KEYS),
        "dataset": DATASET,
        "perturbation": PERTURBATION,
        "spectral": SPECTRAL,
        "reverb": REVERB,
        "labels": LABELS,
        "classifier": CLASSIFIER,
        "distance": DISTANCE,
        "resources": RESOURCES,
        "thresholds": THRESHOLDS,
        "joint_check": JOINT,
        "resume": RESUME,
        "export": EXPORT,
        "job2_boundary": "solo documentato: dopo la revisione del supporto "
                         "congiunto, definire un box locale e generare campioni "
                         "validi da quel box, oppure usare un'inferenza sequenziale "
                         "proposal-aware. NON addestrare un NSF ordinario su "
                         "campioni mirati/clippati come se fossero uniformi. Per la "
                         "valutazione futura del posterior servono dati di test "
                         "ORIGINALI nuovi: la selezione di questo job e' "
                         "discovery-only e non lascia un test intatto.",
    }))


def write(path):
    path = Path(path)
    path.write_text(json.dumps(as_dict(), indent=2, ensure_ascii=True,
                               allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / PROTOCOL_FILE
    print(write(target))
