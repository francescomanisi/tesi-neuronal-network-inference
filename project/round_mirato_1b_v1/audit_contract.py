#!/usr/bin/env python3
"""Protocollo CONGELATO del Job 1B: audit delle tracce GIA' SALVATE.

Job 1B non simula e non allena: legge gli artefatti del run mirato del 2-3
ottobre 2026 (tracce di rate compresse, profili QC, JSON per task) e produce un
audit esplorativo. Le definizioni di questo modulo sono dichiarate PRIMA di
guardare i risultati e NON dipendono dai dati osservati:

- riproduzione delle 6 feature ufficiali: errore assoluto, errore relativo con
  denominatore esplicito, flag di originale "vicino a zero" e scostamento diviso
  per la scala di screening CONGELATA del contratto (riusata, non reinventata);
- audit del background con la STESSA funzione per riferimento e candidati:
  pavimento q10, picco q99, escursione q99-q10, frazione di servizio sopra
  pavimento+0.2*escursione, maschera fuori-burst (unione delle finestre
  [-1,+3] s dei picchi rilevati dentro l'intervallo di analisi), statistiche di
  gap e frazione di gap sotto pavimento+0.1*escursione;
- stabilita' a livello di evento con `quality_core.analyze` NON modificato e il
  rilevatore di riverberazione congelato del Job 1 applicato a OGNI epoca
  accettata e al profilo mediano;
- compromessi forma/tempi: distanza di forma e flag del Job 1 mantenuti ESATTI e
  SEPARATI, fronte di Pareto sui valori finiti e rappresentanti deterministici.

Nessuna soglia di successo biologico: le metriche di background sono descrittive
e i rapporti non calibrano le ampiezze native MEA/modello. I risultati del Job 1
restano archiviati e non vengono ritoccati: questo e' un audit aggiuntivo.

`AUDIT_CONTRACT.json` e' l'artefatto verificabile: `test_pacchetto_1b.py`
controlla che il file corrisponda a questo modulo. Un file diverso significa che
il contratto e' stato modificato dopo il congelamento.
"""
import json
from pathlib import Path

import feature_contract as fc
import round_protocol as rp

AUDIT_NAME = "round_mirato_1b"
AUDIT_FILE = "AUDIT_CONTRACT.json"

# Input del run mirato del Job 1 (percorsi HPC di riferimento; l'audit li riceve
# come argomenti e non li scrive mai).
DEFAULT_ROUND_RUN = ("/scratch1/fmanisi/automind_sara_test/round_mirato/"
                     "20261002T154651Z_round_mirato1")
DEFAULT_REFERENCE_RUN = ("/scratch1/fmanisi/automind_sara_test/nsf_ricostruzione/"
                         "nsf_20260930T140310Z_bgtR6o")
DEFAULT_OUTPUT_ROOT = "/scratch1/fmanisi/automind_sara_test/round_mirato_1b"

# --- 1. Riproduzione delle 6 feature ufficiali ------------------------------- #
REPRODUCTION = {
    "features": list(fc.FEATURES_6),
    "temporal_features": list(fc.FEATURES_4),
    "original_source": "plan.json -> tasks[].features_csv (staging usato in Job 1)",
    "observed_source": ("features/<task>.json -> official (risimulazione del Job 1); "
                        "il blocco `reproduction` gia' registrato e' un controllo, "
                        "non la fonte dei numeri"),
    "exact_relative_tolerance": 1e-6,
    "within_relative_tolerance": 0.05,
    "relative_denominator": "|valore originale| (esplicito in ogni riga); null se 0",
    "absolute_error": "osservato - originale (con segno) e suo valore assoluto",
    "contract_scale": ("scostamento diviso per la scala di screening CONGELATA del "
                       "contratto (`feature_contract.FEATURE_SCALE`): rapporto "
                       "logaritmico per 4 feature temporali, larghezza assoluta per "
                       "burst_mean_fr_mean (0.1) e burst_numsubpeaks_mean (1.0)"),
    "near_zero_rule": {
        "burst_interval_mean": 1.0,
        "burst_interval_cv": 0.01,
        "burst_width_mean": 0.01,
        "burst_offset_time_mean": 0.01,
        "burst_mean_fr_mean": 1e-04,
        "burst_numsubpeaks_mean": 0.5,
    },
    "near_zero_meaning": ("originale vicino a zero: |originale| <= soglia dichiarata "
                          "prima dei dati (100x il limite di dominio del contratto per "
                          "le feature a rapporto; 0.5 sottopicchi per il conteggio). "
                          "Un rapporto esploso su un originale vicino a zero NON e' "
                          "una prova di scostamento grande: si leggono anche assoluto "
                          "e scala del contratto."),
    "top_examples": 15,
    "seed_check": ("confronto dei semi del piano (random_seed/batch_seed) con "
                   "task.json e analysis.json e dell'ordine/nomi di theta quando "
                   "disponibili; nessun unpickle e nessuna dipendenza da Brian2"),
    "official_recompute": ("le feature ufficiali NON si possono ricalcolare dalla "
                           "sola traccia di rate: questo audit non inventa un "
                           "surrogato e lo dichiara nel rapporto"),
}

# --- 2. Audit del background / traccia --------------------------------------- #
BACKGROUND = {
    "window_s": [5.1, 200.0],
    "floor_quantile": 0.10,
    "peak_quantile": 0.99,
    "excursion": "q99 - q10 (deve essere finito e > 0, altrimenti null + motivo)",
    "duty_ratio": 0.2,
    "duty_threshold": "pavimento + 0.2 * escursione",
    "duty_definition": ("frazione dei campioni nella finestra 5.1-200.0 s sopra la "
                        "soglia di servizio (rapporto, non probabilita')"),
    "burst_mask": ("unione delle finestre [-1, +3] s dei picchi rilevati che cadono "
                   "INTERAMENTE dentro l'intervallo di analisi; l'analisi usa "
                   "l'intervallo dei campioni validi della traccia"),
    "burst_mask_window_s": [-1.0, 3.0],
    "min_gap_s": 5.0,
    "gap_ratio_low": 0.1,
    "gap_threshold": "pavimento + 0.1 * escursione",
    "gap_metrics": ["durata mascherata (s)", "durata di gap (s)",
                    "copertura di gap (durata gap / durata finestra)",
                    "mediana e q90 del gap divisi per il picco globale",
                    "mediana e q90 del gap divisi per l'escursione (opzionale)",
                    "frazione del gap sotto pavimento + 0.1 * escursione"],
    "invalid": ("gap < 5 s od escursione non valida: le metriche di gap sono null "
                "con motivo esplicito, MAI zero inventato"),
    "caveat": ("la maschera fuori-burst dipende dal rilevatore di picchi del Job 1 e "
               "i rapporti NON calibrano le ampiezze native MEA/modello: sono metriche "
               "complementari descrittive, senza soglia biologica post-hoc"),
}

# --- 3. Stabilita' a livello di evento --------------------------------------- #
EVENT = {
    "pipeline": "quality_core.analyze NON modificato (stessa funzione del Job 1)",
    "min_accepted_epochs": 3,
    "aggregate_state": ("qc_comparable se >= 3 epoche accettate, altrimenti "
                        "qc_insufficient_epochs con n esplicito (nessun aggregato "
                        "inventato)"),
    "per_event": ("rilevatore di riverberazione CONGELATO del Job 1 applicato a OGNI "
                  "epoca accettata e al profilo mediano"),
    "reverb": dict(rp.REVERB),
    "counts": "distribuzione dei conteggi e frazione con 0/1/2/3+ picchi",
    "timing": ("mediana e IQR di posizioni e spaziature dei picchi accettati, con il "
               "numero di supporto n (mai zero per un dato mancante)"),
    "event_rmse": ("RMSE di ogni epoca accettata (profilo normalizzato ricalcolato) "
                   "contro la mediana normalizzata del riferimento"),
    "variability": ("late_area_fraction e decay_90_10_s per epoca accettata: mediana "
                    "e IQR con n"),
    "profiles": ("i profili sono ricalcolati con `quality_core` e i valori "
                 "positivi/negativi sono CONSERVATI: nessun clipping degli artefatti "
                 "negativi"),
    "stored_vs_computed": ("un profilo salvato in precedenza e' solo un controllo di "
                           "coerenza; per le figure si usano i profili ricalcolati "
                           "(corregge il disallineamento vecchio salvato/calcolato)"),
}

# --- 4. Compromessi forma / tempi -------------------------------------------- #
JOINT = {
    "shape_distance": ("distanza di forma del Job 1 mantenuta ESATTA (shape_ranking.csv "
                       "quando presente, altrimenti ricalcolo con le scale congelate "
                       "di round_protocol.DISTANCE)"),
    "temporal_max": ("massimo dei 4 errori di screening temporali del Job 1 "
                     "(round_protocol/fc.FEATURES_4), non ricalcolato con altre scale"),
    "flags": dict(rp.JOINT),
    "pareto": ("fronte di Pareto sui valori FINITI di (distanza di forma, errore "
               "temporale massimo): un task e' dominato se un altro ha entrambi i "
               "valori <= e almeno uno strettamente <; i pari merito restano sul "
               "fronte (nessun pareggio scartato in silenzio)"),
    "denominators": ("ogni conteggio riporta il denominatore (totale, valutabili, "
                     "esclusi con motivo)"),
    "representatives": {
        "old_top": 5,
        "best_perturbation": 1,
        "temporally_compatible": 3,
        "pareto": 10,
        "cap": 25,
        "dedupe": "per task, nell'ordine dichiarato",
    },
    "background_axis": ("la discrepanza di background rispetto al riferimento e' un "
                        "asse/colore SEPARATO nella figura dei compromessi, non una "
                        "nuova soglia di successo"),
    "caveat": ("il primo in classifica NON e' il miglior circuito biologico: le scale "
               "sono descrittive e la classifica di forma e' quella del Job 1"),
}

# --- Risorse e workflow ------------------------------------------------------ #
RESOURCES = {
    "partition": "ulow",
    "cpus": 2,
    "memory": "16G",
    "hours": 2,
    "soft_deadline_minutes": 90,
    "threads": ("BLAS/OpenMP a 1 thread: l'audit e' single-streaming per task, la "
                "concessione di 2 h NON e' una promessa di durata"),
    "estimate": ("lettura streaming di <= 2000 tracce (~0.5-2 MB ciascuna) piu' hash "
                 "SHA256 del manifest: minuti, non ore; la deadline morbida di 90 min "
                 "lascia il tempo per riassunto, figure e archivio"),
    "no_work_on_login": ("sul nodo di login solo controlli in lettura, integrita' del "
                         "pacchetto (SHA256/LF), esistenza dei file e import di tutti "
                         "i moduli; nessun carico NumPy sui dati"),
}

GUARDS = {
    "input_read_only": ("il run del Job 1 e il run di riferimento sono di sola "
                        "lettura: nessuna scrittura, nessuna glob ricorsiva di output "
                        "dentro gli input"),
    "output_disjoint": ("la cartella di output non puo' coincidere con input o "
                        "riferimento ne' esserne antenata o discendente: il controllo "
                        "precede ogni scrittura"),
    "trace_hashes": ("le tracce elencate in manifest_paths.json vengono verificate "
                     "(sha256, byte); file mancanti/corrotti/cambiati sono registrati "
                     "esplicitamente e il run NON si dichiara pulito se manca qualcosa"),
    "per_task": ("un fallimento per task non ferma gli altri: ogni task porta stato e "
                 "motivo, e il run resta parziale con motivo"),
    "json_null": ("JSON con allow_nan=False e registro `non_finite_fields`: un valore "
                  "non finito diventa null, mai zero"),
    "durability": ("lo stato finale (audit_status.json + job_exit.json) viene scritto "
                   "PRIMA dell'archivio condiviso, che quindi contiene l'esito reale"),
    "diagnostic": ("un guasto in preflight/analisi/rapporto produce "
                   "`round_mirato_1b_diagnostica.tar.gz` con traceback e output "
                   "parziali, se Python e' disponibile"),
    "language": ("il rapporto dichiara se gli input analizzati sono il run HPC reale o "
                 "una fixture sintetica; le prove sintetiche NON sono presentate come "
                 "misure reali"),
    "no_orchestration": "nessun sub-agente, nessuna skill di orchestrazione, nessun SSH",
}

EXPORT = {
    "order": ("prima lo stato finale (audit_status.json + job_exit.json), poi "
              "l'archivio: l'archivio contiene l'esito reale, non quello iniziale"),
    "name": "report_1b_da_condividere.tar.gz",
    "path": "l'archivio sta nella cartella del run e il launcher ne stampa il percorso",
    "launch_command": ("una sola riga bash -c: estrazione con mktemp + `python -m "
                       "zipfile`, poi `bash avvia_audit_1b.sh`"),
    "immutable_code": ("il pacchetto viene copiato nel run e verificato (SHA256SUMS); "
                       "le tracce originali non vengono toccate"),
    "final_zip": "LF + SHA256SUMS verificati anche dentro lo ZIP di consegna",
}

THRESHOLDS = {
    "declared_before_run": True,
    "note": ("NESSUNA soglia di successo: la riproduzione usa le tolleranze gia' "
             "congelate del Job 1, il background e' descrittivo senza soglia "
             "biologica, il fronte di Pareto non introduce un nuovo criterio di "
             "compatibilita'. I risultati negativi del Job 1 restano tali."),
}


def as_dict():
    """Rappresentazione JSON del contratto (tuple -> liste)."""
    return json.loads(json.dumps({
        "audit": AUDIT_NAME,
        "objective": ("audit delle tracce salvate dal Job 1: riproduzione delle 6 "
                      "feature, background fuori-burst, stabilita' per evento e "
                      "compromessi forma/tempi; nessun training e nessuna "
                      "simulazione"),
        "new_training": False,
        "new_simulations": False,
        "inputs": {
            "round_run": DEFAULT_ROUND_RUN,
            "reference_run": DEFAULT_REFERENCE_RUN,
            "output_root": DEFAULT_OUTPUT_ROOT,
            "note": ("i percorsi sono i default HPC; il run mirato e il riferimento "
                     "sono di sola lettura"),
        },
        "reproduction": REPRODUCTION,
        "background": BACKGROUND,
        "event_stability": EVENT,
        "joint": JOINT,
        "resources": RESOURCES,
        "guards": GUARDS,
        "export": EXPORT,
        "thresholds": THRESHOLDS,
        "prior_results": {
            "policy": ("i conteggi del Job 1 (1747 analyzed, 98 insufficient_bursts, "
                       "135 early_stopped, 20 features_out_of_domain; 1467 feature "
                       "complete; 1445 valutabili congiunti; 3 temporali, 0 "
                       "congiunti) si DERIVANO dall'archivio, non dalla memoria, e "
                       "non vengono sovrascritti ne' ritoccati per far dichiarare "
                       "successo"),
            "archived_verified": ("outputs/round_mirato_review_20261003/ e "
                                  "COMMENTO_VERIFICATO.md restano il riferimento "
                                  "verificato del Job 1"),
        },
    }))


def write(path):
    path = Path(path)
    path.write_text(json.dumps(as_dict(), indent=2, ensure_ascii=True,
                               allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / AUDIT_FILE
    print(write(target))
