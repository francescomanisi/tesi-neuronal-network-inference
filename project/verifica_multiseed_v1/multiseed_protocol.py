#!/usr/bin/env python3
"""Protocollo CONGELATO della verifica multi-seme (nessun training, nessuna nuova theta).

Questa prova non cerca nuovi parametri e non allena nulla: prende 3 vettori theta
GIA' esistenti dal piano del round mirato e verifica se, cambiando SOLO la coppia
di semi casuali, il comportamento resta stabile. Le definizioni scientifiche
(6 feature ufficiali, 4 errori temporali, distanza di forma, rilevatore di
riverberazione, QC morfologico) NON vengono ridefinite qui: sono importate dai
contratti congelati `round_protocol` (Job 1) e `audit_contract` (Job 1B) e i loro
digest sono registrati in `as_dict()`.

Il disegno:

- 3 configurazioni scelte per ID ESATTO (nessuna sostituzione se mancano);
- per ogni configurazione 10 COPPIE di semi NUOVE e deterministiche (la stessa
  lista di coppie per tutte e 3 le configurazioni: disegno appaiato) piu' 1
  replay che riusa esattamente `random_seed`/`batch_seed` originali;
- 3 x (10 + 1) = 33 task; i replay sono etichettati e ESCLUSI dai riassunti sui
  10 semi; nessuna collisione con le coppie/ID originali delle configurazioni
  scelte; solo la coppia di semi varia, theta/durata/configurazione invariati.

`PROTOCOL_MULTISEED.json` e' l'artefatto verificabile: il test del pacchetto
controlla che il file corrisponda a questo modulo. Un file diverso significa che
il protocollo e' stato modificato dopo il congelamento.
"""
import hashlib
import json
from pathlib import Path

import audit_contract as ac
import feature_contract as fc
import round_protocol as rp

PROTOCOL_NAME = "verifica_multiseed_1"
PROTOCOL_FILE = "PROTOCOL_MULTISEED.json"

# Configurazioni: selezionate per ID ESATTO dal piano del round mirato. La
# motivazione e' quella approvata; nessuna e' sostituibile.
CONFIGURATIONS = (
    {
        "task": "pert_c05_s005_0013",
        "role": "candidate_best_perturbation",
        "reason": ("migliore perturbazione per la classifica di forma precedente, "
                   "background forte; candidata."),
    },
    {
        "task": "pert_c06_s010_0018",
        "role": "candidate_pareto_compromise",
        "reason": ("compromesso di Pareto con background piu' quieto; candidata."),
    },
    {
        "task": "tr_row0887497",
        "role": "temporal_control",
        "reason": ("configurazione di controllo temporale (temporal_max piu' basso "
                   "fra i controlli di Pareto precedenti, 0.3231)."),
    },
)

SELECTION = {
    "source": "plan.json del round mirato (Job 1); task[] per ID esatto",
    "rule": ("selezione per ID ESATTO, nessuna sostituzione; verifica di esistenza "
             "univoca, 28 nomi/ordine di theta uguali al contratto, theta uguale "
             "alla sorgente e provenance di settings; semi presi dai metadati reali "
             "del piano, mai scritti a mano"),
    "theta_names_source": "feature_contract.THETA_NAMES (28 nomi, ordine del prior)",
    "frozen_definitions": {
        "round_protocol": "six_features/FEATURES_4/SPECTRAL/REVERB/DISTANCE/JOINT",
        "audit_contract": "BACKGROUND (gap/duty) ed EVENT (RMSE per evento, "
                          "riverberazioni per epoca)",
    },
    "prior": "bounds e hash del prior verificati come nel Job 1 (prior_guard); "
             "nessun limite dedotto dai campioni",
    "no_substitution": True,
}

SEED_DESIGN = {
    "generator_seed": 20261005,
    "n_new_pairs": 10,
    "replay_per_configuration": 1,
    "total_tasks": 33,
    "range": [1, 2 ** 31 - 1],
    "paired": "la stessa lista di 10 coppie di semi e' usata per tutte le "
              "configurazioni (disegno appaiato)",
    "replay": "1 task per configurazione con random_seed/batch_seed ESATTAMENTE "
              "quelli originali del piano; etichettato `replay` ed escluso dai "
              "riassunti sui 10 semi",
    "collision_rule": "una coppia nuova non puo' coincidere con una coppia "
                      "originale delle configurazioni scelte, ne' con un'altra "
                      "coppia nuova, ne' con un ID gia' usato",
    "propagation": "entrambi i semi sono scritti in params_settings del task "
                   "(random_seed e batch_seed) e verificati in task.json",
    "variation": "SOLO la coppia di semi varia: theta, durata 200.1 s, "
                 "simulatore e configurazione di analisi restano quelli originali",
    "interpretation": "test di robustezza a vettore di parametri FISSO, NON di "
                      "connettivita' identica al variare dei semi di rete",
}

ANALYSIS = {
    "official_features": list(rp.SIX_FEATURES),
    "temporal_features": list(fc.FEATURES_4),
    "temporal_threshold": rp.JOINT["temporal_threshold"],
    "shape_distance_threshold": rp.JOINT["shape_distance_threshold"],
    "reverb": "definizione congelata del Job 1 (round_protocol.REVERB)",
    "background": "definizione congelata del Job 1B (audit_contract.BACKGROUND)",
    "event": "definizione congelata del Job 1B (audit_contract.EVENT)",
    "denominators": ("ogni conteggio riporta il denominatore: attempted, completed, "
                     "early, failed, QC usable; nessuna esclusione favorevole"),
    "reference_role": ("il riferimento e' descrittivo, NON una decima realizzazione "
                       "indipendente: nessuna pseudo-replicazione fra semi"),
    "significance": ("con 10 semi NON si dichiara significativita' statistica; "
                     "mediana/IQR con n finito, nessuno zero inventato"),
    "replay_comparison": ("confronto descrittivo replay vs originale dove "
                          "disponibile; nessuna promessa di uguaglianza bit a bit"),
}

RESOURCES = {
    "partition": "ulow",
    "cpus": 4,
    "memory": "24G",
    "hours": 6,
    "soft_budget_hours": 5,
    "threads_per_worker": 1,
    "blas_threads": 1,
    "per_task_timeout_s": 3000.0,
    "estimate": ("33 task; dal round precedente ~4-5 min di CPU per simulazione da "
                 "200 s, quindi ~2.2-2.8 ore di CPU, ben dentro 4 worker per 5 h "
                 "morbide; il timeout per task (3000 s) e' l'allowance documentata "
                 "del pool del Job 1 e NON cambia la fisica del simulatore"),
    "no_work_on_login": ("sul nodo di login solo controlli in lettura: integrita' "
                         "del pacchetto (SHA256/LF), dry-plan sul piano reale e "
                         "import dei moduli; nessun carico NumPy sui dati"),
    "out_root_default": "/scratch1/fmanisi/automind_sara_test/verifica_multiseed",
}

GUARDS = {
    "input_read_only": "piano, run di riferimento e run di audit sono di sola lettura",
    "output_disjoint": ("la cartella di output non puo' coincidere con gli input ne' "
                        "esserne antenata o discendente: il controllo precede ogni "
                        "scrittura (assert_run_disjoint)"),
    "immutable_code": "copia del codice nel run verificata con SHA256SUMS + LF",
    "resume": ("fingerprint di input/parametri/prior/codice/protocollo/piano; i task "
               "con esito definitivo NON vengono rieseguiti; un tentativo incompleto "
               "non sovrascrive un risultato finito"),
    "signals": ("USR1/TERM/INT diventano richieste di stop durabili; lo stato "
                "incompleto non puo' uscire con 0"),
    "no_all_trace_retention": ("v1 andava OOM trattenendo le tracce complete di "
                               "2000 task: qui le metriche si calcolano in streaming "
                               "e gli array di traccia restano in memoria solo per le "
                               "viste per-seme dichiarate; le figure Matplotlib "
                               "vengono chiuse"),
    "json_null": "JSON con allow_nan=False; un non finito diventa null con registro",
    "language": ("il rapporto dichiara se gli input sono il run HPC reale o una "
                 "fixture sintetica; le prove sintetiche NON sono misure reali"),
}

EXPORT = {
    "order": ("prima lo stato finale (run_status.json + job_exit.json), poi "
              "l'archivio condiviso: l'archivio contiene l'esito reale"),
    "name": "report_multiseed_da_condividere.tar.gz",
    "failure": "se l'export fallisce il processo esce NON zero e la diagnostica resta",
    "diagnostic": "un guasto produce report_multiseed_diagnostica.tar.gz",
    "raw_traces": ("le tracce di rate compresse dei 33 task restano sul run HPC; "
                   "manifest_paths.json elenca percorso, byte e sha256 per il "
                   "recupero mirato"),
}

THRESHOLDS = {
    "declared_before_run": True,
    "note": ("NESSUNA soglia di successo nuova: si riusano le soglie congelate del "
             "Job 1 (temporale < 1.0, distanza di forma < 1.0). I numeri si leggono "
             "con il riferimento sovrapposto e con 10 semi NON si prova la "
             "significativita' statistica."),
}


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def frozen_definition_digests():
    """Digest dei contratti scientifici riusati (prova di non ridefinizione)."""
    return {
        "round_protocol": _digest(json.dumps(rp.as_dict(), sort_keys=True,
                                             ensure_ascii=True)),
        "audit_contract": _digest(json.dumps(ac.as_dict(), sort_keys=True,
                                             ensure_ascii=True)),
    }


def as_dict():
    payload = {
        "protocol": PROTOCOL_NAME,
        "objective": ("robustezza a vettore di parametri FISSO: 3 configurazioni "
                      "esistenti x (10 coppie di semi nuove appaiate + 1 replay), "
                      "33 task, nessun training e nessuna nuova theta"),
        "new_training": False,
        "new_posterior": False,
        "new_theta_search": False,
        "new_simulations": True,
        "n_tasks": 33,
        "reused_definitions": frozen_definition_digests(),
        "configurations": [dict(item) for item in CONFIGURATIONS],
        "selection": SELECTION,
        "seed_design": SEED_DESIGN,
        "analysis": ANALYSIS,
        "resources": RESOURCES,
        "guards": GUARDS,
        "export": EXPORT,
        "thresholds": THRESHOLDS,
        "six_features": list(rp.SIX_FEATURES),
        "new_feature_keys": list(rp.NEW_FEATURE_KEYS),
        "spectral": {"bands_hz": [list(item) for item in rp.SPECTRAL["bands_hz"]],
                     "denominator_hz": list(rp.SPECTRAL["denominator_hz"]),
                     "window": rp.SPECTRAL["window"],
                     "segment_s": rp.SPECTRAL["segment_s"],
                     "overlap_fraction": rp.SPECTRAL["overlap_fraction"],
                     "detrend": rp.SPECTRAL["detrend"],
                     "sampling_hz": rp.SPECTRAL["sampling_hz"]},
        "reverb": dict(rp.REVERB),
        "distance": {"scales": dict(rp.DISTANCE["scales"]), "rule": rp.DISTANCE["rule"]},
        "joint_check": dict(rp.JOINT),
    }
    return json.loads(json.dumps(payload, ensure_ascii=True, allow_nan=False))


def write(path):
    path = Path(path)
    path.write_text(json.dumps(as_dict(), indent=2, ensure_ascii=True,
                               allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    import sys
    target = (Path(sys.argv[1]) if len(sys.argv) > 1
              else Path(__file__).parent / PROTOCOL_FILE)
    print(write(target))
