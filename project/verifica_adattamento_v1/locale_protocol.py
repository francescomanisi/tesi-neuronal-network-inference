#!/usr/bin/env python3
"""Protocollo CONGELATO della verifica dell'adattamento attorno alla theta 0018.

Nasce dal round locale OAT (`round_locale_0018_1`, job 144293): con passi del
2,5% gli effetti sulla forma erano dello stesso ordine del rumore fra semi, ma
`Epop.b +` migliorava insieme forma e tempi. Qui si verifica quella direzione con
una curva DOSE-RISPOSTA dichiarata prima del run (passi crescenti su b, tau_w,
loro combinazioni, `a` OLTRE il limite del prior, v_reset e Ipop.Q_gi), tutte le
configurazioni su 7 semi appaiati, poi una replica su 7 semi nuovi delle 3 migliori
per FORMA. Questa prova NON allena nulla e NON campiona un posterior.

Il resto di questa docstring descrive il disegno ereditato dal round locale; le
differenze sono in OAT["configs"], SCREEN_DESIGN, VALIDATION_DESIGN e SELECTION.
Le definizioni scientifiche (6 feature ufficiali, 4 errori temporali, distanza di
forma, rilevatore di riverberazione, QC morfologico, background/gap, stabilita'
per evento) NON vengono ridefinite qui: sono importate dai contratti congelati
`round_protocol` (Job 1), `audit_contract` (Job 1B) e `feature_contract`, e i
loro digest sono registrati in `as_dict()`.

Disegno:

- centro = theta 0018 ESATTA dal piano (ID `pert_c06_s010_0018`);
- 2 perturbazioni per ognuna delle 28 dimensioni: +/- 0.025 della LARGHEZZA
  ORIGINALE del prior di quella dimensione, nello spazio unitario
  u = (theta - low) / (high - low); la theta perturbata viene limitata ai bounds
  e il passo REALE e' registrato (clamp esplicito);
- varianti con passo reale nullo o theta duplicata sono OMESSE con motivo
  dichiarato; nessun riempimento, nessuna sostituzione;
- screening: tutte le configurazioni x 3 coppie di semi NUOVE appaiate
  (generatore 20261006, disgiunte da ogni coppia precedente); <= 171 task;
- selezione: fronte di Pareto non dominato sui 5 assi (T, S, L, G, D), rank per
  massimo, poi somma, poi ID; fino a 3 candidati, nessun ripiego dai dominati;
  il file `selection.json` e' IMMUTABILE e scritto PRIMA della validazione;
- validazione: fino a 3 candidati selezionati PIU' il centro x 7 coppie di semi
  NUOVE appaiate (generatore 20261007, disgiunte dallo screening e da ogni
  coppia precedente); <= 28 task; <= 199 task in totale.

`PROTOCOL_LOCALE.json` e' l'artefatto verificabile: il test del pacchetto
controlla che il file corrisponda a questo modulo.
"""
import hashlib
import json
from pathlib import Path

import audit_contract as ac
import feature_contract as fc
import round_protocol as rp

PROTOCOL_NAME = "verifica_adattamento_0018_1"
PROTOCOL_FILE = "PROTOCOL_LOCALE.json"

# Il centro e' selezionato per ID ESATTO dal piano del round mirato.
CENTER = {
    "task": "pert_c06_s010_0018",
    "role": "center_0018",
    "reason": ("theta 0018 del round mirato (compromesso di Pareto con background "
               "piu' quieto): centro della sensitivity locale one-at-a-time."),
}

# Configurazioni DOSE-RISPOSTA dichiarate prima del run. Ogni passo e' una frazione
# della LARGHEZZA ORIGINALE del prior della dimensione (stessa unita' del round
# locale, dove il passo era 0.025). Indici 1-based come in fc.THETA_NAMES.
# `outside_prior` = True SOLO dove il valore esce dichiaratamente dal prior.
DOSE_CONFIGS = [
    {"config_id": "dose_b_p05", "family": "b", "label": "b +5%",
     "steps": [[18, 0.05]], "outside_prior": False},
    {"config_id": "dose_b_p10", "family": "b", "label": "b +10%",
     "steps": [[18, 0.10]], "outside_prior": False},
    {"config_id": "dose_b_p20", "family": "b", "label": "b +20%",
     "steps": [[18, 0.20]], "outside_prior": False},
    {"config_id": "dose_b_p40", "family": "b", "label": "b +40%",
     "steps": [[18, 0.40]], "outside_prior": False},
    {"config_id": "dose_b_p60", "family": "b", "label": "b +60%",
     "steps": [[18, 0.60]], "outside_prior": False},
    {"config_id": "dose_tw_p10", "family": "tau_w", "label": "tau_w +10%",
     "steps": [[19, 0.10]], "outside_prior": False},
    {"config_id": "dose_tw_p25", "family": "tau_w", "label": "tau_w +25%",
     "steps": [[19, 0.25]], "outside_prior": False},
    {"config_id": "dose_b20_tw10", "family": "b+tau_w", "label": "b +20%, tau_w +10%",
     "steps": [[18, 0.20], [19, 0.10]], "outside_prior": False},
    {"config_id": "dose_b40_tw25", "family": "b+tau_w", "label": "b +40%, tau_w +25%",
     "steps": [[18, 0.40], [19, 0.25]], "outside_prior": False},
    {"config_id": "dose_a_p12", "family": "a (oltre il prior)",
     "label": "a +12,5% (oltre il prior)", "steps": [[17, 0.125]],
     "outside_prior": True},
    {"config_id": "dose_a_p25", "family": "a (oltre il prior)",
     "label": "a +25% (oltre il prior)", "steps": [[17, 0.25]], "outside_prior": True},
    {"config_id": "dose_vreset_p10", "family": "v_reset", "label": "v_reset +10%",
     "steps": [[14, 0.10]], "outside_prior": False},
    {"config_id": "dose_vreset_p20", "family": "v_reset", "label": "v_reset +20%",
     "steps": [[14, 0.20]], "outside_prior": False},
    {"config_id": "dose_iqgi_p10", "family": "Ipop.Q_gi", "label": "Ipop.Q_gi +10%",
     "steps": [[27, 0.10]], "outside_prior": False},
    {"config_id": "dose_iqgi_p20", "family": "Ipop.Q_gi", "label": "Ipop.Q_gi +20%",
     "steps": [[27, 0.20]], "outside_prior": False},
]

OAT = {
    "design": "dose_response",
    "configs": DOSE_CONFIGS,
    "step_unit": "frazione della larghezza ORIGINALE del prior per dimensione",
    "space": "box unitario del prior verificato: u = (theta - low) / (high - low)",
    "dimensions": 28,
    "expected_configs": 1 + len(DOSE_CONFIGS),
    "max_configs": 1 + len(DOSE_CONFIGS),
    "rationale": ("round locale 0018: Epop.b +2,5% migliorava forma (dS -0,57) e "
                  "tempi (dT -0,74) in screening ma non e' stato validato; tau_w, "
                  "v_reset e Ipop.Q_gi erano le altre direzioni favorevoli alla forma. "
                  "`a` (adattamento sotto soglia) e' GIA' al limite superiore del prior "
                  "in 0018: si prova oltre il limite, dichiarandolo"),
    "clamp": ("NESSUN clamp: un passo dichiarato dentro il prior che ne uscisse e' un "
              "errore del piano; i passi oltre il prior sono ammessi SOLO dove "
              "`outside_prior` e' True e sono marcati in ogni output"),
    "omit_rule": ("una configurazione con theta identica a un'altra o al centro e' "
                  "OMESSA con motivo esplicito: nessun riempimento e nessuna "
                  "sostituzione"),
    "integer_constraint": ("il prior dichiara TUTTE le 28 marginali come Uniform a "
                           "supporto finito: nessun vincolo intero/categorico e' "
                           "dichiarato, quindi non viene applicata alcuna coercizione "
                           "nuova. La conversione canonica (data_utils.fill_params_dict) "
                           "resta l'unica usata, come nei round precedenti"),
    "metrics": "effetto misurato sugli assi T, S, L, G, D per dose",
    "nature": ("curva dose-risposta su poche direzioni dichiarate: NON e' una ricerca "
               "globale, non e' un campione da un posterior; le due combinazioni "
               "b+tau_w sono l'unica prova di interazione"),
}

# I 7 semi della fase A sono ESATTAMENTE quelli della validazione del round locale
# (generatore 20261007): il centro diventa un replay di quel run (controllo di
# riproducibilita') e ogni dose e' confrontabile con i dati gia' esistenti.
EXPECTED_SCREEN_PAIRS = [
    [1588763851, 427182710], [1562524087, 2092349115], [918007281, 1080243662],
    [1164828121, 1951966482], [397540482, 708476473], [1434733224, 921258473],
    [1229804317, 579116834]]

SCREEN_DESIGN = {
    "generator_seed": 20261007,
    "n_pairs": 7,
    "expected_pairs": EXPECTED_SCREEN_PAIRS,
    "max_tasks": 7 * (1 + len(DOSE_CONFIGS)),
    "range": [1, 2 ** 31 - 1],
    "paired": ("la stessa lista di 7 coppie di semi e' usata per TUTTE le "
               "configurazioni (disegno appaiato); sono le coppie di validazione del "
               "round locale, verificate contro `expected_pairs` prima di simulare"),
    "disjoint": ("nessuna coppia nuova puo' coincidere con una coppia del piano "
                 "sorgente, con una coppia del run multi-seme precedente, con "
                 "un'altra coppia nuova o con un ID gia' usato"),
    "propagation": ("entrambi i semi sono scritti in params_settings del task "
                    "(random_seed e batch_seed) e verificati nel params_input.pickle "
                    "consumato dal worker"),
    "variation": ("SOLO theta cambia fra le configurazioni (una dimensione alla "
                  "volta): durata 200.1 s, simulatore e configurazione di analisi "
                  "restano quelli originali"),
}

VALIDATION_DESIGN = {
    "generator_seed": 20261008,
    "n_pairs": 7,
    "max_tasks": 28,
    "range": [1, 2 ** 31 - 1],
    "paired": ("la stessa lista di 7 coppie di semi e' usata per il centro e per "
               "ogni candidato selezionato (disegno appaiato): il confronto e' "
               "per-seme contro il centro sugli stessi semi"),
    "disjoint": ("nessuna coppia di validazione puo' coincidere con una coppia dello "
                 "screening, con una coppia del piano sorgente, con una coppia del run "
                 "multi-seme precedente o con un'altra coppia"),
    "selection_immutable": ("la selezione e' congelata in `selection.json` PRIMA che "
                            "parta la validazione; un resume che trovasse un file "
                            "alterato viene RIFIUTATO e il run non viene toccato"),
    "skip_if_no_candidates": ("se nessun candidato supera l'idoneita' di screening la "
                              "fase B e' SALTATA con motivo esplicito: non si eseguono "
                              "7 task del solo centro senza un confronto"),
    "primary_comparison": ("il confronto finale e' solo sui 7 semi di validazione, "
                           "per-asse e appaiato contro il centro; le metriche dello "
                           "screening NON vengono raggruppate con la validazione"),
    "significance": ("con 7 coppie appaiate NON si dichiara significativita' "
                     "statistica: si riportano mediana/IQR delle differenze e n"),
}

SELECTION = {
    "axes": ["T", "S", "L", "G", "D"],
    "exclude_center": True,
    "eligibility": {
        "all_planned_screening_runs_analyzed": True,
        "min_accepted_epochs_per_run": 3,
        "required_finite": ["temporal_max", "shape_distance", "late_area_fraction",
                            "gap_median_over_peak", "duty_fraction"],
    },
    "components": {
        "T": "temporal_max (definizione congelata del Job 1, errore temporale massimo)",
        "S": "shape_distance (definizione congelata del Job 1, distanza a pesi uguali)",
        "L": "abs(late_area_fraction - riferimento) / 0.1",
        "G": "abs(gap_median_over_peak - riferimento) / 0.05",
        "D": "abs(duty_fraction - riferimento) / 0.05",
    },
    "config_axes": "mediana su tutte le 7 repliche della fase A pianificate",
    "pareto": ("fronte non dominato sui 5 assi (T, S, L, G, D); un candidato domina "
               "un altro se e' <= su TUTTI gli assi e < su almeno uno"),
    "rank": ("distanza di forma S, poi massimo degli assi, poi somma, poi ID: la "
             "FORMA e' l'obiettivo, tempi e fondo entrano come vincolo del fronte "
             "(lezione del round locale, dove il rank per massimo aveva diluito S)"),
    "max_selected": 3,
    "no_fill": "nessun candidato dominato viene aggiunto per riempire i posti",
    "labels": ("T e S sono gli assi congelati del Job 1; L, G e D sono SCALE "
               "ESPLORATIVE dichiarate QUI, prima di vedere i dati. Le etichette "
               "vecchie (T<1, S<1) restano separate e non cambiano significato"),
    "immutability": ("`selection.json` scritto una sola volta prima della validazione, "
                     "con hash del contenuto; un resume lo ricalcola dai record di "
                     "screening e RIFIUTA qualunque divergenza"),
    "divergence_policy": (
        "una selezione congelata COERENTE con se stessa (campo sha256 = hash del "
        "contenuto) non viene MAI riscritta: se i record di screening non la "
        "riproducono piu' (es. una traccia e' andata persa dopo la selezione) la "
        "selezione APPROVATA viene riusata, la divergenza e' registrata in "
        "`selection_divergence.json` e il run resta `partial_for_review`. Un file "
        "invece INCOERENTE o illeggibile fa fallire il resume con `SelectionError` e "
        "non viene toccato."),
}

ANALYSIS = {
    "official_features": list(rp.SIX_FEATURES),
    "temporal_features": list(fc.FEATURES_4),
    "temporal_threshold": rp.JOINT["temporal_threshold"],
    "shape_distance_threshold": rp.JOINT["shape_distance_threshold"],
    "reverb": "definizione congelata del Job 1 (round_protocol.REVERB)",
    "background": "definizione congelata del Job 1B (audit_contract.BACKGROUND)",
    "event": "definizione congelata del Job 1B (audit_contract.EVENT)",
    "denominators": ("ogni conteggio riporta il denominatore per stadio e per asse; "
                     "nessuna esclusione favorevole, un dato mancante resta null con "
                     "motivo e mai zero"),
    "reference_role": ("il riferimento del piano e' il confronto descrittivo, NON una "
                       "realizzazione indipendente"),
    "arm_labels": {"screen": "screening", "valid": "validazione"},
    "retry_policy": {
        "definitive": ["analyzed", "insufficient_bursts", "early_stopped",
                       "missing_features", "features_out_of_domain"],
        "retryable": ["timeout", "not_run_deadline", "simulation_error",
                      "simulator_empty_return", "duration_mismatch",
                      "duration_contract_mismatch", "interrupted"],
        "max_attempts_total": 2,
        "attempts_counter": ("gli AVVII REALI sono contati in "
                             "`attempts/<task>/starts.json`; `not_run_deadline` non "
                             "conta e un archivio senza un nuovo lancio non consuma "
                             "un tentativo"),
        "note": ("gli stati definitivi non vengono MAI rieseguiti; un tentativo "
                 "incompleto/fallito tecnicamente viene ritentato fino a "
                 "`max_attempts_total` AVVII reali, archiviando prima i file del "
                 "tentativo precedente sotto `attempts/`; nessun risultato finito "
                 "viene sovrascritto. Un task la cui PREPARAZIONE fallisce non "
                 "viene mai inviato al simulatore e resta non terminale."),
    },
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
    "estimate": ("fino a 140 task (112 della fase A + 28 della replica); il round "
                 "locale ha fatto 187 task in 2 h 30 min con 4 worker, quindi circa "
                 "2 h; il timeout per task (3000 s) e' l'allowance documentata del pool "
                 "del Job 1 e NON cambia la fisica del simulatore"),
    "no_work_on_login": ("sul nodo di login solo controlli in lettura: integrita' del "
                         "pacchetto (SHA256/LF), dry-plan sul piano reale e import dei "
                         "moduli; nessun carico NumPy sui dati"),
    "out_root_default": "/scratch1/fmanisi/automind_sara_test/verifica_adattamento",
}

GUARDS = {
    "input_read_only": ("piano, run di riferimento, run multi-seme e run di audit sono "
                        "di sola lettura"),
    "output_disjoint": ("la cartella di output non puo' coincidere con gli input ne' "
                        "esserne antenata o discendente: il controllo precede ogni "
                        "scrittura (assert_run_disjoint) e copre anche i run "
                        "multi-seme/audit"),
    "immutable_code": ("copia del codice nel run verificata con SHA256SUMS + "
                       "terminatori LF"),
    "resume": ("fingerprint di input/parametri/prior/codice/protocollo/piano; i task "
               "con esito definitivo NON vengono rieseguiti; un tentativo incompleto "
               "non sovrascrive un risultato finito; la selezione congelata viene "
               "verificata e un file alterato fa fallire il resume"),
    "screening_gate": ("nessuna selezione ne' validazione finche' OGNI task di "
                       "screening pianificato non e' terminale; con un budget globale "
                       "esaurito il run si ferma in `partial` e al resume riprende lo "
                       "screening prima della selezione"),
    "prepare_gate": ("un task la cui preparazione (theta + semi + durata) fallisce "
                     "NON viene mandato al simulatore: il motivo finisce in "
                     "`<stage>_prepare_failures.json` e il task resta non terminale "
                     "per il gate"),
    "cached_params": ("un `params_input.pickle` viene riusato solo dopo la verifica "
                      "del contenuto: hash registrato, `theta_sha256` del piano, "
                      "entrambi i semi e confronto scalare con una ricostruzione dei "
                      "parametri dal piano; un cache rifiutato e' archiviato prima "
                      "della riscrittura"),
    "partial_content": ("un checkpoint parziale contiene TUTTO il lavoro completato: "
                        "una riga di metrica per ogni task pianificato di ogni stadio "
                        "avviato, riassunti, CSV per stadio, figure con slot mancanti "
                        "dichiarati e manifest"),
    "required_outputs": ("un successo pulito richiede gli output obbligatori: stati "
                         "tecnici, errori di metrica, tracce assenti su task completati "
                         "o file `metrics.json`/`features/<task>.json` mancanti "
                         "rendono il run `partial_for_review`"),
    "signals": ("USR1/TERM/INT diventano richieste di stop durabili; lo stato "
                "incompleto non puo' uscire con 0"),
    "no_all_trace_retention": ("le metriche si calcolano in streaming: le tracce "
                               "complete non vengono trattenute oltre la vista "
                               "per-seme dichiarata; le figure vengono chiuse"),
    "json_null": "JSON con allow_nan=False; un non finito diventa null con registro",
    "language": ("il rapporto dichiara se gli input sono il run HPC reale o una "
                 "fixture sintetica; le prove sintetiche NON sono misure reali"),
}

EXPORT = {
    "order": ("prima lo stato finale (run_status.json + job_exit.json), poi l'archivio "
              "condiviso: l'archivio contiene l'esito reale"),
    "name": "report_adattamento_da_condividere.tar.gz",
    "failure": "se l'export fallisce il processo esce NON zero e la diagnostica resta",
    "diagnostic": "un guasto produce report_adattamento_diagnostica.tar.gz",
    "raw_traces": ("le tracce di rate compresse dei task restano sul run HPC; "
                   "manifest_paths.json elenca percorso, byte e sha256 per il "
                   "recupero mirato"),
}

THRESHOLDS = {
    "declared_before_run": True,
    "note": ("NESSUNA soglia di successo nuova: T e S riusano le soglie congelate del "
             "Job 1 (temporale < 1.0, distanza di forma < 1.0) e restano flag "
             "descrittivi. L, G e D sono SCALE ESPLORATIVE di selezione dichiarate "
             "prima del run e NON sono criteri di successo biologico."),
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
        "objective": ("verifica dell'adattamento attorno alla theta 0018: curva "
                      "dose-risposta dichiarata (b, tau_w, b+tau_w, a oltre il prior, "
                      "v_reset, Ipop.Q_gi; %d configurazioni + centro) su 7 coppie di "
                      "semi appaiate (le stesse della validazione del round locale), "
                      "selezione sul fronte di Pareto ordinata per FORMA, replica dei "
                      "3 migliori + centro su 7 coppie nuove. NESSUN training e NESSUN "
                      "nuovo posterior" % len(DOSE_CONFIGS)),
        "new_training": False,
        "new_posterior": False,
        "new_theta_search": False,
        "new_simulations": True,
        "outside_prior_configs": [item["config_id"] for item in DOSE_CONFIGS
                                  if item["outside_prior"]],
        "n_tasks_max": 7 * (1 + len(DOSE_CONFIGS)) + 28,
        "reused_definitions": frozen_definition_digests(),
        "center": dict(CENTER),
        "oat": OAT,
        "screening": SCREEN_DESIGN,
        "validation": VALIDATION_DESIGN,
        "selection": SELECTION,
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
        "distance": {"scales": dict(rp.DISTANCE["scales"]),
                     "rule": rp.DISTANCE["rule"]},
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
