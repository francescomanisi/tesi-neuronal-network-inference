# training_evidence

Piccolo strumento locale **descrittivo** che rilegge un archivio report AutoMIND
già esistente (`report_training_originale*.tar.gz`) e produce un pacchetto di
evidenza a partire dai soli candidati **già salvati**.

Non simula, non addestra, non esegue inferenza, non tocca il codice scientifico,
non estrae file dall'archivio e non effettua unpickling. Non chiama numpy/pandas.

## Uso

```text
python summarize_training_evidence.py --report PERCORSO.tar.gz --output NUOVA_DIR
```

Produce in `NUOVA_DIR` (che deve **non** esistere):

- `evidence.json`
- `candidate_gaps.csv` — una riga per candidato-feature
- `RIEPILOGO.md` — in italiano

Codice di uscita `2` con messaggio su stderr se l'input viene rifiutato.

## Membri richiesti (regolari, unici)

Sotto la radice `report_training_originale/`:

| Membro | Ruolo |
|---|---|
| `target_training_protocol.json` | dizionario target + `training_configuration_provenance_verified` |
| `training_candidates.json` | lista dei candidati salvati |
| `joint_results.json` | conteggi completi e gate |
| `protocol.json` | limiti e fattori |
| `run_status.json` | stato dell'esecuzione sorgente |
| `provenance/analysis_settings_comparison.json` | confronto impostazioni Demo2/heldout |

Ogni membro viene letto direttamente da `tarfile` (mai estratto). Massimo
**20 MB** per membro JSON. L'ordine dei membri nell'archivio non è assunto.
Vengono rifiutati membri mancanti, duplicati o non regolari; JSON non valido;
valori target/candidato non finiti o fuori dominio; limiti con `timing_ratio <= 1`
o divisori `<= 0`; fattori `<= 0`; discrepanza tra errori ricalcolati e campi
salvati (`math.isclose`, tolleranza `1e-6`); esecuzione sorgente non completata
(`state` in `failed`, `failed_input_changed`, `started`) o contraddittoria
(`exit_code` non nullo, `changed_inputs` non vuoto o `exception`/`error` presente
anche con stato completato); directory di output già esistente. L'archivio di input non viene modificato (SHA256 prima/dopo).

## Formule (dai limiti di `protocol.json`)

Sei feature, con `target` da `target_training_protocol.json`:

- `interval`, `width`, `offset` (log): `abs(log(value/target)) / log(timing_ratio)`
- `cv`: `abs(value - target) / cv_abs`
- `burst_mean_fr_mean`: `abs(value - target) / mean_fr_ratio_abs`
- `burst_numsubpeaks_mean`: `abs(value - target) / subpeaks_abs`

`worst_joint = max(six)`, `worst_timing = max(interval, width, offset, cv)`.
Passa un livello quando `errore <= fattore` (fattori `strict` 0.75, `primary` 1.0,
`lenient` 1.5 nel protocollo congelato). La "signed difference" nel CSV è
`value - target`. Le feature log richiedono target e valore `> 0`; le altre
richiedono valori finiti `>= 0`.

## Contenuto e provenienza

- I conteggi completi del training provengono da `joint_results.json` (report
  fornito). I calcoli della shortlist sono di **questo script** sui soli candidati
  salvati e **non vanno estrapolati** alla distribuzione completa del training.
- `analysis_settings_comparison.json` vuoto (`{}`) significa impostazioni Demo2 e
  heldout uguali. `training_configuration_provenance_verified` è preso da
  `target_training_protocol.json`: un confronto vuoto **non** lo rende vero.
- `worst_joint_error` nullo in un candidato solo-timing significa "non congiunto"
  e non viene confrontato; `worst_timing_error` deve comunque essere finito.

## Limiti dichiarati

Gli errori sono tolleranze esplorative normalizzate, **non** z score, probabilità
o equivalenza biologica. Il **profilo completo del burst non è testato**. Non si
dimostra alcun nuovo beneficio posterior né l'impossibilità del modello. La
shortlist salvata non descrive la distribuzione completa del training.

## Test

```text
python -B -m unittest discover -s training_evidence -p test_training_evidence.py -v
```

Fixture tar sintetiche e minuscole coprono recupero di formule/ordinamento e
feature fallite, membri mancanti/duplicati/non regolari, valori non finiti/fuori
dominio, discrepanza degli score, rifiuto della directory esistente, provenienza
mancante non promuovibile e SHA256 dell'archivio sorgente invariato.
