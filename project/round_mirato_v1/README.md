# Round mirato v1 — Job 1 (dataset con tracce, nessun training)

Costruisce il dataset che serve a capire se AutoMIND puo' avvicinarsi alla
morfologia del riferimento Demo 2 (picco appuntito, spalla, riverberazioni a
~2 Hz, coda lenta) senza perdere le 4 feature temporali.

Solo **Job 1**: nessun training, nessun posterior. 1500 righe di training
accettate dal QC vengono risimulate con i loro parametri e semi; 500
perturbazioni girano intorno ai 6 vicini migliori; per ogni traccia (compreso il
riferimento) si calcolano le 6 feature ufficiali e feature di forma NUOVE
(metriche di `quality_core`, potenze relative di banda 0.5-1/1-2/2-4/4-8 Hz e un
conteggio esplicito delle riverberazioni). Definizioni congelate in
`PROTOCOL_ROUND.json` **prima** del run.

## Come si lancia

Carica `round_mirato_v1.zip` in `/scratch1/fmanisi/automind_sara_test/`, poi una
sola riga:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d round_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e round_mirato_v1.zip "$p"; bash "$p/round_mirato_v1/avvia_round_mirato.sh"'
```

Il launcher stampa il job ID e il percorso esatto dell'archivio da scaricare. Il
job (`round_mirato_job1`) gira su partizione `ulow` con 8 CPU, 40 GB e 24 h per
default; se la partizione rifiuta, si puo' cambiare senza toccare il protocollo
con `CPUS=... HOURS=... TIME_BUDGET_HOURS=... bash avvia_round_mirato.sh`.

Il job verifica il pacchetto (SHA256 + LF) ed esegue gli unittest **prima** di
qualsiasi simulazione: se falliscono, il round non parte.

## Riprendere lo STESSO run

`avvia_round_mirato.sh` crea sempre un run nuovo. Per riprendere un run
interrotto (stessa cartella, stessi input, stessi semi) si usa
`riprendi_round_mirato.sh`, che non crea nulla e legge il run di riferimento dal
piano congelato:

```bash
bash -c 'set -euo pipefail; run=/scratch1/fmanisi/automind_sara_test/round_mirato/NOME_RUN; bash "$run"/code_round_mirato_*/riprendi_round_mirato.sh "$run"'
```

Sostituire `NOME_RUN` con il nome stampato al primo lancio. Il comando usa la
copia del codice conservata nel run, anche se lo ZIP era stato estratto in una
cartella temporanea `round_pkg_*`.

Se il job precedente e' morto lasciando il lock dello stesso host, aggiungere
`--recover-stale-lock` come secondo argomento. I lock di un **altro** host
restano rifiutati (fail closed): vanno verificati a mano.

Al resume il job verifica che input di riferimento, dizionario dei parametri,
prior (hash e limiti), copia del codice, protocollo e piano siano **identici** a
quelli del run originale: se qualcosa e' cambiato il resume viene rifiutato e il
run esistente non viene toccato. Una richiesta di stop precedente viene
archiviata in `signal/stop_request_ack_*.json` prima di ripartire.

## Cosa costa

2000 task; dall'ultimo PPC ~4-5 min di CPU per simulazione da 200 s, quindi
**133-167 ore di CPU**, cioe' 16.7-20.8 ore di parete su 8 worker single-thread,
piu' il tempo di report e figure. Per questo la deadline globale del pool e'
impostata a 21 h per default (margine di finalizzazione dentro le 24 h).

## Cosa scaricare

`<run>/round_mirato_da_condividere.tar.gz` contiene rapporto, riassunti, CSV per
task, JSON delle feature, figure e `figures_index.json`. **Le tracce di rate
compresse e i profili QC restano sul run HPC** (troppo grandi per l'archivio):
`manifest_paths.json` elenca per ogni file il percorso assoluto, i byte e lo
sha256, cosi' si possono recuperare mirati.

## File principali

| File | Ruolo |
|---|---|
| `run_round.py` | orchestrazione: piano immutabile, resume, pool, feature, report, archivio |
| `round_protocol.py` / `PROTOCOL_ROUND.json` | definizioni congelate di selezione, perturbazioni, bande, riverberazioni, etichette, distanza |
| `dataset_selection.py` | selezione 1000+500 righe, shortfall, centri, 500 perturbazioni |
| `shape_features.py` | feature nuove (forma, bande Welch, riverberazioni), stessa funzione per riferimento e simulazioni |
| `classifier.py` | albero CART descrittivo sui 28 parametri, con guardie sulle classi rade |
| `plots_round.py`, `report_round.py` | figure e rapporto Markdown |
| `ppc_worker.py`, `pool_runner.py`, `timeout_guard.py`, `run_state.py`, `prior_guard.py`, `quality_core.py`, `legacy_core.py`, `trace_utils.py`, `figure_spec.py`, `plot_figures.py`, `json_safe.py`, `spectral_check.py`, `misura_mea.py`, `vicini_training.py`, `analysis_contract.py`, `feature_contract.py`, `fc_names.py`, `verifica_pacchetto.py`, `PRIOR_CONTRACT.json` | riusati **byte-per-byte** da `project/esplorazione_morfologia_v1` (digest in `FROZEN_SOURCES.json`) |
| `avvia_round_mirato.sh`, `riprendi_round_mirato.sh`, `lancio_round_mirato.slurm` | launcher del run nuovo, ripresa dello stesso run, job Slurm |

## Numeri e regole

- Training: 1000 righe accettate con `burst_numsubpeaks_mean > 0` + 500 righe
  accettate rimanenti, campionate uniformemente e in modo deterministico; la
  probabilita' di inclusione e lo strato di origine sono registrati per riga. Se
  uno strato e' troppo piccolo lo shortfall e' dichiarato e colmato senza mai
  duplicare un `row_id`.
- Perturbazioni: 500 task bilanciati su 6 centri (`vicini_6feature` ranghi 5, 6,
  12, 13, 23, 30) e 2 sigma (0.05, 0.10): `u = (theta - low)/(high - low)`,
  rumore gaussiano, clip a [0, 1], ritorno allo spazio fisico, `random_seed` e
  `batch_seed` NUOVI. Questo misto con clipping e' una **proposal**, non un
  campione da un futuro prior locale uniforme.
- Bande: Welch con finestra Hann, segmento 4.096 s, sovrapposizione 50%,
  detrend costante; denominatore 0.5-8 Hz, DC esclusa, denominatore finito e
  positivo obbligatorio.
- Riverberazioni: massimi locali del profilo mediano normalizzato in 0.6-2.5 s
  con altezza > 0.3, prominenza >= 0.1 e separazione minima 0.25 s (misura
  esplorativa). Il profilo mediano e' **sempre ricalcolato** dalla traccia con
  `quality_core`: se non esiste, il conteggio e' `null` con motivo e non si
  ripiega su una singola epoca (cambierebbe la metrica definita).
- Il passo di campionamento delle tracce e' verificato (1 ms, 1000 Hz) prima di
  stimare le bande: una traccia con passo diverso non produce numeri.
- Un dato mancante resta `null` con motivo esplicito, mai zero.

## Stato, archivio e diagnostica

- Il lock del run ha un token di proprieta': viene rilasciato solo da chi lo ha
  acquisito e nessuno stato viene scritto prima del lock.
- Lo stato finale (`run_status.json` + `job_exit.json`) viene scritto **prima**
  dell'archivio condiviso: l'archivio contiene l'exit code e l'esito reali.
- Un guasto di preflight/preparazione/rapporto lascia `run_status.json` a
  `failed` e produce `round_mirato_diagnostica.tar.gz` con il traceback e gli
  output parziali; l'export fallito esce non zero.
- Figure mancanti o problemi di specifica marcano il run come parziale e il
  motivo (o il traceback) finisce nel rapporto e in `figures_index.json`.

## Confini del Job 2 (non eseguito qui)

Il Job 2 (posterior locale) e' solo documentato: dopo la revisione del supporto
**congiunto** tempi + forma si definisce un box locale e si generano campioni
validi da quel box, oppure si usa un'inferenza sequenziale proposal-aware. NON si
addestra un NSF ordinario sui campioni mirati/clippati come se fossero uniformi.
Servono dati di test nuovi: la selezione di questo job e' discovery-only.
