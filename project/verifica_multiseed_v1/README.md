# verifica_multiseed_v1 — robustezza a parametri fissi (33 task)

Job approvato dopo l'audit di `round_mirato`: prende **3 vettori theta GIA'
esistenti** dal piano del round mirato e verifica se, cambiando **solo la coppia di
semi casuali**, il comportamento resta stabile. Nessun training, nessuna nuova
theta, nessun nuovo posterior.

## Cosa gira

Per ognuna delle 3 configurazioni (ID ESATTO, nessuna sostituzione):

| ID | ruolo |
|---|---|
| `pert_c05_s005_0013` | migliore perturbazione per forma (background forte) |
| `pert_c06_s010_0018` | compromesso di Pareto (background piu' quieto) |
| `tr_row0887497` | controllo temporale (temporal_max piu' basso, 0.3231) |

10 coppie di semi NUOVE deterministiche (la stessa lista per tutte e 3: disegno
appaiato) + 1 **replay** con i semi originali, = **33 task**. I replay sono
etichettati ed esclusi dai riassunti sui 10 semi. Una coppia nuova non puo'
collidere con una coppia originale delle configurazioni scelte.

## Come si lancia

Carica `verifica_multiseed_v1.zip` in
`/scratch1/fmanisi/automind_sara_test/`, poi una sola riga:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d ms_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e verifica_multiseed_v1.zip "$p"; bash "$p/verifica_multiseed_v1/avvia_verifica_multiseed.sh"'
```

Il launcher stampa il job ID, il percorso del log e il percorso dell'archivio da
scaricare. Il job (`verifica_multiseed`) gira su partizione `ulow` con 4 CPU,
24 GB e 6 h per default; si puo' cambiare senza toccare il protocollo con
`CPUS=... HOURS=... TIME_BUDGET_HOURS=...`.

Sul nodo di login il launcher fa SOLO controlli in lettura: integrita' del
pacchetto (SHA256/LF), esistenza degli input e un **dry-plan** che verifica le 3
configurazioni e i 33 task. Il job esegue gli unittest **prima** di qualsiasi
simulazione.

## Riprendere lo STESSO run

```bash
bash -c 'set -euo pipefail; run=/scratch1/fmanisi/automind_sara_test/verifica_multiseed/NOME_RUN; bash "$run"/code_multiseed_*/riprendi_verifica_multiseed.sh "$run"'
```

Il resume verifica input, parametri, prior (hash + limiti), copia del codice,
protocollo e piano: se qualcosa e' cambiato viene **rifiutato** e il run esistente
non viene toccato. I task con esito definitivo NON vengono rieseguiti e un
tentativo incompleto non sovrascrive un risultato finito. Lock di un altro host:
fail closed (`--recover-stale-lock` solo per un lock dello stesso host morto).

## Cosa contiene l'archivio

`<run>/report_multiseed_da_condividere.tar.gz` contiene rapporto, riassunti per
configurazione, CSV per task, JSON di metrica per task, figure (PNG/PDF) e
`figures_index.json`. **Le tracce di rate compresse e i profili QC restano sul run
HPC**; `manifest_paths.json` elenca per ogni file percorso, byte e sha256.

## File principali

| File | Ruolo |
|---|---|
| `run_multiseed.py` | orchestrazione: piano immutabile, resume, pool, feature, metriche, figure, report, archivio |
| `multiseed_protocol.py` / `PROTOCOL_MULTISEED.json` | protocollo congelato (3 ID, disegno dei semi, definizioni riusate) |
| `config_selection.py` | selezione per ID esatto, verifica 28 theta, bounds del prior |
| `seed_plan.py` | 10 coppie nuove deterministiche + replay, senza collisioni |
| `multiseed_analysis.py` | metriche in streaming (background, per-evento, riverberazioni, distanza) |
| `dry_plan.py` | dry-plan in sola lettura sul piano reale |
| `plots_multiseed.py`, `report_multiseed.py` | figure e rapporto con etichette corrette (0 vs n/d, mediana vs per-evento) |
| `ppc_worker.py`, `pool_runner.py`, `timeout_guard.py`, `run_state.py`, `prior_guard.py`, `quality_core.py`, `legacy_core.py`, `trace_utils.py`, `shape_features.py`, `feature_contract.py`, `round_protocol.py`, `audit_contract.py`, `trace_audit.py`, `event_stability.py`, `joint_tradeoff.py`, `plot_figures.py`, `figure_spec.py`, `json_safe.py`, `verifica_pacchetto.py` | riusati **byte-per-byte** dai pacchetti del Job 1 / Job 1B (digest in `FROZEN_SOURCES.json`) |
| `avvia_verifica_multiseed.sh`, `riprendi_verifica_multiseed.sh`, `lancio_verifica_multiseed.slurm` | launcher del run nuovo, ripresa, job Slurm |

## Numeri e regole

- Le definizioni scientifiche NON sono ridefinite: 6 feature ufficiali, 4 errori
  temporali, distanza di forma e rilevatore di riverberazione vengono dal contratto
  congelato del Job 1; background e stabilità per evento dal contratto del Job 1B.
- Un dato mancante resta `null` con motivo, **mai zero**. Un conteggio di
  riverberazione pari a 0 resta "0".
- Con 10 semi NON si dichiara significativita' statistica; il riferimento e'
  descrittivo e non una decima realizzazione indipendente.
- La lettura e' in STREAMING: le tracce complete non vengono trattenute (la
  memoria non cresce come nel run v1); per le figure si conservano solo la traccia
  sottocampionata (deterministica) e la mediana/quartili normalizzati.
- Il job non scrive nel piano, nel run di riferimento ne' nel run di audit.

## Cosa NON fa

Nessun training, nessuna nuova theta, nessun posterior. Il test verifica la
robustezza a un **vettore di parametri fisso**: NON prova che la connettivita' sia
la stessa al variare dei semi di rete. La riproduzione del replay e' un confronto
descritivo, non una promessa di uguaglianza bit a bit.
