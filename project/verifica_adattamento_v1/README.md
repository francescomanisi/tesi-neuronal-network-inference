# verifica_adattamento_v1 - dose-risposta dell'adattamento attorno alla theta 0018

Nasce dal round locale OAT (job 144293). Con passi del 2,5% gli effetti sulla
forma erano dello stesso ordine del rumore fra semi, ma **`Epop.b +`** migliorava
insieme forma (dS -0,57) e tempi (dT -0,74) in screening senza essere validato.
Qui si verifica quella direzione con passi **piu' grandi**, su **7 semi**, e si
prova a uscire dal prior su **`a`**, che in 0018 e' gia' al limite superiore.
Domanda: dentro (o appena fuori) il prior esiste una regione con tempi e forma
giusti insieme? Nessun training e nessun nuovo posterior.

Il pacchetto riusa il motore del round locale: nel codice e nei file la fase A si
chiama ancora "screening" e la replica "validazione".

## Cosa gira

- **Centro**: `pert_c06_s010_0018`, per ID ESATTO dal piano sorgente.
- **15 configurazioni dose-risposta** (passo = frazione della larghezza originale
  del prior; valori sul piano reale):

  | config | passo | valore |
  |---|---|---|
  | `dose_b_p05` ... `dose_b_p60` | b +5, +10, +20, +40, +60% | 78,4 -> 88,4 / 98,4 / 118,4 / 158,4 / 198,4 pA |
  | `dose_tw_p10`, `dose_tw_p25` | tau_w +10, +25% | 10874 -> 12874 / 15874 ms |
  | `dose_b20_tw10`, `dose_b40_tw25` | b e tau_w insieme | 118,4 pA + 12874 ms; 158,4 pA + 15874 ms |
  | `dose_a_p12`, `dose_a_p25` | a +12,5%, +25% | 10 -> 12,5 / 15 nS, **OLTRE IL PRIOR** [-10, 10] |
  | `dose_vreset_p10`, `dose_vreset_p20` | v_reset +10, +20% | -71,5 -> -69,5 / -67,5 mV |
  | `dose_iqgi_p10`, `dose_iqgi_p20` | Ipop.Q_gi +10, +20% | 2,96 -> 4,86 / 6,76 nS |

  Nessun clamp: un passo dichiarato dentro il prior che ne uscisse ferma il piano.
  I due valori oltre il prior sono dichiarati e marcati in ogni output.
- **Fase A**: 16 configurazioni x **7 coppie di semi appaiate** = **112 task**.
  Le coppie sono ESATTAMENTE quelle della validazione del round locale (generatore
  `20261007`), verificate prima di simulare: il centro e' quindi un **replay** di
  quel run e ogni dose si confronta con dati gia' esistenti.
- **Selezione**: fronte di Pareto sui cinque assi `T`, `S`, `L`, `G`, `D` come nel
  round locale, ma ordinato **prima per forma `S`**, poi massimo, somma e ID
  (nel round locale l'ordine per massimo aveva diluito la forma). Fino a 3
  candidati, solo dal fronte; `selection.json` immutabile.
- **Replica**: centro + fino a 3 selezionati x **7 coppie NUOVE** (generatore
  `20261008`) = al massimo **28 task**. Serve a escludere l'effetto "fortuna" visto
  nel round locale. Totale massimo **140 task**, circa 2 h con 4 CPU.

Le definizioni scientifiche sono riusate **byte-per-byte** dai contratti del Job 1
e del Job 1B (`FROZEN_SOURCES.json`).

## Come si lancia

Carica `verifica_adattamento_v1.zip` in `/scratch1/fmanisi/automind_sara_test/`,
poi una sola riga:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d ada_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e verifica_adattamento_v1.zip "$p"; bash "$p/verifica_adattamento_v1/avvia_round_locale.sh"'
```

Sul nodo di login solo controlli in lettura (SHA256/LF, dry-plan che stampa le 15
configurazioni con i valori e le coppie di semi verificate); poi crea il run sotto
`verifica_adattamento/<UTC>_adattamento/` e sottomette **un job** `ulow` (4 CPU,
24 GB, 6 h). Il job esegue gli unittest **prima** di qualunque simulazione
(circa 15-20 minuti).

## Riprendere lo STESSO run

```bash
bash -c 'set -euo pipefail; run=/scratch1/fmanisi/automind_sara_test/verifica_adattamento/NOME_RUN; bash "$run"/code_adattamento_*/riprendi_round_locale.sh "$run"'
```

Il resume verifica piano, input, prior, codice, protocollo e selezione congelata;
i task con esito definitivo non vengono rieseguiti.

## Cosa contiene l'archivio

`<run>/report_adattamento_da_condividere.tar.gz`: `REPORT_ADATTAMENTO.md`,
`selection.json`, riassunti per configurazione, `per_task_screening.csv` (fase A),
`per_task_validation.csv` (replica), JSON di metrica per task e figure:
`dose_risposta` (assi mediani contro la dose per famiglia), `zoom_fase_a_<config>`
(burst sui 7 semi per ogni configurazione), le figure di selezione e le gallerie
della replica. Le tracce compresse restano sul run HPC (`manifest_paths.json`).

## Numeri e regole

- `T < 1` e `S < 1` sono le soglie congelate del Job 1, flag descrittivi; `L`, `G`,
  `D` sono scale esplorative.
- Un dato mancante resta `null` con motivo, mai zero.
- Con 7 coppie appaiate non si dichiara significativita' statistica.
- I valori di `a` oltre il prior sono una prova di **estensione del prior**: un
  esito positivo li indica come motivo per allargarlo, non come parametri
  "validi" del modello originale.

## File principali

| File | Ruolo |
|---|---|
| `locale_protocol.py` / `PROTOCOL_LOCALE.json` | protocollo congelato (centro, `DOSE_CONFIGS`, semi attesi, selezione per forma) |
| `oat_plan.py` | configurazioni dose-risposta (passi dichiarati, controllo del prior) e piani dei semi |
| `oat_selection.py` | assi T/S/L/G/D, fronte di Pareto, rank per forma, `selection.json` immutabile |
| `run_locale.py` | orchestrazione: guardie, piano, verifica dei semi attesi, fase A, selezione, replica, figure, rapporto, archivio |
| `plots_locale.py`, `report_locale.py` | figure (dose-risposta, zoom per configurazione) e rapporto |
| `dry_plan_locale.py` | dry-plan in sola lettura sul piano reale |
| altri moduli | riusati invariati dal round locale o byte-per-byte dal Job 1 / 1B |

## Limiti

- Poche direzioni dichiarate, non una ricerca globale; le sole interazioni provate
  sono le due combinazioni b + tau_w.
- La simulazione Brian/AutoMIND reale non e' verificata localmente: i test usano
  un simulatore finto con pool e analisi reali.
