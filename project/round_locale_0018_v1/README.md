# round_locale_0018_v1 - sensitivity locale OAT attorno alla theta 0018

Round approvato dopo la verifica multi-seme: prende la **theta 0018 GIA'
esistente** dal piano del round mirato e misura l'effetto locale di una
perturbazione **one-at-a-time** su ciascuna delle 28 dimensioni del prior.
Nessun training e nessun nuovo posterior: le uniche theta nuove sono le
**perturbazioni locali OAT** (52 vettori sul piano reale), che non sono un
campione da un posterior ne' una ricerca globale.

## Cosa gira

- **Centro**: `pert_c06_s010_0018`, selezionata per ID ESATTO dal piano sorgente
  (28 valori, ordine congelato `feature_contract.THETA_NAMES`).
- **Varianti**: per ognuna delle 28 dimensioni, due perturbazioni di
  `+/- 0.025` della **larghezza originale** di quella dimensione, in coordinate
  unitarie del prior. Ogni theta viene limitata ai bounds e il **passo reale** e'
  registrato; una variante con passo reale nullo (clamp a un estremo) o con theta
  duplicata viene OMESSA con motivo esplicito, senza riempimenti.
  Sul piano reale risultano **53 configurazioni** (52 varianti, 4 varianti omesse
  perche' la theta 0018 sta esattamente su un estremo in 4 dimensioni).
- **Screening**: tutte le configurazioni x **3 coppie di semi nuove appaiate**
  (generatore `20261006`), disgiunte da ogni coppia del piano sorgente e del run
  multi-seme precedente. Sul piano reale: **159 task** (<=171).
- **Selezione**: fronte di Pareto non dominato sui cinque assi
  `T` (errore temporale massimo), `S` (distanza di forma),
  `L` = |late_area_fraction - rif|/0.1, `G` = |gap mediano/picco - rif|/0.05,
  `D` = |duty fraction - rif|/0.05; rank per massimo, poi somma, poi ID; **fino a
  3** candidati, **solo dal fronte**. Il file `selection.json` e' IMMUTABILE e
  scritto prima della validazione.
- **Validazione**: centro + fino a 3 selezionati x **7 coppie di semi nuove
  appaiate** (generatore `20261007`), disgiunte dallo screening. Massimo **28
  task**. Il **tetto teorico** del disegno e' 199 task (57 configurazioni x 3 +
  4 x 7); con le 4 varianti omesse ai bounds il **tetto reale di questo piano**
  e' **187 task** (159 + 28). Se nessun candidato e' idoneo la fase B e' saltata
  con motivo esplicito (niente 7 task del solo centro).

Le definizioni scientifiche (6 feature ufficiali, 4 errori temporali, distanza di
forma, riverberazione, QC, background/gap, stabilita' per evento) sono riusate
**byte-per-byte** dai contratti congelati del Job 1 e del Job 1B (vedi
`FROZEN_SOURCES.json`).

## Come si lancia

Una sola riga dopo aver caricato `round_locale_0018_v1.zip` in
`/scratch1/fmanisi/automind_sara_test/`:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d loc_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e round_locale_0018_v1.zip "$p"; bash "$p/round_locale_0018_v1/avvia_round_locale.sh"'
```

Il launcher esegue **solo controlli in lettura** sul nodo di login (integrita'
SHA256/LF, dry-plan sul piano reale con il prior verificato), crea il run NUOVO
sotto `round_locale_0018/<UTC>_locale0018/`, copia il codice e sottomette **un
job** `ulow` (4 CPU, 24 GB, 6 h, budget morbido 5 h, `--signal=B:USR1@600`).
Il job esegue gli unittest **prima** di qualunque simulazione.

Si puo' cambiare senza toccare il protocollo con
`CPUS=... HOURS=... TIME_BUDGET_HOURS=...`.

## Riprendere lo STESSO run

```bash
bash -c 'set -euo pipefail; run=/scratch1/fmanisi/automind_sara_test/round_locale_0018/NOME_RUN; bash "$run"/code_locale0018_*/riprendi_round_locale.sh "$run"'
```

Il resume verifica piano, input, parametri, prior (hash + bounds), copia del
codice, protocollo e **selezione congelata**: qualcosa di cambiato viene
**rifiutato** e il run non viene toccato. I task con esito DEFINITIVO non vengono
rieseguiti; un tentativo incompleto/fallito tecnicamente viene ritentato fino a
`max_attempts_total = 2` tentativi, archiviando prima i file del tentativo
precedente sotto `attempts/`. Nessuna selezione parte finche' OGNI task di
screening non e' terminale.

Ogni tentativo e' registrato prima di creare il processo: anche un avvio fallito
consuma un tentativo, mentre un task escluso dalla deadline non lo consuma.
Questo conserva il limite di retry anche dopo un arresto improvviso. Se la
validazione e' parziale, le gallerie mostrano comunque tutti i sette slot con
le simulazioni disponibili e i motivi dei dati mancanti.

## Cosa contiene l'archivio

`<run>/report_round_locale0018_da_condividere.tar.gz`: rapporto Markdown,
`selection.json` congelata, riassunti per configurazione, CSV per stadio, JSON di
metrica per task, figure (PNG/PDF) e `figures_index.json`. Le tracce di rate
compresse e i profili QC **restano sul run HPC**; `manifest_paths.json` elenca
percorso, byte e sha256.

## Numeri e regole

- Le soglie `T < 1` e `S < 1` sono quelle **congelate del Job 1** e restano flag
  descrittivi. `L`, `G`, `D` sono **scale esplorative di selezione** dichiarate
  prima del run: non sono criteri di successo biologico.
- Un dato mancante resta `null` con motivo, **mai zero**; un conteggio di
  riverberazione pari a 0 resta "0".
- Con 7 coppie appaiate NON si dichiara significativita' statistica; screening e
  validazione restano separati e non vengono raggruppati.
- Il confronto replay/originale non fa parte di questo round (non c'e' replay):
  il confronto e' variante-centro sugli stessi semi.

## File principali

| File | Ruolo |
|---|---|
| `run_locale.py` | orchestrazione: guardie, piano immutabile, resume, screening, gate, selezione, validazione, figure, rapporto, archivio |
| `locale_protocol.py` / `PROTOCOL_LOCALE.json` | protocollo congelato (centro, OAT, semi, selezione, validazione) |
| `source_guard.py` | centro per ID esatto, self-hash del piano, fingerprint del riferimento, bounds del prior |
| `oat_plan.py` | varianti OAT (+/- 0.025, clamp, omissioni) e piani dei semi disgiunti |
| `oat_selection.py` | assi T/S/L/G/D, fronte di Pareto, rank, `selection.json` immutabile |
| `locale_analysis.py` | metriche in streaming con le definizioni congelate |
| `plots_locale.py`, `report_locale.py` | figure e rapporto con etichette corrette |
| `dry_plan_locale.py` | dry-plan in sola lettura sul piano reale |
| `ppc_worker.py`, `pool_runner.py`, `timeout_guard.py`, `run_state.py`, `prior_guard.py`, `quality_core.py`, `legacy_core.py`, `trace_utils.py`, `shape_features.py`, `feature_contract.py`, `round_protocol.py`, `audit_contract.py`, `trace_audit.py`, `event_stability.py`, `joint_tradeoff.py`, `plot_figures.py`, `figure_spec.py`, `json_safe.py`, `verifica_pacchetto.py`, ... | riusati **byte-per-byte** dai pacchetti del Job 1 / Job 1B (digest in `FROZEN_SOURCES.json`) |
| `avvia_round_locale.sh`, `riprendi_round_locale.sh`, `lancio_round_locale.slurm` | launcher del run nuovo, ripresa, job Slurm |

## Cosa NON fa

Nessun training e nessun nuovo posterior; nessuna ricerca globale di theta e
nessun campionamento da un posterior: la sensitivity OAT e' locale (una
dimensione alla volta) e non stima le interazioni fra dimensioni. Le prove locali
sono sintetiche (`synthetic_fixture = true`) e NON sono misure del run HPC reale.

## Limiti e verifiche

- Il QA locale delle figure e' **automatico a livello di pixel** (dimensione,
  dispersione, numero di colori) fatto con il fallback Pillow; NON sostituisce
  un'ispezione visiva umana di ogni pannello. `matplotlib` e il rendering dei
  grafici restano da verificare sull'HPC.
- La simulazione Brian/AutoMIND reale non e' verificata qui: le versioni di
  AutoMIND/Brian/sbi sono registrate in `versions.json` nella sezione `backend`
  con stato `available`/`unavailable` esplicito.
- `timeout_guard`/`pool_runner` chiudono i figli con TERM e KILL; su Windows e'
  stato osservato localmente un `os.replace` transitorio su `status.json` (file
  lock di sistema). Sul cluster (Linux) quel comportamento non e' stato
  verificato: la policy di retry sugli AVVII reali copre comunque il caso in modo
  generico.
