# Round mirato 1B - audit delle tracce salvate

Job 1B e' un **audit** del run mirato del 2-3 ottobre 2026
(`round_mirato/20261002T154651Z_round_mirato1`): legge le tracce di rate e i
profili QC **gia' salvati**, non simula e non allena nulla. I risultati del Job 1
restano archiviati e non vengono ritoccati.

Domande a cui risponde:

1. **Riproduzione** delle 6 feature ufficiali: quanto le feature osservate si
   scostano dalle originali del piano, con errore assoluto, errore relativo a
   denominatore esplicito, flag di originale vicino a zero e scostamento sulla
   scala di screening congelata del contratto (le due letture restano separate).
2. **Background tra i burst**: pavimento q10, picco q99, escursione, frazione di
   servizio, maschera fuori-burst (unione delle finestre [-1,+3] s dei picchi
   rilevati) e statistiche di gap, con la **stessa funzione** per riferimento e
   candidati.
3. **Stabilita' a livello di evento**: `quality_core.analyze` non modificato, e
   il rilevatore di riverberazione congelato del Job 1 applicato a **ogni** epoca
   accettata e al profilo mediano **ricalcolato**.
4. **Compromessi forma/tempi**: distanza di forma e flag del Job 1 mantenuti
   esatti e separati, fronte di Pareto sui valori finiti, discrepanza di
   background come asse separato (nessuna nuova soglia di successo).

## Come si lancia

Carica `round_mirato_1b_v2.zip` in `/scratch1/fmanisi/automind_sara_test/`, poi
una sola riga:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d audit1b_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e round_mirato_1b_v2.zip "$p"; bash "$p/round_mirato_1b_v2/avvia_audit_1b.sh"'
```

Il launcher stampa il job ID e il percorso esatto di
`<run>/report_1b_da_condividere.tar.gz`. Per rileggere un run diverso:
`bash avvia_audit_1b.sh <RUN_MIRATO> <RUN_RIFERIMENTO>`; `OUT_ROOT`, `CPUS`,
`HOURS`, `MEM`, `DEADLINE_MINUTES` e `PRIOR_SUMMARY` sono configurabili senza
toccare il contratto.

Prima di analizzare qualsiasi traccia il job verifica il pacchetto (SHA256 + LF)
ed esegue gli unittest: se falliscono, l'audit non parte e resta una diagnostica
in `round_mirato_1b_preflight_fallito.tar.gz`.

## Cosa costa

Solo lettura di <= 2000 tracce compresse (~0.5-2 MB ciascuna) piu' l'hash SHA256
del manifest: minuti, non ore. Default `ulow`, 2 CPU, 16 GB, 2 h, BLAS/OpenMP a
1 thread e deadline morbida a 90 minuti per lasciare il tempo a figure, rapporto
e archivio. La concessione di 2 h non e' una promessa di durata.

## Cosa scaricare

`<run>/report_1b_da_condividere.tar.gz` con:

| File | Ruolo |
|---|---|
| `AUDIT_1B.md` | rapporto completo (riproduzione, background, eventi, compromessi, limiti) |
| `audit_summary.json`, `audit_status.json`, `job_exit.json` | riassunto e stato finale durabile |
| `reproduction_summary.json`, `reproduction_rows.csv`, `reproduction_examples.json` | audit di riproduzione per task e prime discrepanze |
| `background_summary.json`, `event_summary.json` | aggregati descrittivi dei due audit |
| `joint_summary.json`, `joint_rows.csv`, `representatives.json` | compromessi, fronte di Pareto e unione dei rappresentanti |
| `per_task_audit.csv` | riga per task con background, eventi e assi del compromesso |
| `tasks/<task>/audit.json` | risultato per task salvato incrementalmente |
| `figure/` + `figures_index.json` | figure (PNG/PDF su HPC con matplotlib) e backend dichiarato |
| `integrity_report.json`, `manifest_paths.json` | tracce verificate, file mancanti/corrotti/cambiati |

## File principali

| File | Ruolo |
|---|---|
| `audit_contract.py` / `AUDIT_CONTRACT.json` | definizioni congelate del Job 1B |
| `reproduction_audit.py` | confronto feature originali/osservate, stratificazione, verifica dei conteggi del Job 1 |
| `trace_audit.py` | background condiviso riferimento/candidati |
| `event_stability.py` | epoche accettate, riverberazioni per evento, RMSE vs riferimento |
| `joint_tradeoff.py` | Pareto, flag congelati, rappresentanti, CSV |
| `plots_audit.py`, `report_audit.py` | figure e rapporto/archivio |
| `run_audit_1b.py` | orchestrazione: guardie, integrita', streaming per task, stato e archivio |
| `avvia_audit_1b.sh`, `lancio_audit_1b.slurm` | launcher e job Slurm |
| `fixture_synthetic.py` | fixture di test dichiarata sintetica |
| `legacy_core.py`, `quality_core.py`, `shape_features.py`, `round_protocol.py`, `trace_utils.py`, `feature_contract.py`, `json_safe.py`, `run_state.py`, `plot_figures.py`, `figure_spec.py`, `fc_names.py`, `verifica_pacchetto.py` | riusati **byte-per-byte** dal Job 1 / esplorazione (digest in `FROZEN_SOURCES.json`) |

## Regole di lettura

- Le 6 feature ufficiali **non** si ricalcolano dalla sola traccia di rate: l'audit
  usa quelle registrate dal Job 1 e lo dichiara.
- Un dato mancante resta `null` con motivo, mai zero.
- Le metriche di background dipendono dal rilevatore di picchi del Job 1 e non
  calibrano le ampiezze native MEA/modello: nessuna soglia biologica post-hoc.
- Il primo in classifica non e' il miglior circuito biologico e il fronte di
  Pareto non prova il supporto congiunto.
- Le tracce originali sono di sola lettura: l'audit scrive solo nella cartella
  nuova e disgiunta `<out_root>/<timestamp>_audit1b/`.
