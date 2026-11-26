# Detector comparison pilot (2026-10-20)

Pilota congelato su 192 casi sintetici freschi (12 famiglie x 16 replicati),
sei righe di metodo (cinque primari + AutoMIND 80% di riferimento) e quattro
osservazioni reali/simulate sul nodo HPC.

## Contenuto

- `frozen/`: copie esatte delle sorgenti archiviate; hash in
  `PROJECT_MANIFEST.json` e `SOURCE_MANIFEST.json`. Include la licenza
  AutoMIND. `rumore_core.py` e' la copia congelata usata per i tre metodi
  NumPy; la formula Anscombe di coda e' quella sorgente corrente (nessun
  `-3/8` aggiunto).
- `config/`: configurazione studio e soglie congelate.
- `src/benchmark_core.py`: generazione delle 12 famiglie e scansioni NumPy.
- `src/benchmark_metrics.py`: maschera comune, abbinamento uno-a-uno di
  cardinalita massima, Wilson e bootstrap per registrazione.
- `src/benchmark_gallery.py`, `src/run_local_pilot.py`: pilota locale e
  galleria italiana.
- `hpc/`: `submit_pilot.sh` (un comando), `job_pilot.slurm`,
  `pilot_main.py`, `pilot_worker.py`, `verify_bundle.py`.
- `data/cases/`: 192 fixture NPZ con treni grezzi per canale, conteggi e
  verita operative; `data/case_manifest.json` fissa semi e hash.

## Esecuzione locale

Con il Python fornito (`numpy` e `Pillow`, senza SciPy/Brian2):

```
python src/run_local_pilot.py --workspace <radice> --out ../../outputs/benchmark_rilevatori_20261020_v1
```

Locale calcola solo i tre metodi NumPy. v4.2, ibrido e ufficiale restano
`pending` con motivazione esplicita; non vengono sostituiti, azzerati o
confusi con errori. I due controlli storici sono riprodotti solo come
regressione in cache (`LEGACY_SMOKE.json`) e non entrano nelle metriche fresche.
Il job HPC li riesegue end-to-end con lo stesso generatore e le stesse soglie:
un conteggio diverso da v4.2 0/0, ibrido 9/19, ufficiale 11/19, Poisson 22/0 e
0/0 viene marcato `legacy_regression_failed` e impedisce di fidarsi dei
risultati freschi.

## Esecuzione HPC

`hpc/submit_pilot.sh` congela lo snapshot, verifica i manifest e invia il job.
Vedere `SUBMIT.md`.
