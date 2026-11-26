# Benchmark rilevatori: invio HPC

Il pacchetto e autosufficiente salvo i dati grezzi ospitati su scratch:
`simulation_raw.pickle` (A11, SHA verificato prima dell'unpickling), le due
finestre NPZ Sara/iPSC (copie incluse, SHA nel manifest) e la registrazione
UTSA A02 (letta solo se presente; altrimenti stato `pending`).

## Un comando

Dalla radice del pacchetto estratto:

```bash
bash project/benchmark_rilevatori_20261020_v1/hpc/submit_pilot.sh \
  /scratch1/fmanisi/tesi_automind/env_automind/bin/python
```

Lo script:

1. verifica `PROJECT_MANIFEST.json`, configurazione, soglie, casi e fixture;
2. crea `RUN_DIR` unico con `mktemp`;
3. copia l'intero bundle in `$RUN_DIR/bundle` (snapshot congelato) e lo
   verifica di nuovo **prima** di `sbatch`;
4. invia `job_pilot.slurm` con partizione `ulow`, 4 CPU, 16 GB, 12 ore;
5. il job riesegue la verifica, usa 4 processi indipendenti con BLAS a un
   thread, salva stato e log per caso e archivia sempre il run nel trap.

## Risultati

Nel `RUN_DIR`:

- `SUMMARY.json`: stato complessivo (`complete`, `partial`, `error`), casi
  richiesti, casi pendenti/errore;
- `HPC_METRICS.json` e `HPC_METRICS.csv`: TP/FP/FN, intervalli bootstrap per
  registrazione e ANY-flag con Wilson per le famiglie nuisance;
- `cases/<id>/result.json`, `status.json`, `arrays.npz`, `worker.log`;
- `gallery/APRI_QUI.html`: sei righe per caso selezionato;
- `cases/LEGACY_NULL_tonic/result.json` e `cases/LEGACY_NULL_single/result.json`:
  regressione end-to-end dei due controlli di sviluppo con lo stesso
  generatore e le stesse sorgenti congelate (attesi v4.2 0/0,
  ibrido 9/19, ufficiale 11/19, nuovi metodi 22/0 e 0/0). Una divergenza e'
  `legacy_regression_failed` e blocca lo stato complessivo; non e' un nuovo
  risultato scientifico ne' uno zero valido;
- `report_benchmark_rilevatori.tar.gz`: archivio del run (anche in caso di
  errore).

## Stato, errori, ripresa

Un input mancante (A11 o UTSA) produce `pending_missing_*`; una dipendenza
mancante o un errore numerico produce `error` con traceback nel log. Nessuno
dei due viene mai convertito in zero eventi. Se un caso richiesto fallisce, lo
stato complessivo e `partial` o `error`.

Per riprendere lo stesso run:

```bash
BUNDLE_ROOT="$RUN_DIR/bundle" RUN_DIR="$RUN_DIR" \
PYTHON_BIN=/scratch1/fmanisi/tesi_automind/env_automind/bin/python \
sbatch --export=ALL,BUNDLE_ROOT="$RUN_DIR/bundle",RUN_DIR="$RUN_DIR",\
PYTHON_BIN=/scratch1/fmanisi/tesi_automind/env_automind/bin/python \
  "$RUN_DIR/bundle/project/benchmark_rilevatori_20261020_v1/hpc/job_pilot.slurm"
```

I casi con `status=complete` vengono saltati solo se `RUN_IDENTITY.json`
(manifest, coorte, metodi, versioni) coincide esattamente. Un'identita diversa
viene rifiutata: usare una nuova `RUN_DIR`.

## Avvertenze scientifiche

v4.2 ha un budget nominale di falsi picchi al minuto; Poisson ha un alpha
ANY-flag per 120 s. Sono grandezze e punti operativi diversi: il confronto
empirico non dimostra potenza migliore a pari specificita e non introduce
nuove tarature. Le soglie sono congelate; la soglia Poisson base e vicina al
massimo del controllo tonico legacy, quindi la separazione e fragile. Gli
intervalli del pilota sono larghi. Il gate storico a due canali dell'ibrido e
mantenuto: i pacchetti monocanale chiari sono positivi e possono essere
penalizzati. A11 e un'uscita del simulatore, non dati Sara.
