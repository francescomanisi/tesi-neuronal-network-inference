# Prova PPC morfologica sui posterior gia addestrati

Riusa il run 143760, senza training e senza scrivere nella cartella originale.
20 circuiti per modello: prime 20 righe dei campioni posterior gia esportati,
senza ordinamento per fit. Un seme per circuito; stessi semi tra modelli.
200.1 secondi per simulazione; analisi e QC congelati, seed analisi 20241121.
Si tratta di un pilot su un target, non di validazione multiseed.

Caricare ppc_morfologico_v1.zip in /scratch1/fmanisi/automind_sara_test.
Lanciare dalla shell HPC:

```bash
cd /scratch1/fmanisi/automind_sara_test && bash -c 'set -euo pipefail; p=$(mktemp -d ppc_package_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e ppc_morfologico_v1.zip "$p"; bash "$p/ppc_morfologico_v1/avvia.sh"'
```

La shell stampa job ID, cartella e percorso report da scaricare.
Per la coda: squeue -u fmanisi. Scaricare report_ppc_morfologico_da_condividere.tar.gz
dalla nuova cartella, NON il vecchio rapporto di training.

8 CPU, 40 GB, 2 ore richieste. Ogni variante ha timeout GNU di 3300 secondi
con terminazione dei processi del gruppo; rimane margine per grafici e report.
Uno stop forzato del nodo puo impedire il report: in quel caso conservare log
SLURM e cartella. Nessun rilancio sovrascrive risultati precedenti.

Metriche: sei feature, RMSE del profilo normalizzato, differenze di coda,
occupancy80, durata sopra meta picco e larghezza. Le soglie QC sono quelle
gia congelate, descrittive e non validate biologicamente. Le esclusioni sono
sempre riportate su denominatore 20. I grafici delle curve includono solo profili
QC confrontabili; tutti gli altri candidati restano visibili nelle griglie.

Le ampiezze native sperimentali e simulate non sono direttamente confrontabili.
Un esito positivo richiedera ripetizioni con altri semi prima di affermare robustezza.
