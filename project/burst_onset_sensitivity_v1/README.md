# Analisi di sensibilità per l’allineamento dei burst

Il pacchetto legge i rate di popolazione e i picchi rilevati nei run esistenti. I risultati vengono scritti in una cartella nuova. La dipendenza scientifica è NumPy. Il protocollo incluso nel pacchetto fissa i criteri prima della rianalisi.

Carica `burst_onset_sensitivity_v1.zip` in `/scratch1/fmanisi/automind_sara_test` e incolla su Aries:

```bash
cd /scratch1/fmanisi/automind_sara_test
pkg=$(mktemp -d burst_onset_pkg_XXXXXX)
/scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e burst_onset_sensitivity_v1.zip "$pkg"
bash "$pkg/burst_onset_sensitivity_v1/avvia_aries.sh"
```

Il comando stampa il job e il percorso di `report_burst_onset.tar.gz`. L'inventario viene prodotto subito. Il job cerca il riferimento storico, il round mirato, il multi-seme, il round locale, l’adattamento, il PPC 4+3, il PPC NSF originale e l’esplorazione morfologica. Per altri run dello stesso protocollo con `rate_trace.npz` e picchi storici, aggiungi `--extra "nome=/percorso/assoluto/del/run"`. Per correggere i percorsi di un run spostato usa `--override "nome=/percorso/assoluto/del/run"`. I nomi ammessi si trovano in `run_audit.py`. Non applicare il confronto storico T/S a registrazioni con unità, finestre o estrazione differenti.

`summary.json` restituisce i conteggi separati per dataset, le diagnosi per epoca e i confronti appaiati. `archived_cohort_sensitivity` limita il confronto ai casi con entrambi gli score storici archiviati e traccia rileggibile. Prima di interpretare i conteggi, controlla la corrispondenza con i 1.771 casi e la riproduzione di S. `reference.json`, `reference_profiles.npz`, `tasks.jsonl` ed `epochs.jsonl` conservano i risultati dettagliati.

I ritardi sono calcolati per le epoche con finestra storica disponibile e inizio stimabile. Le epoche ambigue hanno un motivo di esclusione. Una baseline storica sopra il 20% del picco è un indicatore indiretto. Per S si riusano le scale storiche, compresi i quattro termini spettrali. Il confronto con la soglia 1 nel ramo all’inizio è un’analisi di sensibilità perché le finestre temporali hanno un nuovo punto zero.
