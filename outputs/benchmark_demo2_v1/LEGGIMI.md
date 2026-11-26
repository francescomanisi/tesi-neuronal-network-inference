# Benchmark completo AutoMIND Demo 2

Questo pacchetto esegue un solo benchmark di 20 candidati sul riferimento
`example_raw_data.npz` gia presente sull'HPC. Il controllo di analisi e
preprocessing condiviso dall'utente e gia riuscito; il job verifica di nuovo
quel vettore soltanto come controllo immediato prima del campionamento.

## Primo passaggio per l'utente

Copia **il file ZIP intero** `benchmark_demo2_v1.zip` nella cartella HPC:

```text
/scratch1/fmanisi/automind_sara_test/
```

Puoi trascinarlo nel pannello SFTP di MobaXterm. Questo trasferimento e il primo
passaggio da fare; non serve modificare `demo2.py` o il NPZ corrente.

## Avvio, dopo aver verificato il trasferimento

Questo comando estrae il pacchetto in una directory nuova e sottomette un solo job.
E riportato qui per completezza operativa; nella conversazione procediamo un
passaggio alla volta.

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d benchmark_demo2_package_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e benchmark_demo2_v1.zip "$p"; bash "$p/benchmark_demo2_v1/avvia_benchmark_demo2.sh"'
```

Il job usa l'ambiente esistente `/scratch1/fmanisi/tesi_automind/env_automind`,
20 CPU, 40 GB e un limite di un'ora, come il lancio storico. Non specifica una
partizione: utilizza quella predefinita per l'account. Un eventuale rifiuto dello
scheduler viene riportato e non causa invii ripetuti.

Il launcher stampa l'ID del job e la nuova cartella sotto
`/scratch1/fmanisi/automind_sara_test/benchmark_riferimento/`.
Questi valori identificano il run: conservarli.

## Risultati

Alla fine del job nella sua cartella troverai:

- `REPORT.md`: sintesi leggibile degli esiti.
- `report_da_condividere.tar.gz`: report, tabelle, figure, codice installato
  rilevante e parti finali dei log. E il file da riportare nella conversazione.
- `tables/all_candidates.csv`: ogni candidato, seed, stato, quattro feature
  grezze/trasformate/standardizzate, distanze e durata.
- `tables/ranking_demo_finite.json`: distanza della demo per tutti i candidati
  con feature positive e finite, con gli arresti anticipati esplicitamente segnalati.
- `tables/ranking_complete_simulations.json`: classifica dei candidati valutabili
  con simulazione completa. Nessuna soglia arbitraria dichiara il fit scientificamente valido.
- `candidates/001/`, ..., `020/`: parametri con unita Brian, seed, log e pickle
  grezzi. Gli esiti sono salvati progressivamente, non soltanto a fine job.
- `provenance/`: ambiente, versioni, commit e modifiche del repository, sorgenti,
  parametri, codice del benchmark e checksum degli input.

I pickle delle simulazioni restano sull'HPC e permettono rianalisi successive.
Non sono inclusi nell'archivio leggero. Le cache Cython generate sono contenute
nella cartella di ciascun candidato; sono mantenute per eventuale diagnosi.

In caso di timeout o arresto forzato SLURM, il report finale potrebbe non essere
stato generato. Gli stati e i pickle gia scritti restano disponibili. Una volta
identificata la cartella del run, il report puo essere ricostruito in sola lettura
rispetto ai dati sperimentali e alle simulazioni:

```bash
/scratch1/fmanisi/tesi_automind/env_automind/bin/python CARTELLA_DEL_RUN/code/collect_report.py CARTELLA_DEL_RUN
```

Quel comando riassume quanto esiste; non fa inferenza o nuove simulazioni.
La cartella effettiva va presa dall'output del launcher, non inventata.

## Come leggere gli esiti

`completed_for_review` significa che il lavoro tecnico e terminato e ci sono
candidati valutabili: occorre ancora giudicare il fit. `completed_no_eligible_models`
significa che nessuna simulazione completa ha le quattro feature positive e finite.
`completed_with_errors` segnala errori tecnici in almeno un candidato. `failed`
indica un arresto di uno stadio generale; il traceback e conservato.

Exit code: 0 = completato per revisione; 2 = errore generale; 3 = nessun candidato
completo valutabile; 4 = errori in alcuni candidati; 5 = input cambiato durante il run.
Un exit code non zero puo far comparire `FAILED` in SLURM: consultare il report
per distinguere il motivo da un errore del simulatore.

Un candidato `early_stopped` e una simulazione interrotta dalla regola del modello;
`simulator_empty_return` indica l'assenza del dizionario di popolazione restituito,
che nella versione ufficiale puo seguire un'eccezione intercettata. Non confonderli
con una rete completa senza burst.

Il controllo conserva il ranking logaritmico del notebook e aggiunge due distanze
standardizzate solo come diagnostica. La resa qualitativa citata dagli autori
non e una soglia formale di accettazione del benchmark.

## Stato delle verifiche

Leggere `TEST_LOCALI.md` per la verifica locale del codice. La validazione scientifica
con posterior e simulatore reali richiede l'esecuzione sull'HPC. Non sono inclusi
nel pacchetto il posterior, il riferimento NPZ o l'ambiente AutoMIND.

Il programma non richiede download durante il job. `SHA256SUMS` e verificato prima
della sottomissione e nuovamente sul codice copiato nella cartella del run.
