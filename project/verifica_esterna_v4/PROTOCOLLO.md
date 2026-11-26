# Verifica esterna della v4 su dati UTSA aggiuntivi gia' presenti sull'HPC

Stato: verifica su dati aggiuntivi disponibili, NON la validazione sui nuovi organoidi
Crt-Crt (Organoid2-6) attesi da Sara. Nessun training, posterior o simulazione. Nessuna
identita' o condizione biologica dedotta dai nomi di file o cartelle: i nomi sono riportati
come testo, non come etichette.

## Rilevatore
v4 CONGELATO: `detector_v4.py` e `detector_v2.py` byte-identici al job 144936 (hash in
FROZEN_SOURCES.json). Configurazione invariata: inviluppo a 0.3 s, 100 surrogate,
0.1 falsi/min. Le soglie non si toccano dopo aver visto le annotazioni.

## Inventario (sola lettura delle sorgenti)
Radici di ricerca: /scratch1/fmanisi/automind_sara_test, piu' eventuali argomenti di avvia.sh.
- Registrazione SpiQ: una cartella con `meta.toml` e `SPK/spk_*.txt`.
- ZIP: si elencano i membri; le registrazioni SpiQ contenute vengono estratte in una copia nella
  cartella del job (protezione da percorsi fuori cartella; `__MACOSX` e `._*` ignorati; limite
  5 GB non compressi per ZIP). L'archivio originale non viene modificato.
- File .h5: solo elencati. Servirebbe SpiQ per estrarre gli spike: fuori ambito.
- Cartelle saltate (output dei job precedenti, pacchetti, cache): elencate nel rapporto.

## Esclusioni, fissate prima dei risultati
1. **Sviluppo:** gli SPK coincidono per hash con una delle 8 registrazioni di sviluppo
   (input.json del job 144846). Basta anche un solo file SPK in comune, esclusi i file vuoti.
   Esclusione anche per stesso nome di cartella con contenuto diverso (prudenza).
2. **Duplicato:** SPK identici a una registrazione gia' inventariata; si tiene la prima in
   ordine di percorso.
3. **Lettura/QC:** meta.toml illeggibile, durata incoerente, SPK non conformi (colonne, tempi
   fuori da [0, durata), problemi spiq_io).
4. **Idoneita':** durata >= 120 s, canali con spike >= 8, spike totali >= 100.
Segnalazione non escludente: ultimo spike prima di meta' durata (possibile problema di unita').

## Elaborazione
- v4 sulle registrazioni idonee, in ordine di percorso, fino a 40 (le altre "non elaborate:
  limite"). Errori per registrazione registrati, l'elaborazione continua.
- Campione di verifica: fino a 10 registrazioni elaborate. Ordine casuale con seed 20261013,
  a rotazione fra gruppi di origine (ZIP o cartella di primo livello), per non concentrarsi su
  una sola fonte.
- 2 finestre da 20 s per registrazione: partenze casuali (seed) multiple di 10 s in
  [20, durata - 40], distanza >= 40 s. Le finestre sono scelte SENZA usare le rilevazioni.
- Pannelli ciechi X01..: rate di popolazione calcolato dagli spike (bin 1 ms, gaussiana 5 ms,
  spike/s per canale; NON e' il rate AutoMIND congelato), raster, canali attivi per 100 ms.
  Ordine casuale, mappa in SIGILLATO_aprire_dopo_annotazione insieme ai risultati v4.

## Criterio di verifica, fissato prima delle annotazioni
Matching come per le U (0.3 s per gli intervalli, categorie separate, bordi e incerti a parte).
La v4 generalizza a questi dati se:
- trova >= 85% dei burst annotati interni;
- extra interni <= 0.2 al minuto di finestre annotate;
- calibrazione <= 0.15 falsi/min in ogni registrazione elaborata.
Se fallisce si documenta per tipo di registrazione; nessun ritocco sulle stesse finestre.

## Limiti
- Possibile parentela con lo stesso organoide o la stessa sessione: non verificabile dai soli
  file. Va chiarita con Sara.
- Un annotatore. Durate dei burst non verificate.
- Le statistiche v4 non sono feature AutoMIND.
