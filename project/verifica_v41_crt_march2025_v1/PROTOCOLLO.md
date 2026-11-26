# Crt-Crt e March2025: verifica della v4.1 congelata

Due fasi indipendenti nello stesso job, nessun training/posterior/simulazione.

1. Crt-Crt: ricalcolo sulle otto tracce occupancy del job 144936, hash vincolati
   a INPUTS.json. Il conteggio >0 e preservato dal cache uint8; equivalenza
   occupancy verificata. Sono gli stessi dati di sviluppo Cr1395: regressione,
   non nuovi organoidi. Figure sull'intera durata e finestre 300–320/1200–1220 s.
2. March2025: inventario di sara_march2025.zip, lettura SpiQ SPK/meta.toml,
   durata da metadata; esclusione duplicati dei dati di sviluppo (job 144846),
   duplicati interni, timestamp invalidi, meno di 120 s/8 canali attivi/100 spike.
   Solo file SPK gia presenti: niente spike sorting dei file H5.
   Massimo 40 registrazioni, 10 per revisione, 2 finestre di 20 s ciascuna,
   seed 20261016. Campionamento indipendente dagli eventi rilevati, bilanciato
   per serie del nome, senza attribuire identita biologiche o condizioni.

March: pannelli anonimi con rate (spike/s/canale), raster degli spike e occupancy.
Annotare prima di aprire SIGILLATO. Dichiarare pannelli gia visti; non promettiamo
cecita per registrazioni gia esaminate. Segnalare eventi incerti, tagliati e
ambiguita burst doppio/sottopicco. Le annotazioni serviranno per matching eventi,
precisione/recall e analisi dei falsi positivi; il job non dimostra accuratezza
senza quelle annotazioni. Nessuna soglia ritoccata sui nuovi dati.

Il test dei surrogate e un controllo statistico, non una certificazione di assenza
di falsi positivi reali. Il trattamento dei bordi e la generalizzabilita restano
da verificare. Altri organoidi Crt-Crt non disponibili, non inclusi.

Un input vuoto, errore di lettura/elaborazione o errore figure produce esito
parziale/non riuscito. Archivio contiene codice, hash, log, inventario, risultati,
figure e scheda; esclude raw estratti. Risultati March sigillati solo per protocollo,
non criptati. Sorgenti mai modificate. Limite Slurm 6 ore, RAM 16 GB, 2 CPU.
