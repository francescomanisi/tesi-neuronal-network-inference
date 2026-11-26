# Recupero del job147742: training completato, proseguire con inferenza e PPC

Nel report il job si ferma dopo circa44min per un errore del controllo del pool:
si chiamava .values() su una lista. Entrambi i fit sono completi (4D166 epoche,
5D195 epoche, criterio patience), non sono da rifare. Il CSV completo e stato
letto:1000000 righe,102541 valide;71593train,15444validation,15504test.
La causa registrata non e un conflitto con l'altro job o un timeout del training.

Questo ZIP corregge il pool e i grafici vuoti e recupera il run preciso:

    /scratch1/fmanisi/automind_sara_test/posterior_csv_altezza_v42/20261020T185155Z_4qwtgh0r

Crea un NUOVO run con codice corretto; copia soltanto split e modelli verificati
per hash, identita dei dati, configurazione e prior. Il vecchio run e in sola
lettura: nessuna modifica del codice, cancellazione di lock o sovrascrittura.
Controlla che147742 non sia in squeue. Se un fit manca o e cambiato, si ferma:
non passa automaticamente a un nuovo addestramento.

## Esperimento conservato

Questo e l'esperimento richiesto: si sfrutta il CSV di training degli autori
senza sostituire il suo rilevatore. v4.2 misura i dati sperimentali e serve al
confronto primario fra traccia reale e nuove simulazioni. Non rianalizza1024 raw.

| Fase | Procedura |
|---|---|
| Training | Tutte le righe valide del CSV originale; statistiche originali gia presenti |
| Posterior4 | IBI medio, CV degli IBI, larghezza media, offset medio |
| Posterior5 | Le stesse quattro piu burst_peak_fr_mean (altezza media dei picchi) |
| Dato sperimentale | Le stesse4/5 misure estratte con v4.2 invariato |
| Simulazioni | Parametri proposti dai nuovi posterior, simulatore AutoMIND invariato |
| Verifica | Reale e simulato misurati con v4.2; analisi originale come diagnostica aggiuntiva |

**Esperimento esplorativo con estrattori diversi.** Le statistiche originali del
training e quelle v4.2 non diventano equivalenti aumentando il numero di righe.
Il supporto numerico non prova questa equivalenza. Il report dichiara la
differenza e mostra i risultati, inclusi tutti i fallimenti. Questi due posterior
sono nuovi fit sul CSV; non sono il checkpoint ufficiale a4 ingressi riutilizzato
come se avesse un quinto ingresso. L'architettura NSF e ricostruita dal checkpoint;
il ciclo di training e codice di progetto, non una copia identica del training
completo degli autori. Prior28 parametri e simulatore restano quelli originali.

## Dati di training e controlli

Fonte HPC: /scratch1/fmanisi/automind_sara_test/training.zip,
file training/MK1_summary_training_all.csv, SHA fissato in JOB_ALTEZZA.json.
Lettura a blocchi dell'intero CSV: nessun head, nrows o limite1024.
Il numero realmente disponibile/accettato e calcolato dal job e non presunto.

Si controllano early_stop falso, durata200.1s, almeno3 burst,28 parametri finiti,
quattro statistiche temporali finite e nel dominio, altezza media finita >1e-6.
Non si escludono righe per statistiche morfologiche non usate nelle reti. Il QC
puo escludere righe: usare l'intero CSV non significa addestrare anche su NaN,
simulazioni interrotte o statistiche non calcolabili. I motivi sono censiti e
possono sovrapporsi. Nessuna sostituzione degli errori con zero.

Identiche righe per le due reti, split70/15/15 deterministico per gruppo di
parametri fisici (stesso circuito non attraversa train/validation/test).
Minimi300/50/50, altrimenti stop esplicito. Lo scaler e stimato SOLO sul train;
log10 delle4/5 statistiche, senza normalizzare ogni traccia al proprio massimo.
Adam5e-4, batch256, max200 epoche, pazienza20; migliori pesi della validation
e checkpoint completo di rete, optimizer e generatori casuali. Checkpoint e
staging vengono riusati solo se hash, dati e configurazione coincidono.
Lo staging incompleto non diventa un training valido e resta in staging_attempts.

Altezza nel training = burst_peak_fr_mean gia nel CSV degli autori. Sul reale
e nel PPC = media aritmetica del rate in tutti i picchi ancorati da v4.2, non
voltaggio, massimo della registrazione o media dei soli kernel completi.
Il rate usa binning/smoothing originali. Per simulazioni e per dati reali si
mantengono tutte le serie registrate, incluse quelle silenti; nessun proxyMEA60.
Un neurone simulato e un canale MEA non sono unita fisicamente equivalenti:
il confronto dell'altezza e numerico, non una calibrazione dell'acquisizione.

## Confronto e risultati prodotti

Finestre Sara Glutamate e iPSC DIV20 gia usate, fissate per percorso/hash.
Per ogni rete/dato:4000 proposte accettate nel prior, selezione dei20 circuiti
con densita maggiore, ricetta Demo2. Non sono20 campioni posterior non selezionati.
2 reti x2 dati x20 circuiti =80 NUOVE simulazioni, semi appaiati per indice
candidato. Le reti possono proporre parametri differenti nonostante lo stesso seme.

Quattro gallerie Top10 nel layout Demo2: raster reale/simulato, rate su scala
comune e scale proprie, finestra200.1s, primo evento completo dopo60s e zoom60-80s.
Graduatoria primaria identica per i due bracci:

    D5 = somma_j |log10(s_sim,j) - log10(s_reale,j)|, j =5 statistiche

D4 temporale e relativo rango conservati separatamente. Pesi uguali sui
log-errori sono una scelta esplorativa, non una stima delle incertezze.
Il confronto di altezza e statistiche include tutti i candidati, non solo il migliore.
I Top10 non misurano la calibrazione del posterior o l'accuratezza dei parametri.

- APRI_QUI.html: indice, stato del job, righe del CSV, supporto e quattro gallerie.
- CENSIMENTO_TRAINING.csv: righe lette/accettate e motivi di esclusione.
- TUTTI_ESITI.csv: tutti gli80 slot, D4/D5, rapporto altezza simulata/reale.
- RIFERIMENTI_COMUNI.csv: diagnostica con entrambi gli estrattori.
- TRANSITORIO.csv: n eventi, IBI, CV, altezza media/mediana su0-200.1s e20-200.1s.

Il controllo dopo20s e SOLO diagnostico: non cambia training, ingresso o ranking.
Con meno di due intervalli il CV resta mancante; non diventa artificialmente zero.
Altezza simile non garantisce morfologia simile o ritmo irregolare persistente.

## Avvio del recupero HPC

Caricare posterior_csv_altezza_v42_fix1.zip nella cartella base, poi:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n posterior_csv_altezza_v42_fix1.zip -d posterior_csv_altezza_v42_fix1
bash posterior_csv_altezza_v42_fix1/avvia_recupero.sh
```

Il launcher verifica ZIP di training, colonne, file reali e prior; rifiuta
duplicati con nome csv_alt_fix e crea uno snapshot nuovo e separato.
Slurm ulow16CPU64GB, limite12ore; nessuna installazione o training sul login node.
Training scientifico saltato: si eseguono ingresso sperimentale, inferenza,
80 simulazioni e report. Il limite12ore non e una stima della durata.
Usa l'ambiente /scratch1/fmanisi/tesi_automind/env_automind, sbi0.22.0 e i percorsi
dei dati gia utilizzati. Un file mancante o modificato produce un errore esplicito.
I controlli reali Torch/sbi e il rendering PNG vengono eseguiti nel job prima del fit.

Conservare sul cluster RUN/models/csv4_v42/ e RUN/models/csv5_v42/:
posterior.pickle, density_estimator.pickle, transform.json e manifest di verifica.
I checkpoint di training restano nel run precedente. TRAINING_RECUPERATO.json
documenta sorgente e file copiati nella nuova cartella.
Il piccolo report scaricabile esclude pesi grandi/raw e si chiama
**report_csv_altezza_v42_fix.tar.gz**; il percorso esatto viene stampato al lancio.

Ripresa dal codice del run stesso, dopo aver verificato che il job sia finito:

```bash
bash /percorso/del/run/code/avvia_confronto.sh --resume /percorso/del/run
```

Non rimuovere lock di job attivi. I pacchetti precedenti restano separati.
I test locali verificano il codice su fixture; training e simulazioni reali
richiedono HPC e non sono risultati gia ottenuti sul PC.
