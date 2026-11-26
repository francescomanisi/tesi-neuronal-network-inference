# Confronto fedele agli autori: prerequisito e piano

## Correzione v2

Ricerca limitata a base (solo file al primo livello), demo2_data,
discovered_posterior_samples e repo/datasets, repo/configs, repo/config.
Massimo 5000 voci e profondita 3-4; una ricerca limitata senza risultati NON prova
l'assenza di configurazioni altrove. Non attraversa tutte le vecchie simulazioni.
Cinque processi separati (ricerca, posterior, prior, parametri, API), ciascuno con
limite 150 secondi. I metadati scientifici gia disponibili sono salvati anche
quando una fase successiva fallisce. Stato atomico e archivio progressivo.
Il timeout restituisce 124, gli errori 1; zero richiede cinque fasi completate.
USR1 prima del limite Slurm permette di chiudere e confezionare il rapporto.
Un SIGKILL non e intercettabile: in quel caso resta l'ultimo archivio progressivo,
da interpretare insieme allo stato Slurm, non come risultato completo.
Il limite Slurm resta 20 minuti; non abbiamo soltanto aumentato il tempo.

Questo pacchetto fa SOLO un audit in lettura. Non addestra e non genera figure.
Usa l'ambiente HPC esistente; salva configurazioni scientifiche e struttura dei
checkpoint gia usati. Nessun input viene modificato. Verificare exit_code.txt e
audit.json: il completamento dello scheduler non certifica la validita scientifica.

## Contratto del prossimo esperimento

1. Controllo primario: caricare il checkpoint ufficiale 5065886_posterior.pickle
   senza riaddestrarlo; registrare hash, prior e trasformazioni degli input.
2. Esperimento: 28 parametri fisici, sei statistiche condizionanti (quattro
   temporali originali + burst_mean_fr_mean e burst_numsubpeaks_mean). Non sono
   due nuovi parametri del circuito. Il primo descrittore e un rapporto medio/picco,
   non una misura di ampiezza assoluta. Confermare definizioni nel codice originale.
3. Recuperare la configurazione associata al checkpoint. Il codice ufficiale
   train_NPE usa cfg e sigmoid_theta: non sostituirlo con una MAF di default.
   Conservare trasformazioni theta e preprocessing degli autori. Passare da 4 a 6
   ingressi richiede una rete compatibile; non dichiarare un fine-tuning dei pesi
   se si esegue invece un nuovo training secondo la stessa ricetta.
4. Verificare dataset, filtri, split e metadati di analisi; se non documentati,
   dichiarare l'incertezza e risolverla prima di chiamare il training una replica.
   La presenza di config in un archivio non prova che abbia prodotto il checkpoint.
5. Congelare segnale di riferimento, finestra, preprocessing, durata e analisi
   delle simulazioni. Separare replica letterale Demo 2 e PPC armonizzato: non
   mescolare target a 250 s con target a 200.1 s senza dichiarazione.
6. Per confronto di metodo, usare stesso budget di candidati, stessa regola di
   selezione e semi accoppiati. Il notebook usa oversample_factor=200 e seleziona
   campioni ad alta densita: distinguerlo dal campionamento PPC non selezionato.
   Ripetere piu circuiti con piu semi; confrontare distribuzioni e fallimenti,
   non soltanto il circuito migliore. Soglie e metriche definite prima dei risultati.
7. Confrontare tempi e curve normalizzate, sottopicchi, salita/discesa e plateau;
   non affermare fit assoluto dell'ampiezza senza modello di osservazione.
   Riservare heldout e non adattare soglie per favorire il risultato.

## Evidenza disponibile

La precedente variante a quattro era riaddestrata da noi: non e il checkpoint
ufficiale. Il PPC precedente costituisce un esperimento esplorativo distinto.
Non e ancora dimostrato un miglioramento generale della morfologia.
training.zip contiene solo training/MK1_summary_training_all.csv.
La README ufficiale indica configurazioni nei discovered_posterior_samples ZIP.
Il dataset senza corrispondenze su sei descrittori non prova impossibilita del fit.
UTSA resta fuori da questo esperimento.

## Fonti

- https://github.com/mackelab/automind/tree/43dceb5c4ca8cdada7a6d9014ebdf7697a599c53
- https://github.com/mackelab/automind/blob/43dceb5c4ca8cdada7a6d9014ebdf7697a599c53/datasets/README.md
- https://figshare.com/s/3f1467f8fb0f328aed16

Fonte ufficiale scaricata in work/automind_official_alignment del workspace.
Passo successivo: esaminare audit.json e risolvere provenienza della ricetta;
solo dopo produrre il job training+PPC. Nessun addestramento parte da questo ZIP.
