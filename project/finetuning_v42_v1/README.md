# Fine tuning del posterior ufficiale per v4.2

Tre bracci, tutti con **quattro ingressi** (IBI medio, CV degli IBI, larghezza media e offset medio):

| Braccio | Pesi iniziali | Rilevatore per il bersaglio e la verifica |
|---|---|---|
| official | checkpoint ufficiale invariato; zero epoche | originale AutoMIND |
| fresh_v42 | inizializzazione casuale | v4.2 |
| finetuned_v42 | copia esatta del checkpoint ufficiale, poi aggiornata | v4.2 |

Il fine tuning NON traduce le statistiche originali in statistiche nuove. Addestra direttamente la densita condizionata con coppie **theta noto, statistiche v4.2 della sua simulazione**. Tutti i pesi della copia possono essere aggiornati. Il file ufficiale, il prior e il simulatore non vengono modificati.

## Dati e confronto controllato

Si riaprono tutte le 1024 tracce grezze del pilota precedente, incluse quelle che il vecchio QC v4.2 aveva escluso. Si ricostruiscono i parametri di ogni riga dal pool originale fissato per hash e si confrontano fisica, unita e semi con il raw. Nessuna nuova simulazione del training viene generata automaticamente.

L'osservazione e identica per i due estrattori: tutte le unita eccitatorie native salvate, senza raggruppamento in 60 canali. Il rate usa lo stesso formato in campioni a 25 kHz; un controllo verifica che le due tracce di rate coincidano numericamente. Le formule dei quattro descrittori sono quelle congelate nei pacchetti precedenti.

La coorte comune e quella della prova altezza v2: almeno tre picchi e cinque descrittori calcolabili in entrambi i metodi. L'altezza viene salvata come diagnostica/QC, **mai passata come quinto ingresso** in questo esperimento. I due fit v4.2 usano esattamente le stesse righe e gli stessi split. Minimi 300 train, 50 validation, 50 test; altrimenti il job si ferma con il censimento, senza modificare le soglie.

Si conserva il preprocessing originale del checkpoint: ordine delle feature, limiti, log10 e **funzione di standardizzazione salvata**, senza ricalcolarla sui dati del pilota o su Sara. Anche la rete fresh usa questa stessa funzione. Non vengono inseriti numeri normalizzati in un sistema diverso da quello atteso dai pesi ufficiali. Una prova autentica del checkpoint verifica copia, densita e architettura prima di elaborare i 1024 raw.

L'architettura fresh viene confrontata con la rete reale: moduli, dimensioni dei tensori, maschere e costanti delle spline. Se non corrispondono, il job si ferma. Il fine tuning copia la rete realmente salvata, non una sua ricostruzione approssimata.

## Addestramento e ripresa

Fresh e fine tuning hanno lo stesso seme, Adam con learning rate 0.0001, batch 128, massimo 200 epoche e pazienza 30 sulla validation. Il controllo ufficiale fa zero aggiornamenti. Il test non seleziona i pesi.

Il modello iniziale e incluso fra i candidati della validation. Se nessun aggiornamento lo migliora, viene ripristinato e il report dichiara **nessun miglioramento**, con `weights_changed=False` per il fine tuning. Il tempo esaurito non e presentato come convergenza. I checkpoint atomici salvano modello, ottimizzatore e stati casuali a ogni epoca completa.

La ripresa verifica codice, dati, scaler, prior, file dei modelli e artefatti PPC. Nessun raw o checkpoint delle cartelle sorgenti viene sovrascritto. Il file ufficiale e verificato per SHA256 all'inizio e alla fine.

## Nuove simulazioni e figure

Sulle stesse finestre Sara Glutamate e iPSC DIV20 dei confronti precedenti, per ogni braccio si selezionano 20 candidati ad alta densita fra 4000 proposte nel supporto del prior. Sono rappresentanti selezionati, non 20 campioni posterior non selezionati.

Si eseguono **120 nuove simulazioni**: 3 bracci x 2 bersagli x 20 candidati. Viene usata la seconda coppia di semi predichiarata; i numeri dei semi sono appaiati per indice fra i bracci, mentre i circuiti inferiti possono essere diversi. Ogni simulazione viene misurata con entrambi gli estrattori. Non si richiede coincidenza di fase con la registrazione.

Il report `APRI_QUI.html` contiene sei gallerie Top10 nel layout Demo2: raster simulato e reale, rate su scala comune e propria, finestra intera, primo evento completo dopo60s e zoom fisso60-80s. Gli assi mantengono tempi e ampiezze originali.

La classifica principale D4 usa le quattro statistiche sull'intera finestra di200.1s. L'altezza e D5 sono solo diagnostiche. **Il CV dopo i primi20s** e calcolato separatamente, con la stessa regola sul reale e sul simulato e per entrambi gli estrattori; non influenza training o classifica. Con meno di due intervalli rimane mancante, non viene trasformato in zero.

Le NLL di fresh e fine tuning sono confrontabili perche usano gli stessi ingressi v4.2 e le stesse coordinate. La NLL del controllo usa invece le misure originali: non ordina i tre metodi sullo stesso problema. Analogamente, i D4 interni del controllo e dei due bracci v4.2 hanno bersagli numerici diversi; per confrontarli usare le colonne a riferimento comune.

`TUTTI_ESITI.csv` censisce tutti i120posti previsti. `RIFERIMENTI_COMUNI.csv` confronta ogni candidato con il medesimo reale in ciascun sistema di misura, riportando anche il CV dopo20s. `CENSIMENTO_TRAINING.csv` mostra tutte le esclusioni. I metadati dei modelli riportano perdita iniziale/finale, epoche, provenienza e cambiamento effettivo dei pesi.

## Limiti di interpretazione

Questa e una prova pilota su una coorte gia selezionata dal QC originale, non un adattamento verificato su tutto il prior. I test sono esclusi da questi due fit, **ma gli stessi parametri potrebbero essere gia presenti nel pretraining del checkpoint ufficiale**. Non sono quindi una prova indipendente della sua generalizzazione o calibrazione globale.

Un miglioramento della validation o della Top10 non certifica automaticamente una posterior corretta. I PPC selezionati non sostituiscono controlli di calibrazione su nuove simulazioni note. Un solo fit per metodo e un solo seme per candidato non stimano robustamente tutta l'incertezza dell'esperimento.

Il gate di supporto si riferisce al **pool pilota comune**, non al milione di simulazioni degli autori. Un bersaglio lontano dal piccolo pool viene segnalato come esplorativo; da questo non si puo concludere che sia fuori dall'intero training ufficiale. Gate non valutabile, densita non finite e guasti tecnici non vengono presentati come successi.

Il fine tuning puo cambiare i circuiti proposti, ma non aggiunge dinamiche al simulatore. Se il modello/prior non contiene circuiti adatti, o i quattro descrittori perdono informazioni importanti, non garantisce un recupero di irregolarita o morfologia. L'altezza per neurone simulato e quella per canale MEA non sono una calibrazione fisica equivalente.

## Avvio sull'HPC

Caricare `finetuning_v42_v1.zip` in `/scratch1/fmanisi/automind_sara_test`, quindi:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n finetuning_v42_v1.zip -d finetuning_v42_v1
bash finetuning_v42_v1/avvia_confronto.sh
```

Estrarre in una cartella nuova senza mescolare versioni. Il launcher rifiuta un secondo job `ft_v42` gia attivo/in coda e stampa il percorso di `report_finetuning_v42.tar.gz` da scaricare alla fine. E separato dal precedente esperimento sull'altezza.

Richiede i percorsi HPC gia usati: raw del pilota `20261017T005543Z_US3Wht`, relativi raw B riusati, staging NSF originale, checkpoint/prior/MK1 e file reali del job146611. Se manca un ingresso, viene segnalato; nessun ripiego scientifico. Il job non installa dipendenze e non esegue training sul nodo di login.

Allocazione ulow,16CPU,64GB, limite12ore. La durata totale resta da misurare. Se interrotto, il report resta parziale. Dopo aver verificato che il job sia finito, si puo riprendere con:

```bash
bash /percorso/del/run/code/avvia_confronto.sh --resume /percorso/del/run
```

Usare il codice dello stesso run. Non rimuovere manualmente lock senza verificare che non ci sia un processo attivo.

## Verifiche disponibili

I test locali verificano contratti, scaler, censimenti, filtri e gestione delle riprese/errori con fixture. Il controllo autentico torch/sbi/checkpoint e incluso per l'ambiente HPC. La preparazione sul PC non costituisce esecuzione del fine tuning o delle120simulazioni; i risultati scientifici non sono ancora disponibili.
