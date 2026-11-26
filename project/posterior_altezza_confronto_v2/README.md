# Confronto altezza e rilevatore, versione 2

Questo pacchetto sostituisce il job a due bracci `posterior_altezza_v1`, senza modificarlo.
Vengono addestrati **quattro posterior nuovi**, non riutilizzato il checkpoint ufficiale:

| Braccio | Rilevatore e misure | Ingresso |
|---|---|---|
| nsf4 | originale AutoMIND | IBI medio, CV, larghezza, offset |
| nsf5 | originale AutoMIND | le stesse quattro + altezza media dei picchi |
| v42_4 | v4.2 e ancoraggio congelato | quattro statistiche temporali |
| v42_5 | v4.2 e ancoraggio congelato | quattro statistiche + altezza |

## Cosa fa

1. Riapre **tutte le 1024 simulazioni grezze** del pilota, compresi i precedenti esiti senza burst o fuori dominio. I 320 raw riusati da B e i 704 nuovi restano nelle cartelle originali, in sola lettura. Non usa soltanto le 755 righe del vecchio training v4.2.
2. Verifica parametri fisici e semi rispetto al pool originale fissato per hash. Gli hash dei raw sono rilevati all'inizio di questa prova e ricontrollati dopo la lettura: non costituiscono una prova di identita storica dei byte.
3. Misura ogni traccia con entrambi gli estrattori sulle **stesse unita eccitatorie registrate**, senza raggruppamento in 60 canali. Applica lo stesso formato in campioni a 25 kHz prima del rate e controlla che il rate dei due metodi coincida. V4.2 trova gli eventi con i conteggi a 100 ms e misura sui picchi ancorati al rate ufficiale.
4. Tiene la **coorte comune** con tutte e cinque le misure valide e almeno tre picchi in entrambi i metodi. Mantiene gli split originali, verificati per hash dei 28 parametri. Le stesse righe entrano in tutti e quattro i fit. Minimi: 300 train, 50 validation, 50 test; se non bastano, si ferma con un censimento, senza nascondere esclusioni o generare nuovi circuiti.
5. Addestra quattro NSF con lo stesso budget, seme e architettura di base. Lo scaler viene stimato solo sul train del relativo estrattore. Adam, learning rate 0.0005, batch 256, massimo 200 epoche, pazienza 20; ripristina il modello migliore sulla validation. Salva un checkpoint completo a ogni epoca conclusa. Il limite di tempo non viene etichettato come convergenza.
6. Sulle stesse finestre Sara Glutamate e iPSC DIV20 misura gli ingressi con il rispettivo estrattore. Per ogni posterior/bersaglio produce 4000 proposte nel supporto fisico e tiene le 20 a densita maggiore (ricetta di selezione Demo2). **Questi non sono 20 campioni non selezionati dal posterior.**
7. Esegue **160 nuove simulazioni** (2 dati x 4 bracci x 20 candidati). Per indice candidato usa semi appaiati nei quattro bracci; i circuiti inferiti possono essere differenti. Il simulatore e il prior degli autori sono invariati. Ogni simulazione viene misurata da entrambi gli estrattori.
8. Crea otto gallerie Top10, con raster simulato e reale e i rispettivi rate nello stesso layout delle prime prove Demo2. Include la finestra intera, l'evento completo dopo 60 s, scale comuni/proprie e zoom 60-80 s. Le fasi delle due tracce non devono coincidere.

## Come leggere i risultati

`APRI_QUI.html` e l'indice principale; ogni galleria distingue chiaramente originale/v4.2 e quattro/cinque statistiche.
`TUTTI_ESITI.csv` contiene tutti i 160 posti previsti, anche se il job si ferma prima del training.
`CENSIMENTO_TRAINING.csv` contiene tutti i raw riaperti e le esclusioni per ciascun estrattore.
`RIFERIMENTI_COMUNI.csv` riporta ogni simulazione contro lo stesso bersaglio misurato con ciascuno dei due metodi: non confrontare D4 riferiti a due bersagli numerici diversi come se fossero la stessa metrica.

La classifica principale resta **D4 = somma dei quattro errori assoluti in log10**, per mantenere la stessa regola nei bracci con e senza altezza. D5 aggiunge l'errore in log10 dell'altezza; e riportata insieme al suo rango separato. Nessuna di queste distanze e una percentuale di accuratezza. Il rapporto altezza sim/reale vale 1 quando le due altezze numeriche coincidono.

Altezza significa **media del rate agli istanti di tutti i picchi ancorati**, non massimo della registrazione o media dei soli kernel completi. Il rate simulato e per neurone salvato, il reale per canale: non sono unita fisicamente equivalenti. Un fit numerico dell'altezza non prova la calibrazione del modello di osservazione MEA e non garantisce la forma del burst.

`supported` e un controllo empirico di vicinanza al train, non una validazione della posterior. Fuori supporto si continua solo a scopo diagnostico, con avviso rosso. Supporto non valutabile o densita non finite bloccano quel campionamento. Esiti legittimi senza burst vengono conservati; guasti tecnici producono un codice di errore e un report parziale.

## Limiti della prova

La nuova prova equa usa al massimo 1024 circuiti, **non le circa 100 mila righe originali** che lo ZIP precedente poteva usare. I raw pubblici dell'intero training non sono disponibili qui. Inoltre i 1024 erano gia stati selezionati da un pool con QC originale su sei statistiche; l'intersezione dei due estrattori aggiunge una selezione ulteriore. Il confronto riguarda questa coorte, non dimostra validita su tutto il prior o superiorita generale di un rilevatore. Un fit per braccio e un seme per candidato sono un pilota, non una misura robusta delle incertezze.

## Avvio sull'HPC

Caricare `posterior_altezza_confronto_v2.zip` in `/scratch1/fmanisi/automind_sara_test`, poi eseguire:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n posterior_altezza_confronto_v2.zip -d posterior_altezza_confronto_v2
bash posterior_altezza_confronto_v2/avvia_confronto.sh
```

Lo ZIP va estratto in una cartella nuova. Non unire versioni differenti e non cancellare quella precedente. Il launcher rifiuta un secondo job `altezza4br` gia in coda o attivo. Non avviare anche il vecchio `posterior_altezza_v1` per questo confronto.

Richiede gli stessi percorsi HPC delle prove precedenti: raw del pilota 20261017T005543Z_US3Wht, raw B riusati, pool NSF, MK1/prior e dati reali del job 146611. Se un file non esiste, il job lo segnala: nessun ripiego scientifico. Non installa pacchetti e non esegue simulazioni sul nodo di login.

Allocazione: partizione ulow, 16 CPU, 64 GB, limite 12 ore. Il tempo totale non e ancora misurato; comprende la rilettura dei raw, i quattro fit e il doppio delle simulazioni del confronto precedente. Il launcher stampa job ID, cartella run e percorso di `report_altezza_confronto.tar.gz` da scaricare.

Se il job termina prima di completare, il report resta **parziale**. Per riprendere, dopo aver controllato che il job sia finito, usare il codice copiato nella sua cartella:

```bash
bash /percorso/del/run/code/avvia_confronto.sh --resume /percorso/del/run
```

La ripresa verifica codice, ingressi e identita. Riusa le misure concluse e i fit completi; per i training interrotti recupera pesi, ottimizzatore e stati casuali dall'ultima epoca completa. I PPC conclusi con entrambi gli estrattori non vengono ripetuti. Non rimuovere manualmente i lock senza verificare il job.

## Verifiche

Il pacchetto contiene controlli SHA256/LF e test tecnici eseguiti anche nel job. Il test d'integrazione torch/sbi usa dati fittizi, due epoche e tutti e quattro gli ingressi: verifica l'interfaccia, non la qualita scientifica. L'esecuzione completa AutoMIND richiede l'ambiente HPC e non e stata eseguita sul PC durante la preparazione.
