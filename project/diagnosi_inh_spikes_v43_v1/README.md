# Diagnosi isolata del blocco inh_spikes — AutoMIND v4.3

Il report della ripresa148392 NON contiene ancora un posterior adattato:
la coorte si ferma su riga_0833971 prima del training. Il messaggio Brian2
indica inh_spikes, ma il wrapper degli autori stampa solo l’eccezione esterna.
Questo controllo registra la catena completa prima che il wrapper la catturi.
Non attribuisce il guasto a un numero insufficiente di neuroni o al compilatore
senza evidenza; non classifica l’errore come assenza di burst.

## Avvio

Caricare diagnosi_inh_spikes_v43_v1.zip in /scratch1/fmanisi/automind_sara_test:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n diagnosi_inh_spikes_v43_v1.zip
bash diagnosi_inh_spikes_v43_v1/avvia_diagnosi.sh
```

Viene inviato UN job ulow,1CPU16GB, limite1ora. Il limite non è una stima.
Esegue soltanto riga_0833971, con gli stessi parametri e semi originali,
il medesimo worker e il medesimo simulatore. Non avvia la coorte restante,
nessun training o PPC. Non installa o aggiorna pacchetti.

Il lanciatore verifica i57sorgenti e il piano originale, i metadati del caso,
assenza di job duplicati o ripresa generale attiva. Congela il codice diagnostico.
La simulazione viene eseguita in una cartella separata con cacheCython nuova;
la cacheArviZ è privata per processo, con lo stesso hook già verificato.
Il vecchio raw vuoto non viene cancellato né riutilizzato in questo controllo.
I file del vecchio caso vengono verificati per hash prima e dopo.

Il tracing osserva soltanto il frame del runner degli autori: non sostituisce
funzioni del modello, non cambia prior, equazioni, parametri o semi.
Sono salvati traceback completo, sorgenti delle due funzioni coinvolte,
versioni, Npop/NE/NI e definizione dei monitor. Il worker conserva i controlli
originali sull’identità e i casi già misurati nel run precedente restano invariati.

## Cosa scaricare

Alla fine scaricare il percorso stampato dal lanciatore:

report_diagnosi_inh_spikes_v43.tar.gz

Contiene RESULT.json, worker.log, CAPTURED.json e SWALLOWED_EXCEPTION.txt se
il runner intercetta un errore. Sono incluse anche le eccezioni intermedie
numerate: il file senza numero contiene l’ultima catena catturata.
MONITOR_CONTEXT.json riporta dimensioni della rete e record_defs; i dati di
ambiente e il sorgente installato aiutano a interpretare il vero errore.

Se il caso riesce con cache nuova, il report lo dichiara come singolo worker
completato: NON significa che il posterior sia stato addestrato o che tutti
i casi rimanenti siano risolti. Il raw di quella prova resta nella cartella
HPC diagnostica per un eventuale riuso verificato; non viene copiato nel run originale.
Se fallisce, il report permette di correggere la causa senza rilanciare1350casi.

Il report è leggero: esclude raw/pickle/NPZ, pesi, cache e archivi annidati.
Timeout e segnali fermano il gruppo del solo worker diagnostico. Anche gli
errori iniziali del controller producono un report quando la cartella è scrivibile.
Non cancellare cartelle o lock originali per far partire la prova.

## Verifica locale

Otto test esercitano la cattura di eccezioni concatenate anche se assorbite,
immutabilità dei parametri e del caso originale, controllo sorgenti/piano,
workerPython reale con exitnonzero/timeout, isolamento cache, launcherSlurm
simulato e report senza dati grandi o archivi annidati, anche su errore iniziale.
Non sono stati eseguiti Brian2/AutoMIND né inviiHPC in locale: il traceback
originale del caso sarà ottenuto dal job sul cluster.
