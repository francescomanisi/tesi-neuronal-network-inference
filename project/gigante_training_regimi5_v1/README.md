# Gigante: training 5D su altri regimi e descrittori della forma

Il generatore C rimane invariato. Si amplia il prior dei quattro parametri
precedenti e si rende libero anche tau_E. I range sono scelte esplorative di
progetto, non intervalli fisiologici validati o stabiliti dal professore.

8192 configurazioni IID nuove: 6144 training, 1024 validation, 1024 test.
Le simulazioni silenti o toniche restano nel dataset, con flag per le statistiche
non disponibili. I vecchi 4096 circuiti, a tau_E fisso, non vengono aggiunti a
questo campione 5D. Gli errori tecnici fermano la pipeline.

Due posterior vengono addestrati da zero sugli stessi dati e split:
- base18: le 18 statistiche precedenti;
- forma37: le stesse 18 più 19 punti dell'inviluppo mediano degli episodi,
  sopra baseline, normalizzato per la propria altezza, in fase relativa.

Durata e altezza sono già presenti nelle 18 statistiche. Il profilo aggiunto
descrive la distribuzione temporale del rate all'interno dell'episodio.
Le figure conservano i tempi fisici: non vengono stirate per renderle simili.
Tre inizializzazioni per braccio (sei fit), miscela uniforme senza scegliere il
seed migliore. Scaler solo sul training, checkpoint scelto dalla validation.

## Avvio HPC

Caricare questo ZIP in /scratch1/fmanisi/automind_sara_test, poi:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n gigante_training_regimi5_v1.zip
bash gigante_training_regimi5_v1/avvia_training.sh
```

Serve il vecchio run scaling completo indicato in PROTOCOLLO.json, con dataset
e tre checkpoint originali. Un percorso diverso può essere passato come unico
argomento ad avvia_training.sh. Input, codice e pesi baseline sono congelati nel
nuovo run prima di sbatch. Nessuna installazione: usa l'ambiente Gigante esistente.
8 CPU, 16 GB, partizione ulow, limite 6 ore. Non avviare due copie per accelerarlo.

Il controllo numerico preliminare (72 C) confronta passo dimezzato e calcolo
exact. Se segnala differenze, produce needs_numerical_review e non lancia il
training grande. Il filtro è conservativo, non una prova universale di convergenza.

Budget massimo: 8192 dataset +72 numeriche +704 PPC sintetiche +432 PPC reali
=9400 simulazioni C e sei fit. Sono 8192 configurazioni distinte nel dataset,
non 9400 circuiti di training. Tempi da misurare sul nodo; il limite non è una stima.

A fine job scaricare dal percorso stampato:
report_gigante_training_regimi5.tar.gz, estrarlo e aprire APRI_QUI.html.
Per riprendere lo stesso run dopo interruzione:

```bash
bash gigante_training_regimi5_v1/riprendi_training.sh /percorso/esatto/del/run
```

Le cache verificate evitano nuove simulazioni già completate. Un fit interrotto
prima di salvarsi viene rifatto. Un run già attivo è protetto da lock.

## Cosa viene confrontato

Audit sui 1024 test IID: NLL, copertura marginale con Wilson, larghezza degli
intervalli, errore mediano rispetto al prior, ranghi e campioni vicini ai bordi.
Nessuna espansione degli intervalli. La copertura non è accuratezza biologica.

PPC sintetico: primi otto test IID e primi otto altri test con forma/CV disponibile,
aggregati separati, confronto con prior e nuove repliche ai parametri veri.
PPC reale: Sara Glutamate e iPSC DIV20, tre bracci (vecchio 4D, nuovo base18,
nuovo forma37), nove draw bilanciati fra i fit e due semi per draw.
Per ciascun ingresso sono mostrati tutti i 18 replicati in ordine e Top10
separate. Un solo valutatore comune usa lo scaler del nuovo training per tutti
i bracci; D37, D18 e distanza del profilo sono pubblicate separatamente.
Se non c'è un episodio completo, la distanza del profilo è n.d., non zero.

Finestre reali e gain sono congelati dal pilota precedente. Il gain1 conserva
Hz/canale; gli altri tre gain sono diagnostici di forma e impongono una scala
di ampiezza. Non convalidano l'ampiezza biologica. Elettrodi e neuroni non sono
intercambiabili. Questi reali sono casi di sviluppo, non test indipendenti.
Il rilevatore di questo modello è quello di episodi nel rate: non è v4.3.
Un controllo OOD rispetto a training/validation è mostrato per ogni braccio.

Il nuovo posterior può trovare meglio forme già accessibili al generatore;
non crea dinamiche che il modello non può produrre. Il test tecnico locale
con 96 coppie e otto epoch non misura la qualità del training scientifico.

Engine e helper originali sono copiati con verifica SHA256. Il manifest del
pacchetto protegge sorgenti, input e script LF. Il codice non invia messaggi,
non installa dipendenze e non modifica i progetti precedenti.
