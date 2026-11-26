# Segnali piu semplici: due ingressi, stesso AutoMIND

Ripetizione del confronto su dati reali con burst piu isolati e sfondo meno tonico. Nessun training. Stesso posterior5065886, scaler salvato, prior, simulatore e analisi nativa originali. Due prove separate: non vengono aggregate acquisizioni o condizioni diverse.

## Bersagli fissati prima delle simulazioni

| Bersaglio | Finestra200.1s | Evidenza precedente |
|---|---|---|
| Sara Glutamate,60canali |1020-1220.1s|U07:1100-1120s,2eventi annotati circa1102/1110.3; basso sfondo|
| i23252R05DIV20baseline,120canali |370-570.1s|N01:440-460s eN06:550-570s,5eventi manuali ciascuna; picchi isolati|

Entrambe25kHz.182file di ingresso SPK/meta sono pinnati con gli hash dei report precedenti. Non servono nuovi download o un nuovo spike sorting. Non si riusa la soglia originale calcolata sull'intera registrazione: ogni metodo misura ex novo la finestra200.1s fissata.

Queste finestre sono scelte per chiarezza del reale, non per il successo del posterior. Non sono interamente annotate: non promettiamo richiamo>90%su200s. I conteggi storici19/53dei rilevatori non sono verita manuale. La frequenza iPSC cambia lungo il tratto: burst isolati non significa stazionarieta.

## Due percorsi per ciascun segnale

- Originale: stesso adattamento SpiQ della Demo2 e compute_spike_burst_features installato, con opzioni MK1 originali e soglia di prominenza80%/gate10 invariati.
- V4.2: backend MK1/v4.2/ancoraggio gia usato nel precedente esperimento CGP, congelato e senza modifiche, sugli stessi canali reali. Accetta anche120canali, senza raggrupparli in60.

In ogni braccio le4statistiche entrano nello STESSO checkpoint ufficiale.20rappresentanti ad alta densita fra4000proposte, primi4ranghi,2semi ciascuno. Semi e ricetta sono uguali fra i due bracci di ciascun bersaglio. Il diverso condizionamento puo produrre28parametri diversi: stesso rango non significa stesso circuito.

Massimo32simulazioni200.1s, fino a3contemporanee. I nuovi spike simulati vengono analizzati solo con le funzioni native originali: la v4.2 cambia esclusivamente l'estrazione dell'ingresso reale. Nessuna soglia nuova, modifica dei pesi o riaddestramento. Il vecchio helperfactor1 presente in official_control.py e testato separatamente ma NON e usato per campionare; classic_inference usa il helperDemo2factor200.

Se un ingresso non produce abbastanza burst/kernel, statistiche finite e positive, o non passa la trasformazione salvata, quel braccio e dichiarato non condizionabile e non avvia simulazioni. L'altro braccio prosegue. Non si abbassano soglie, non si sostituiscono statistiche e non si cambia la finestra. Guasti tecnici, timeout e identita errate sono invece errori espliciti. Tutti32slot restano nel CSV, compresi quelli non avviati.

## Immagini e controlli

Per ogni bersaglio: rate completo200s con entrambi i marcatori, occupazione dei canali e raster delle esatte finestre annotate. Per ogni rango/seme: segnale reale sopra, simulazione con ingresso originale al centro, simulazione con ingresso v4.2 sotto; viste200s,20s predefiniti e primo evento dopo60s per evitare di usare automaticamente il transiente iniziale come esempio morfologico.

Le immagini non richiedono che i picchi simulati abbiano la fase del reale. Assi verticali su scale proprie non calibrate, nessuna normalizzazione, filtro aggiunto o timewarp. Lo zoom[-1,+1.5]s e una finestra fissa, non garantisce di comprendere tutta la durata di burst molto lunghi. Nessun esempio scelto in base alla migliore somiglianza. Tutti i semi sono visibili.

DIAGNOSTICA_POST20.csv riporta separatamente gli intervalli fra le sole ancore gia rilevate dopo20s. Non sostituisce le4feature ufficiali su200.1s e non cambia il modello. Serve a riconoscere CV globali elevati dovuti a una pausa iniziale seguita da eventi quasi periodici. Frequenza=numeroeventi/durata, non1/IBI.20rappresentanti ad alta densita non forniscono intervalli di credibilita o correlazioni imparziali.

## Avvio HPC

Caricare confronto_segnali_semplici_v1.zip in /scratch1/fmanisi/automind_sara_test e incollare:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n confronto_segnali_semplici_v1.zip -d confronto_segnali_semplici_v1 && bash confronto_segnali_semplici_v1/avvia_prova.sh
```

Un solo job simp_burst,ulow,3CPU,24GB,limite4ore. Nessuna inferenza sul login node o installazione. Nuovo snapshot sotto confronti_semplici, senza dipendere dai vecchi run CGP. Non invia un duplicato se simp_burst e gia attivo/in coda.

Stima1-3ore piu coda, variabile; puo terminare prima se un braccio non e condizionabile. Limiti30minperinferenza,1orapersimulazione,deadlineconriserva perreport. Il limite4ore non e una previsione. Nessuna risottomissione automatica.

Il launcher stampa il percorso da scaricare:

`.../confronti_semplici/<run>/report_confronto_segnali_semplici.tar.gz`

Archivio con APRI_QUI.html,53figure quando tutti i bracci sono campionati, CSV,4vettoricondizionanti,samplingreports,identita28parametri/semi,hash,log e tracce native. I rawpickle rimangonoHPC; non cancellare ingressi o risultati finche il confronto non e stato verificato.

## Verifiche

Integrita SHA256/LF prima della sottomissione e sul nodo; hash di sorgenti AutoMIND, backendv4.2, checkpoint e182file reali; protocollo separato e sigillato per ciascun braccio; stessi input reali e controllo di uguaglianza del rate. Fingerprint dei pesi prima/dopo inferenza, copie indipendenti dei parametri del simulatore e verifica fisica28campi/Quantity/semi/derivatisinaptici/durata/earlystop. Test API locali con doppi, non esecuzione scientifica sul PC; la suite viene ripetuta sull'HPC.
