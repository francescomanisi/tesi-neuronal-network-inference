# Prova diretta: ingresso v4.2 e posterior ufficiale AutoMIND

Richiesta: prendere una traccia reale, rilevare i burst con il nostro metodo e
vedere cosa simula il framework classico, senza riaddestrare il posterior.

## Esperimento fissato

- Sara CGP, gia analizzato: finestra 800.4--1000.5s della registrazione UTSA06.
  I nomi delle condizioni sono etichette provvisorie, non effetti farmacologici.
- Rilevatore v4.2 e ancoraggio MK1 congelati; quattro statistiche nell'ordine
  ufficiale: intervallo medio, CV degli intervalli, larghezza, offset.
- Vero checkpoint `5065886_posterior.pickle`, SHA256
  `021f355a23ffec7631f782ba30f4642d273dd66c6af0f19749526e696902277d`.
- Preprocessing e standardizzatore SALVATI nel checkpoint, helper di inferenza
  installato degli autori; niente standardizzatori nuovi o clipping del target.
- Ricetta Demo2:20 rappresentanti ad alta densita tra 4000 proposte (fattore 200),
  MAP e media disattivati. Si simulano le prime 4 righe restituite, con 2 semi
  nuovi ciascuna:8 simulazioni di 200.1 s. Questi 20 campioni sono selezionati per
  densita e NON sono estrazioni imparziali per studiare correlazioni o calibrazione.
- Prior, dizionarioMK1, simulatore e analisi nativa rimangono quelli originali.
  Non vengono usati i checkpoint ricostruiti o i posterior del pilota.

L'input ora deriva da un rilevatore diverso da quello usato nel training.
Questo e un esperimento esplorativo: un'esecuzione riuscita o una traccia simile
non dimostrano automaticamente compatibilita o identificazione biologica.
Il dataset di training e i pesi non vengono modificati. Non si avvia training.

## Cosa viene salvato

Il segnale reale viene riletto dai file SpiQ, verificati con 61 hash noti, e
rimisurato. Prima dell'inferenza deve riprodurre 40 ancore e le quattro statistiche
gia ottenute; altrimenti si ferma con un report, senza cambiare finestra.

Ogni simulazione ha due analisi chiaramente separate:

1. **Nativa AutoMIND**: rate della popolazione nativa e funzioni installate degli
   autori, senza cambiare soglie, formule, normalizzazioni o parametri del modello.
2. **Diagnostica v4.2**: lo stesso raw visto con il proxy MEA60 e il backend
   usato sul dato reale. Questa seconda misura non interviene nell'inferenza
   o nella generazione degli spike.

Per ogni caso: traccia reale con i burst evidenziati, simulazione nativa,
vista proxy e confronto della forma di un evento. L'esempio e il primo evento
con finestra completa, non il piu simile. Si normalizza l'altezza per mostrare
la forma, mantenendo il tempo invariato. AmpiezzaMEA non calibrata.
Tutti gli 8 esiti restano nel report, inclusi assenza di burst, stop precoci e errori.

## Avvio HPC

Caricare `prova_posterior_ufficiale_v42_v1.zip` in
`/scratch1/fmanisi/automind_sara_test`, poi:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n prova_posterior_ufficiale_v42_v1.zip -d prova_posterior_ufficiale_v42_v1 && bash prova_posterior_ufficiale_v42_v1/avvia_prova.sh
```

Il launcher crea una nuova cartella sotto `prova_posterior_ufficiale_v42/` e
invia un solo job `uff_v42`, ulow, 3 CPU, 24 GB, limite 4 ore. Se una prova omonima e
gia attiva/in coda, non ne invia un'altra. Nessuna inferenza sul login node,
nessuna installazione o modifica automatica delle librerie.

Stima indicativa 20--60 minuti, esclusa coda; puo richiedere piu tempo in funzione
del campionamento e dei circuiti estratti. Limiti: 30 min per inferenza, 1 ora per
simulazione, al massimo tre simulazioni concorrenti. Il limite 4 ore non e una stima.

## File da condividere

Il launcher stampa il percorso esatto di:
`.../prova_posterior_ufficiale_v42/<run>/report_posterior_ufficiale_v42.tar.gz`.

Contiene HTML, figure, CSV, target, 20 campioni fisici, metadati del condizionamento,
hash di checkpoint/sorgenti e log. I raw pickle rimangono sullo HPC e non gonfiano
l'archivio. Non cancellare ancora gli ingressi o i vecchi run.

## Verifiche

SHA256/LF del pacchetto prima della sottomissione e sul nodo; hash dei moduli
AutoMIND installati e dei checkpoint; fingerprint dei pesi/buffer prima e dopo
inferenza; verifica fisica dei 28 parametri nei raw; copie indipendenti degli input
per il simulatore che li modifica internamente. Verifiche di trasformazione,
prior, ordine e campionamento, senza sostituzioni silenziose.

I test locali usano fixture e doppi di Torch/Brian2; non certificano l'esecuzione
del checkpoint scientifico, che viene verificato sul nodo. Il modulo riusato
`official_control.py` contiene anche un vecchio helper factor 1, testato a parte:
questa prova NON lo chiama per campionare; usa il helper Demo2 installato factor 200.

Lock per run, gruppi di processi, timeout, segnali e archivio su errore o stop
cooperativo. Kill 9, guasti del nodo o disco pieno possono impedire la finalizzazione;
i file gia scritti restano disponibili. Nessuna ripresa o risottomissione automatica.
