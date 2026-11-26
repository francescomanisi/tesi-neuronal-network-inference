> FIX4: corretto il passaggio delle quattro feature al campionamento. Il job146231
> ha completato1024 simulazioni e i due fit: usare il recupero qui sotto per
> riutilizzarli. Il recupero verifica hash,staging,modelli,ambiente e configurazione;
> crea un nuovo run e riparte dal sampling. Non modifica il run originale.

# Pilota AutoMIND: v4.2 -> posterior -> simulazioni Sara

Caricare lo ZIP in /scratch1/fmanisi/automind_sara_test e lanciare UNA volta
il RECUPERO del run20261017T005543Z_US3Wht (coorte e training gia completati):

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n pilota_v42_posterior_fix4.zip -d pilota_v42_posterior_fix4 && bash pilota_v42_posterior_fix4/avvia_recupero_pilota.sh
```

Lo ZIP contiene file alla radice: il parametro -d e necessario.
Il recupero richiede i pesi salvati sull'HPC dal job146231 (non sono nel tar del
report). Copia fit,staging,statistiche e riepiloghi verificati; non copia i raw
delle1024 simulazioni. La provenienza resta in provenance/recovery.json e nel
report. Se pesi o dati non corrispondono, si ferma senza riaddestrare in automatico.
In questo run i target ammessi sono CGP e Bic:32 simulazioni PPC. La baseline
ha3 burst nel blocco primario,meno dei5 richiesti,e rimane esclusa. Nessuna
scelta alternativa di finestra o soglia viene fatta per includerla.

Il launcher standard avvia l'intero esperimento da zero: usarlo senza --resume
solo se si desidera esplicitamente ripetere anche coorte e training.
Risorse: ulow,8CPU,48GB,12h massime. Recupero: stima orientativa1-3h oltre alla
coda, dipende da reiezione e circuiti PPC. Intera pipeline da zero:10-12h o piu,
completamento notturno non garantito. Deadline software11.5h e checkpoint.
Il launcher stampa job ID, cartella e report_pilota_v42_posterior.tar.gz da scaricare.

Il job esegue prima un selftest scientifico obbligatorio (inclusa la scrittura e
rilettura di Quantity Brian2 e il controllo d'identita completo), poi controlla
una sola traccia gia salvata prima di avviare il resto del riuso. Anche la prima
simulazione nuova viene completata e analizzata prima delle altre. Verifica e rianalizza
le320 risimulazioni casuali esistenti, completa una coorte prefissata di1.024 righe
del pool QC e addestra due NSF4. Nessun circuito scelto per morfologia nel training.
V4.2 congelato, ancoraggio v2, quattro formule temporali ufficiali e UNICO backend
MK1 sui60 gruppi multiunita simulati e sui60 elettrodi reali. Rate a segno conservato.
Il modello MEA e una proxy, non una calibrazione fisica degli elettrodi.

Le quattro feature sono intervallo medio, CV degli intervalli, larghezza media,
offset medio. Log10 e standardizzazione sul solo train; theta in cubo unitario
con limiti del prior fisico verificato. Massima verosimiglianza condizionata a pesi
uniformi sul pool QC ulteriormente ristretto alle statistiche valide: NON il prior
incondizionato. Adam esplicito,300 epoche max,patience30,batch128,lr5e-4;
minimi train300/validation50/test50, split sorgenti fissi, test solo diagnostico.
Non usa lo stato privato di sbi.train per riprendere un fit.

Analizza tutte8 le registrazioni Sara intere e in blocchi200.1s. Ingresso primario
prefissato: blocco4 [800.4,1000.5)s, almeno5 picchi ancorati e statistiche valide.
Gate euristico: distanza dal train e soglia leave-one-out99%. Nessun target
forzato. Per baseline/CGP/Bic eleggibili:1.000 campioni per fit, reiezione nel box
con tetto1e6 proposte, nessun clipping. Quantili e correlazioni Spearman dei28
parametri separati per fit/condizione. Poi primi4 circuiti,2 coppie nuove di semi
per circuito: fino48 simulazioni PPC da200.1s, stessa misura del training.
Tutti gli esiti restano nel conteggio, incluse simulazioni senza burst e fallimenti.
Il report contiene tracce, zoom, learning curve, confronto temporale e diagnostiche.
Frequenza=N/durata, distinta da1/IBI. La variabilita fra blocchi/circuiti/semi e
descrittiva; non e un intervallo di confidenza biologico o propagazione completa
dell'incertezza sperimentale nel posterior.

Solo quando il job precedente e terminato, per riprendere lo stesso esperimento:

```bash
bash pilota_v42_posterior_fix4/avvia_pilota_v42.sh --resume
```

Snapshot del codice immutabile, impronta di input/configurazione/versioni e lock
atomico con host/PID/job/token. Un lock residuo richiede verifica del job, non
va cancellato alla cieca. I guasti tecnici richiedono revisione; non sono ritentati
all'infinito. Raw gia salvati vengono rianalizzati senza risimulare. Checkpoint
atomico per epoca con optimizer,current/best weights,patience,RNG; epoche parziali
ripetute dal commit precedente. Non addestra sui soli circuiti terminati prima.

Il recupero crea un nuovo run con i1024 esiti e i due fit verificati; il report
fallito e lo snapshot precedente restano disponibili per confronto. Il lancio
standard da zero, invece, riusa320 raw del run B e ne simula704 nuovi.

Raw,NPZ e pesi restano sull'HPC; il tar condivisibile contiene report,figure,log,
diagnostiche e codice. Se una fase manca lo dichiara: nessun falso completamento.

L'audit cieco del professore rimane separato e pendente. Questo e un pilota piccolo
in28D, con posterior QC-condizionato e osservazione approssimata: nessuna prova di
identificazione biologica univoca o recupero morfologico. Un file per condizione,
etichette provvisorie dai nomi: nessuna causalita farmacologica rivendicata.
Calibrazione a blocchi200.1s diversa dalle precedenti finestre U calibrate su tutta
la registrazione; il vecchio accordo di conteggio non si trasferisce automaticamente.
I raw salvati serviranno anche se l'audit richiedera una diversa analisi.

La verifica locale non include simulazioni/training reali. Stack completo
scipy/torch/Brian2/Matplotlib disponibile solo sull'HPC: selftest obbligatorio
prima delle simulazioni costose, inclusa ripresa cross-process e rendering.
Nessuna installazione automatica. Parsing bash locale non disponibile; controllo
strutturale dichiarato, non equivalente a un'esecuzione su Linux.
