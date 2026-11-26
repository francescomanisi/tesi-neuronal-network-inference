# AutoMIND — adattamento esteso con v4.3 completa

Un job HPC per leggere l'intero dataset CSV degli autori, riutilizzare tutti i
raw riconoscibili verificati e aggiungere AL MASSIMO 8192 simulazioni mancanti.
Solo v4.3 completa come nuovo rilevatore; nessuna esecuzione separata di v4.2.
Il simulatore, il prior e le equazioni AutoMIND restano originali.

## Avvio

Caricare adattamento_v43_esteso_v1.zip in /scratch1/fmanisi/automind_sara_test.

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n adattamento_v43_esteso_v1.zip
bash adattamento_v43_esteso_v1/avvia_confronto.sh
```

Il launcher invia UN job ft43_esteso su ulow: 16CPU,64GB, limite72ore. Il limite
non e una stima di durata e la fine entro72ore non e garantita. Non si installano
dipendenze. I file sorgenti sono verificati tramite SHA256; non vengono riscritti.
Per fermare solo questo job: scancel ID_STAMPATO. Per controllare: squeue -u fmanisi.

Per riprendere una run conclusa/interrotta, usare il SUO codice:

```bash
bash /percorso/run/code/avvia_confronto.sh --resume /percorso/run
```

Nessuna ripresa con un job ancora attivo o con codice/dati alterati. Non cancellare
lock a mano. Una run fermata con segnale coopera per conservare i checkpoint.
Con scadenza o guasto non si addestra un posterior sul pezzo concluso per caso.
La verifica/rimisura dei riusi precede le nuove simulazioni; un guasto tecnico
ferma il lavoro ancora in coda invece di consumare il resto del budget.

## Che cosa viene riutilizzato

training.zip viene letto interamente in streaming: l'indice conserva gli ID di
riga originali, i28parametri, i semi e le quattro statistiche pubblicate. Sono
idonee le righe con durata200.1s, early_stop esplicitamente falso, parametri finiti
e semi interi. Le statistiche originali mancanti NON escludono una riga: formano
uno strato separato. Nessun filtro su altezza, morfologia o vicinanza ai reali.

Sotto la cartella di lavoro HPC si cercano identity.json e coppie
simulation_raw.pickle/params_input.pickle, anche con riferimenti di riuso nei
vecchi identity.json. Si saltano codice, modelli, ambienti, cache e targets/PPC;
non si seguono symlink. Row_id, theta e semi devono corrispondere al CSV e la
fisica del raw deve superare la verifica con il simulatore originale prima delle
misure. Duplicati della stessa riga/semi sono usati una volta sola. Nessun limite1024.

Non si pretende di avere interpretato file H5/NPZ o archivi con formato ignoto.
INVENTARIO_RAW.json rende esplicito cosa e riconosciuto e cosa e scartato. Tutti
i raw riconoscibili corrispondenti sono riusati; il budget8192 conta soltanto
le righe mancanti selezionate per nuove simulazioni, non i riusi e non le80PPC.

La selezione delle righe mancanti usa strati predefiniti di IBI,CV,larghezza,
offset originali, con ordinamento pseudo-casuale per hash/seme. Si bilanciano gli
strati senza usare Sara/iPSC. In training/validation/test si usano pesi inversi
della probabilita di inclusione: riusi probabilita1; nuovi casi quota/N_strato.
Si riportano i pesi e le numerosita effettive. Questo corregge il disegno di
campionamento, non garantisce calibrazione del posterior o correttezza dei burst.

Parametri e semi originali sono applicati a un template AutoMIND congelato. Le
statistiche pubblicate possono non essere riprodotte esattamente: osservazione,
configurazione e versioni storiche degli autori possono differire. Per questo il
report distingue sempre tre serie: CSV pubblicato, originale ricalcolato,
v43 sulla STESSA traccia ricalcolata. Il secondo confronto isola l'estrattore;
il primo controlla differenze di riproduzione. Nessuna correzione del detector
viene applicata per forzare uguaglianze con il CSV.

## Addestramento e confronto sui reali

Ogni traccia e analizzata con originale e v43 sulla stessa osservazione nativa:
tutte le unita eccitatorie registrate, incluse quelle silenti, senza proxy60MEA.
Si mantengono ancoraggio, binning, smoothing, rate con segno e formule MK1 congelati.
Coorte di fit: almeno3ancore v43, quattro statistiche valide, fisica/semi verificati
e parametri nel prior. Altezza solo diagnostica: non e un quinto ingresso o gate.
Split per hash di theta: uno stesso circuito non entra in split diversi.

Due bracci, stessa coorte e scaler ufficiale:

- official_v43: copia esatta dei pesi ufficiali,0epoche; ingresso v43 sperimentale.
- finetuned_v43: copia della stessa rete, aggiornamento dei pesi su statistiche v43.

Quattro ingressi: IBI medio,CV,larghezza media,offset medio. Adam1e-4,batch128,
massimo200epoche,pazienza30. Il modello iniziale compete sulla validation; se non
migliora resta invariato e viene dichiarato. NLL ponderata prima/dopo sullo stesso
problema, non una percentuale di accuratezza. Il test non sceglie i pesi; possibile
sovrapposizione col pretraining ufficiale, quindi non calibrazione indipendente globale.

Gli8casi dal vecchio staged sono usati soltanto dal controllo tecnico iniziale
di copia/gradiente del checkpoint, NON sono il nuovo dataset di adattamento.

Sara/UTSA Glutammato1020–1220.1s e iPSC i23252 DIV20370–570.1s, stesse finestre
gia verificate.20candidati/target/braccio,80simulazioni nuove con semi congelati
e appaiati. Top10 perD4 sulle quattro statistiche a finestra intera; mediana,
tutti gli esiti e CV dopo20s disponibili. Il CVdopo20s non guida la selezione.
Un seme per candidato: i migliori risultati non provano robustezza ad altri semi.

## Cosa scaricare

Il launcher stampa il percorso di report_adattamento_v43_esteso.tar.gz. Estrarre
e aprire APRI_QUI.html. Il report contiene:

- CSV TRAINING_V43.csv con theta/semi e statistiche rimisurate dei casi validi;
- CONFRONTO_CSV.csv con pubblicato/ufficiale ricalcolato/v43 per TUTTI gli esiti;
- censimento, strati, probabilita di inclusione, pesi e numerosita effettive;
- grafici del confronto CSV e fino24tracce predichiarate con marcatori dei due rilevatori;
- quattro gallerie Top10 ordinate01–10 e due pagine prima/dopo in layoutDemo2;
- finestre intere, scale comuni/proprie, zoom60–80s, burst singolo allineato al proprio picco;
- manifest di raw e parametri, esclusioni biologiche e guasti tecnici distinti.

Raw, pesi e grandiNPZ restano sull'HPC: il report esporta immagini/JSON/CSV/log,
evitando gli archivi molto pesanti dei tentativi precedenti. Le tracce native
nuove sono salvate per futuri riusi. Guardie sullo spazio libero fermano nuove
simulazioni quando restano meno10GiB; non cancellano dati esistenti. Va previsto
spazio per8192raw, la cui dimensione dipende dall'attivita dei circuiti.

## Interpretazione

V4.3 e la scelta operativa di questo esperimento, non un rilevatore dimostrato
universalmente migliore. Accordo tra statistiche, misurabilita e qualita del fit
non sono accuratezza di rilevazione. Servono annotazioni indipendenti per valutare
falsi positivi/negativi. Neppure una buona Top10 rende unici/veri i28parametri.
Non viene rimisurato automaticamente l'intero milione di simulazioni: si legge
il CSV intero e si rimisura il campione autorizzato piu i riusi verificati.

Contratti autentici torch/sbi/checkpoint, passo di gradiente ponderato, rendering
e regressioni v43 su due reali e tre raw sono obbligatori sull'HPC prima delle
nuove simulazioni. I test locali usano fixture dichiarate, non risultati scientifici.
