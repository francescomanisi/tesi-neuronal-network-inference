# Gigante SBI — esperimento incrementale

Questo pacchetto costruisce **un posterior neurale nuovo** mediante neural spline flow condizionale (PyTorch + Zuko). Non usa il posterior, le 28 variabili o il training CSV di AutoMIND. Riprende il paradigma: prior → simulatore → osservazione → statistiche → NPE → nuove simulazioni/PPC.

## Quale modello viene eseguito

Il C proviene dal Dropbox fornito dall'utente, conservato senza modifiche in `source/gigante_delgiudice.c`. Hash in `source/PROVENANCE.json`. È un'implementazione fornita del modello di Gigante et al. (2015), **non certificata come codice ufficiale degli autori**. La prima versione allegata è conservata in `source/legacy_attachment.c`. Con estensioni spente le due devono produrre lo stesso stdout nel test.

- `configs/paper4.json`: modello E/I del paper, STD, rumore di dimensione finita; adattamento e facilitazione spenti. Parametri liberi: w_exc [0.8,1.4], w_inh [0.4,1.6], tau_STD [300,3000] ms log-uniforme, u_STD [0.05,0.4] log-uniforme.
- `configs/ringing4.json`: punto della figura, **con adattamento e ingresso sovralineare non presente nel paper** (`-x 2.711904689117186,0.968959054805179`). Parametri completi non arrotondati in `source/ringing_rare.txt`. Inferisce w_exc e w_inh entro ±3%, tau_STD e g_SFA entro ±20%; tutti gli altri parametri fissati al punto. È un esperimento LOCALE molto condizionato, non un'inferenza generale di tutti i meccanismi. La facilitazione è spenta e kappa=1.

Entrambi fissano N_E=16000, N_I=4000, K_E=40, K_I=10. N regola il rumore; non è il numero di canali MEA. Non variamo contemporaneamente J e w per evitare ridondanza. Prima di ampliare a drive esterno, tempi di adattamento o facilitazione servono nuove verifiche di identificabilità.

Il regime della figura è dichiarato nella fonte molto sensibile a parametri e rumore: una differenza nel numero di burst su 200–300 s non dimostra di per sé un errore. Dieci eventi non determinano con precisione il CV. Il ringing mostrato è lento (~4 Hz), non attività gamma o ripples dimostrati.

## Osservazione e caratteristiche

Il simulatore restituisce conteggi Poisson divisi per N*dt, cioè rate finiti di popolazione E e I. Non restituisce neuroni individuali o una matrice di elettrodi. `source/aggregate.c` include il C senza cambiarne le equazioni e intercetta solo l'uscita: media TUTTI i passi in bin di 2 ms. Il campionamento `-s` nativo scarta passi e non è equivalente; l'adattatore lo vieta. Un test controlla conservazione dei conteggi e medie rispetto all'uscita nativa.

Osservazione pilota: 0.8 E + 0.2 I, peso fissato e dichiarato, 20 s di burn-in e 200 s osservati. Non si aggiunge un secondo rumore Poisson. Il coefficiente 0.8 non è una misura della selettività degli elettrodi. Le due popolazioni restano nei file diagnostici. Il filtro gaussiano ha sigma=10 ms e attenua le componenti veloci: lo spettro di questo primo pilota riguarda solo la morfologia lenta, non certifica oscillazioni gamma.

Il rilevatore operativo usa mediana, MAD e un pavimento Poisson dichiarato; richiede un picco sopra baseline+8*rumore e almeno 10 Hz, riunisce semi entro 50 ms ed estende al 10% dell'altezza sopra baseline. Durata minima 40 ms. È una scelta ESPLORATIVA da validare; non è l'HMM del paper e non è v4.3. La sincronizzazione multicanale di v4.3 non è ricostruibile da un singolo rate. Il pavimento Poisson non descrive tutta la variabilità endogena correlata.

Per `ringing4` il protocollo riguarda gli episodi grandi della figura: minimo picco 100 Hz, durata 100 ms, unione entro 300 ms, dichiarati nella configurazione prima di costruire il dataset. Questi criteri eliminano le piccole quasi-escursioni che il rilevatore generico contava nel primo preflight. Non sono soglie universali per MEA. I due protocolli `paper4`/`ringing4` hanno rilevatori diversi: non confrontare direttamente i loro conteggi o likelihood come una classifica di modelli. Per un confronto formale servirà un'osservazione e un protocollo comuni.

Caratteristiche (ordine salvato): rate medio, CV del rate, baseline, numero episodi completi/censurati, duty cycle, IBI medio e CV, durata, altezza sopra baseline, salita/decadimento rispetto al picco, massimi secondari, area/altezza, frazione di potenza operativa 2–40 Hz, indicatori di disponibilità IBI/CV/forma. CV=0 con has_cv=0 significa INDISPONIBILE. Gli episodi tagliati sono esclusi dalla morfologia e dagli IBI. La rise/decay è una misura dal limite al picco, non una costante esponenziale. Le oscillazioni secondarie e lo spettro possono risentire del profilo del burst: non sono una prova di oscillatore indipendente.

## Ordine delle prove

1. Compilazione e test dei componenti.
2. Controllo numerico al punto di riferimento: dt=0.1,0.05,0.025 ms; transfer fast/esatta; rumore/deterministico; due seed stocastici; analisi dopo 20 e 40 s. È un controllo preliminare, non una certificazione statistica con due seed. Leggere il report prima di una campagna ampia. Altri punti e molti più seed sono necessari vicino a biforcazioni.
3. Piccolo dataset IID da prior, silenti e tonici inclusi; interrompere in caso di errori numerici, mai convertirli in silenzio. File per circuito consentono ripresa. Solo alcune tracce sono salvate; tutte le statistiche e i seed restano nel CSV.
4. Train/validation/test separati per circuito, scaler calcolato solo sul train, massimizzazione di log q(logit(theta_unit)|s), scelta checkpoint dalla validation ed early stopping. La trasformazione è biunivoca sul supporto; i campioni vengono riportati ai parametri fisici. Il log-likelihood riportato è nello spazio logit, non direttamente confrontabile con densità in unità fisiche.
5. Test sintetici: rank SBC marginali e copertura, ampiezza delle posteriori, errore del punto mediano contro baseline prior. Passare SBC non basta: anche una rete che restituisce sempre il prior può passarlo. PPC da nuovi seed, primi campioni senza selezione e dieci più vicini separati. La distanza usa lo scaler train delle statistiche; non è una probabilità né un'accuratezza percentuale.
6. Crescita controllata: 512/1024/2048 circuiti; all'interno di un dataset, modelli con 128/256/512 circuiti train confrontati sul medesimo test. Confrontare NLL, calibrazione e PPC, non solo la migliore immagine. Non usare il test per scegliere iperparametri e poi chiamarlo test indipendente.

## HPC — prima solo verifica

Caricare lo ZIP, estrarre, preparare l'ambiente isolato:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n gigante_sbi_v1.zip
cd gigante_sbi_v1
bash hpc/setup_env.sh
bash avvia_verifica.sh ringing4
```

`setup_env.sh` scarica dipendenze solo nell'ambiente `.venv` del pacchetto; può richiedere accesso internet sul login. Non modifica l'ambiente AutoMIND. `PYTHON_BASE` permette di scegliere Python>=3.10. La CPU basta; non viene richiesta GPU.

La verifica invia UN job Slurm ulow, 4 CPU, 12 GB, limite 4 h. Sono 18 simulazioni di 220 s, più i test brevi; nessuna rete addestrata in questo job. Tempi misurati nel CSV, non confondere il walltime massimo con una stima. Scaricare `runs/<RUN>/report_gigante_sbi.tar.gz`, aprire `APRI_QUI.html`.

Dopo la valutazione numerica, il primo training:

```bash
bash avvia_training.sh ringing4 512
```

UN job ulow, 8 CPU, 16 GB, limite 12 h: 512 simulazioni + 24 PPC (12 posterior/12 prior) + una ricostruzione dell'osservazione sintetica + 13 simulazioni sul punto di riferimento (una nuova osservazione e 12 PPC) + test brevi; 64 test sintetici richiesti o quelli disponibili. I campioni dal flow non richiedono altre simulazioni. I sotto-training delle learning curve riusano il dataset. Per 1024/2048 sostituire il budget esplicitamente. Nessun milione di circuiti, nessun job inviato da questo computer.

## Uso Python per fasi

```bash
python pipeline.py build
python pipeline.py selftest
python pipeline.py generate --config configs/ringing4.json --out runs/demo/data --n 512 --workers 4
python pipeline.py train --config configs/ringing4.json --data runs/demo/data --out runs/demo/model
python pipeline.py validate --config configs/ringing4.json --data runs/demo/data --model runs/demo/model --out runs/demo/review
python pipeline.py report --config configs/ringing4.json --out runs/demo/review --model runs/demo/model
python pipeline.py reference --config configs/ringing4.json --model runs/demo/model --out runs/demo/reference --ppc 12
```

`generate` si riprende con lo stesso comando e configurazione/code identity; non mischiare dataset modificati. Per esperimenti diversi usare una nuova cartella. Su Windows serve `CC` oppure il pacchetto ziglang. I test e le prove effettuate in questa sessione sono elencati in `VERIFICA_LOCALE.md`, se presente; disponibilità di uno script non significa esecuzione riuscita su Slurm.

Gli script di invio verificano gli SHA256 e congelano il codice **prima** di `sbatch`, così anche un job in coda usa la versione inviata. Non modificare la cartella `runs/NOME/code`. Il report archivia codice, compilazione e ambiente effettivi. Non spostare un dataset tra compilatori aspettandosi identità della traiettoria: vicino a un regime di fuga rumorosa anche differenze numeriche piccole possono cambiare gli istanti degli eventi.

Per riprendere un training interrotto sul cluster: `bash riprendi_training.sh NOME_RUN ringing4 512`. Riutilizza lo snapshot del codice e le righe già complete; un lock vieta due esecuzioni contemporanee dello stesso run. Il training neurale eventualmente interrotto ricomincia da zero sul dataset recuperato; non è una ripresa dei pesi dell'ultima epoca.

## Importare un dato reale: fase esplorativa distinta

Supportati CSV spike già rilevati (`time_s,channel`, finestra [0,200) s) oppure CSV rate già mediati in bin di 2 ms (`time_s,rate_hz`, tempi ai centri dei bin). Per spike va dichiarato il numero totale di canali registrati, compresi quelli silenti. Non si ricavano nuovi spike dal segnale grezzo in questo pacchetto.

```bash
python pipeline.py observe --config configs/ringing4.json --input mea.csv --kind spikes --channels 60 --gain 1.0 --out runs/mea
python pipeline.py infer --config configs/ringing4.json --input runs/mea/observation.json --data runs/demo/data --model runs/demo/model --out runs/mea_inference
```

**1.0 è solo sintassi di esempio, non una calibrazione:** il gain deve essere giustificato per i propri dati. L'importatore non identifica quanti neuroni contribuiscono a ogni elettrodo. Segnala ipotesi e confronta la distanza dall'insieme simulato con una distribuzione heldout; essere nel supporto delle statistiche non valida il modello di osservazione. La procedura non autorizza conclusioni sui veri parametri biologici di Sara o iPSC senza una verifica specifica. Futura estensione: campionamento E/I e guadagno come nuisance con prior espliciti; questo richiede riaddestramento e controlli, non una riscalatura scelta per migliorare il grafico.

## Precisazioni matematiche e limiti

Per lambda=alpha+i*omega, Euler ha crescita effettiva log|1+lambda*h|/h = alpha+(omega²-alpha²)h/2+O(h²): il segno del termine alpha² nel PDF è errato. Vicino a una Hopf il contributo dominante positivo omega²h/2 resta la preoccupazione corretta. `dt<=tau` garantisce coefficienti non negativi di una rilassazione isolata, non stabilità del sistema E/I accoppiato. La risorsa STD ha una scala istantanea più breve durante attività intensa. Il controllo di convergenza non è opzionale.

Le simulazioni di popolazione non generano un raster con cui certificare network synchrony. Ampiezza assoluta modello/MEA e g_SFA non sono identificabili solo da una bella sovrapposizione. Il prior locale ringing4 restringe fortemente le risposte possibili: una buona PPC locale non dimostra scoperta dei meccanismi. Prima di aumentare il numero di parametri misurare informatività, non identificabilità, dipendenza dalla finestra e robustezza del rilevatore.

Un round sequenziale mirato può essere conveniente dopo il pilota, ma richiede SNPE con correzione della proposta o pesi appropriati: non basta aggiungere punti scelti vicino al target a un dataset IID e applicare senza modifiche il training qui implementato. Prima conviene misurare la curva costo/beneficio e verificare il modello di osservazione.

## Fonti

- Gigante et al. (2015), *Network Events on Multiple Space and Time Scales in Cultured Neural Networks and in a Stochastic Rate Model*: https://doi.org/10.1371/journal.pcbi.1004547
- Zuko, conditional neural spline flows: https://zuko.readthedocs.io/stable/api/zuko.flows.spline.html
- SBI, diagnostiche SBC e limiti: https://sbi.readthedocs.io/en/latest/how_to_guide/16_sbc.html
- Materiali dell'utente: README, documentation.pdf, model_ringing_rare.pdf e sorgenti Dropbox. I loro risultati di esplorazione sono risultati riportati, distinti dalle verifiche rieseguite qui.
