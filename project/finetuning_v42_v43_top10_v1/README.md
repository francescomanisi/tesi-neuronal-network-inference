# Top10 Sara/UTSA e iPSC — v4.2/v4.3 e fine-tuning

Un job confronta quattro percorsi sugli stessi due dati reali:

| Braccio | Pesi | Ingresso e misura delle simulazioni |
|---|---|---|
| official_v42 | ufficiali, invariati | v4.2 |
| official_v43 | ufficiali, invariati | v4.3 completa |
| finetuned_v42 | copia ufficiale adattata | v4.2 |
| finetuned_v43 | copia ufficiale adattata | v4.3 completa |

I due controlli hanno imparato in origine le statistiche AutoMIND: fornire loro
statistiche v4.2/v4.3 e un uso sperimentale, senza compatibilita gia dimostrata.
Il fine-tuning usa invece coppie parametri noti/statistiche del suo rilevatore.
La v4.3 e quella COMPLETA del job147844, non solo filtro e non Contesto v1.

## Avvio

Caricare finetuning_v42_v43_top10_v1.zip in /scratch1/fmanisi/automind_sara_test:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n finetuning_v42_v43_top10_v1.zip
bash finetuning_v42_v43_top10_v1/avvia_confronto.sh
```

Lo ZIP contiene gia la cartella. Il launcher verifica i file e invia un solo
job; rifiuta un secondo ft42_43 ancora in coda/esecuzione. Non eseguire il
driver sul nodo di login. Non installa dipendenze o altera l'ambiente.
Allocazione: ulow,16CPU,64GB, limite12ore. Il limite non e una stima di durata.
Ogni avvio crea una nuova cartella sotto finetuning_v42_v43_top10/ e stampa
ID job, cartella run e percorso finale di report_finetuning_v42_v43_top10.tar.gz.

Per controllare i job: `squeue -u fmanisi`. Per fermare soltanto questa run usare
`scancel ID_JOB`, con l'ID stampato dal launcher. Non cancellare lock a mano.

## Dati e controlli iniziali

- Sara/UTSA: Organoid1, Glutammato, finestra1020–1220.1s,60canali.
- iPSC del relatore: i23252 DIV20 baseline, finestra370–570.1s,120canali.
- Si riusano le1024tracce grezze del pilota precedente, incluse le vecchie
  esclusioni. Non viene rigenerato automaticamente il training set.
- File, semi, prior, checkpoint, codice autori e opzioni MK1 verificati tramite
  SHA256. Identita dei28parametri verificata contro input e raw restituiti.
- Prima delle1024misure, contratti autentici torch/sbi/checkpoint e gradiente
  su copia sacrificabile, rendering PNG, regressione dei due reali e delle
  righe0240122,0693289,0831770. La riproduzione e un controllo tecnico, non
  validazione biologica nuova. Nessuna modifica dei rilevatori per farla passare.

I percorsi di input sono gli stessi dei job precedenti: demo2_data,
confronti_semplici/20261018T154810Z_bucg9gtt, pilota_v42_posterior/
20261017T005543Z_US3Wht, staging NSF del30settembre e i relativi raw riusati B.
Gli ingressi mancanti o con hash diversi fermano il job con log: non diventano
zero burst e non causano sostituzioni silenziose.

## Addestramento controllato

Ogni raw viene rimisurato con originale AutoMIND, v4.2 e v4.3. L'osservazione
usa tutte le unita eccitatorie native registrate, incluse quelle silenti,
senza raggruppamento in canali MEA artificiali. Il rate delle tre misure deve
coincidere. Binning, smoothing, ancoraggio e formule MK1 restano congelati.

Coorte comune: almeno3picchi ancorati e5misure valide con ENTRAMBI v4.2/v4.3.
L'altezza e una diagnostica/QC: gli ingressi del posterior sono soltanto4,
IBI medio, CV degli IBI, larghezza media e offset medio. Gli split per circuito
sono quelli originali, identici fra tutti i bracci; almeno300train,50validation,
50test. Se non bastano, il job si ferma e mostra il censimento senza abbassare
le soglie. Il QC dell'estrattore originale e riportato, non aggiunge un ulteriore
veto alla coorte comune delle due varianti.

Stessa rete iniziale ufficiale, trasformazioni log10 e funzione di
standardizzazione SALVATA del checkpoint, mai rifittata sul pilota o sui reali.
Adam1e-4, batch128, massimo200epoche, pazienza30. Tutti i pesi della copia sono
adattabili. I controlli fanno0epoche; oggetto e file ufficiali restano invariati.
Il modello iniziale partecipa alla selezione sulla validation: se gli aggiornamenti
non migliorano la NLL, viene ripristinato e dichiarato nessun miglioramento.
Il test non sceglie i pesi. Confrontare NLL prima/dopo sullo STESSO estrattore;
le NLL v4.2 e v4.3 non ordinano direttamente la qualita dei due problemi diversi.

## Simulazioni, classifiche e immagini

Per target/braccio:4000proposte nel supporto del prior,20candidati ad alta densita,
una nuova coppia di semi predichiarata e appaiata per indice fra i quattro bracci.
Totale160simulazioni. I parametri possono differire anche a pari indice; se
gli ingressi reali e i pesi coincidono, i controlli possono produrre candidati
identici. Nessuna replica favorevole viene scelta dopo aver visto il risultato.

Ogni simulazione e misurata da TUTTI E TRE gli estrattori. La Top10 di ogni
braccio usa D4 = somma delle differenze assolute in log10 delle quattro statistiche,
calcolate dal suo estrattore su simulazione e reale. Le distanze interne v4.2 e
v4.3 non usano lo stesso bersaglio numerico: consultare anche RIFERIMENTI_COMUNI.csv,
che confronta TUTTE le stesse160tracce con ciascuno dei tre riferimenti comuni.
Non si seleziona usando morfologia, altezza, numero desiderato di burst o CVdopo20.

Estrarre il report e aprire APRI_QUI.html. Contiene8gallerie Top10 separate,
numerate01–10, e4pagine affiancate. Ogni candidato mostra raster simulato/reale
e rate nel layout2x2 Demo2, finestra intera con scala comune e scale proprie,
zoom fisso60–80s e primo evento completo dopo60s allineato al proprio picco.
I punti arancioni indicano le ancore usate; i primi20s sono ombreggiati nella
vista intera. Nessuna riscalatura d'ampiezza o deformazione del tempo.

I ranghi affiancati sono ranghi nelle rispettive classifiche, non identita dei
parametri. Aprire le PNG per ingrandirle. Ogni galleria ha TOP10_PARAMETRI.csv
ordinato per rango e TUTTI_20_CANDIDATI.csv; i160esiti, compresi errori/esclusioni,
sono in TUTTI_ESITI.csv. Se meno10candidati sono validi, si mostrano quelli
disponibili dichiarandolo, senza inventare esempi per raggiungere10.

CV/IBI dopo20s sono riportati per ogni reale e simulazione, con lo stesso
taglio20–200.1s: non entrano in training o ranking. Si eliminano anche gli
intervalli che attraversano il limite; meno2intervalli significa CV mancante,
non zero. Altezza e D5 restano diagnostiche. Neurone simulato e canale MEA non
sono unita fisicamente equivalenti; una scala comune non prova una calibrazione.

## Ripresa, report e limiti

Il training salva checkpoint atomici e stati casuali a ogni epoca completa.
Una ripresa verifica dati, codice, modelli e artefatti, e non sovrascrive sorgenti.
Dopo aver verificato che il job sia finito, usare il codice della STESSA run:

```bash
bash /percorso/del/run/code/avvia_confronto.sh --resume /percorso/del/run
```

Interruzioni, figure mancanti e guasti producono stato parziale e archivio con
log/censimenti. Il report esclude i pickle raw e i pesi, che restano nella
cartella HPC; conserva spike nativi e misure PPC per future verifiche.

Questo e un pilota su un pool gia selezionato dal QC originale, non sull'intero
milione di simulazioni. I circuiti di test sono esclusi dall'adattamento, ma
potrebbero essere gia stati visti dal checkpoint ufficiale: non dimostra
generalizzazione o calibrazione globale indipendente. Top10 selezionate e un
solo fit per rilevatore non sostituiscono una verifica della posterior.
Nessuna promessa che il fine-tuning risolva CV o morfologia prima dei risultati.
