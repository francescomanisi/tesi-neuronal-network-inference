# AutoMEA su UTSA: prova Max Interval con spike SpiQ

## Identita del software
Fonte ufficiale: https://gitlab.com/QMAI/papers/autoMEA
Commit b7e1c48b9030dc160eae9233ebd067dbbd644565, src/automea/__main__.py.
Il repository dichiara 0.0.17; PyPI consultato dichiara 0.0.19. Questo pacchetto
NON pretende di essere la distribuzione PyPI piu recente. Il download di quel
wheel non era disponibile; fonte del repository, hash e licenza MIT inclusi.
Documentazione: https://automea.readthedocs.io/en/latest/index.html
Paper: https://doi.org/10.1101/2024.05.08.593078

Si eseguono i metodi numerici originali estratti via AST dalla sorgente congelata.
Non si importa il modulo intero, che richiede TensorFlow anche per operazioni non
neurali. NESSUN modello preaddestrato usato. Non e una riproduzione della modalita
ML del paper. Il modello spikes30 e un'opzione distinta per un eventuale seguito;
non viene simulato sostituendolo con una soglia. Nessuna installazione sull'HPC,
nessuna modifica all'ambiente AutoMIND. NumPy e Pillow gia presenti sono necessari.

## Dati e tempo
Otto registrazioni complete, input immutabili verificati tramite hash del job
144846. Spike SpiQ gia estratti, nessuna nuova spike detection e nessun raw
voltage ricostruito. I metodi originali moltiplicano i millisecondi per 10:
timestamps in secondi convertiti con floor(t*10000), errore <0.1 ms. Non basta
impostare samplingFreq=25000. Registrare collisioni di tick; gli spike coincidenti
non vengono eliminati dalla lista. La registrazione mantiene durata originale.

## Analisi fissata prima del risultato
Per canale: max_interval_start=15 ms, max_interval_end=20 ms,
min_interval_between=25 ms, min_duration=20 ms, min_spikes=5. Il codice usa
confronti stretti per durata/numero: conservati. Le particolarita della selezione
degli spike terminali del MIM restano quelle della sorgente. Burst: unione delle
reverberazioni distanti meno di 300 ms. Canali attivi: MFR>0.1 Hz sull'intera
registrazione, come sorgente. Tutti i canali contribuiscono alla somma come nel
codice, il denominatore delle soglie e il numero di canali attivi.

Per network reverberations E network bursts:
1. source: semantica del metodo originale, soglia ingresso ceil(2/3 attivi),
   prosecuzione ceil(1/2 attivi).
2. edgefix: stessi parametri, correzioni primo evento e chiusura al bordo finale.
3. sensitivity: edgefix con ingresso max(2,ceil(20% attivi)) e prosecuzione
   max(1,ceil(10% attivi)); variante esplorativa, NON default AutoMEA.

Difetti riprodotti con test: la deduplicazione originale parte da indice 1 e puo
eliminare il primo/unico evento; la conversione binaria lascia intervalli finali
aperti. Le correzioni sono solo nel ramo edgefix/sensitivity e nella sorgente
originale non viene scritto nulla. Ramo source salvato separatamente, intervalli
incompleti esplicitati. Per zero canali attivi l'adapter restituisce nessun evento
con motivo (evita soglia zero); questa guardia e dichiarata.

Ottimizzazione equivalente: somma delle maschere per canale tramite differenze
di intervalli, non matrice 60 x durata x 10000 float64. Ricerca dei bordi tramite
searchsorted sugli indici che soddisfano i confronti originali anziche scansioni
ripetute quadratiche. Test contro metodi letterali su matrici dense. Il resto
della scansione di rete e la conversione restano i metodi originali.

## Confronto, immagini e limiti
V1 multicanale ricalcolata col codice congelato e AutoMIND globale originale
archiviato come controlli. Ogni registrazione: panoramica e due zoom W gia annotati
con raster e intervalli dei sei rami; PNG e SVG. Due finestre nuove prefissate
(450/1350 s, fallback deterministico se overlap) escluse tutte le precedenti,
senza marcatori in NUOVE_FINESTRE. Una scheda RISPOSTE.csv, nessuna annotazione
automatica o suggerimento del conteggio nelle nuove immagini.

W01-W16: annotazioni gia esposte e non ground truth indipendente; preservare
ambiguita W14, censura ai bordi e tempi approssimativi. Report separa numero di
picchi interni e intervalli sovrapposti. Un uguale conteggio non e matching.
Riferimento temporale di rete AutoMEA = massimo del numero di canali in burst,
non massimo del rate. Nessuna accuracy generalizzabile dedotta dai conteggi.

Le durate non sono intercambiabili con burst_width AutoMIND: non condizionare il
posterior originale con esse. Non c'e training/inferenza, nessuna conclusione
farmacologica. Problema rate negativi/morfologia resta separato e non corretto.

## Risorse e fallimenti
Un job ulow 2 CPU, 16 GB, limite 6h. Registrazioni sequenziali in processi isolati
con timeout 30 min ciascuna. Stato, log e risultati parziali salvati. Timeout o
errore tecnico NON significa nessun burst. Archivio creato dalla finalizzazione
Slurm ordinaria; SIGKILL/OOM del processo di finalizzazione puo impedirlo.
Nessuna promessa di durata oltre al limite richiesto. File originali immutati.
