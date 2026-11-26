# Gigante SBI: crescita controllata del dataset e verifica della durata

Stato: protocollo elaborato e implementato il 23 ottobre 2026 nel pacchetto separato `project/gigante_scaling_v1`. Verifiche locali ridotte e controllo numerico multipunto eseguiti; campagna completa da 7.520 simulazioni non ancora avviata. Nessun nuovo job HPC inviato. Il pacchetto e i risultati precedenti restano invariati.

## Domanda scientifica

Gli errori residui nella durata degli episodi e nella probabilità di generare episodi diminuiscono aumentando il numero di circuiti di addestramento, a parità di modello, prior, osservazione, estrattore, statistiche e architettura?

Il controllo precedente ha mostrato un vantaggio posterior/prior su 16/16 bersagli sintetici, ma anche una durata mediana di 1,270 s contro 1,044 s ai parametri veri nel punto motivante. Un circuito posterior su otto nel test_000061 genera episodi in tutte le sue ripetizioni, mentre le repliche ai parametri veri non ne generano. Il CV del test_000015 varia da 0,176 a 1,261 anche mantenendo i parametri veri: non va usato come singolo numero da riprodurre esattamente.

Ipotesi da verificare: parte degli errori è dovuta alla quantità limitata di coppie parametri/statistiche e alla variabilità del training. Questa è un'ipotesi, non una conclusione già dimostrata. Un mancato miglioramento non dimostrerebbe da solo che il generatore è incapace: resterebbero da distinguere informatività delle statistiche, approssimazione neurale, degenerazioni dei parametri e scelte dell'estrattore.

## Elementi mantenuti uguali

- Generatore C esteso fornito dall'utente, con stessa provenienza e hash; non confonderlo con il solo modello originale del paper.
- Prior indipendente a quattro parametri: w_exc e w_inh uniformi entro ±3% del punto; tau_STD log-uniforme entro ±20%; g_SFA uniforme entro ±20%. Altri parametri fissati.
- N_E=16000, N_I=4000; osservazione 0,8E+0,2I.
- 20 s di burn-in e 200 s di osservazione; passo 0,05 ms, bin 2 ms, smoothing sigma 10 ms, configurazione ringing4.
- Stesso estrattore operativo e stesse 18 statistiche, inclusa altezza sopra fondo e indicatori di disponibilità. Non si introduce v4.3.
- Stessa architettura NSF e stesse regole di ottimizzazione/early stopping. Ogni modello viene addestrato da zero: non è fine-tuning.
- Trasformazioni/scaler di ingresso stimati solo sul rispettivo train. Per confrontare le distanze predittive di tutti i modelli, usare un unico scaler di valutazione congelato, quello del training originale da 713 circuiti.

Non cambiare contemporaneamente ampiezza del prior, numero di parametri, durata delle finestre o descrittori della forma: impedirebbe di attribuire il risultato all'aumento dei dati.

## 1. Controllo numerico mirato, prima della crescita

Otto combinazioni di parametri definite prima delle prove: punto di riferimento; parametri veri dei test_000015 e test_000061; draw posterior 6 del test_000061; quattro nuovi punti IID dal prior con seed di disegno congelato. I quattro casi già studiati sono diagnostici, non nuovi test indipendenti.

Per ciascuna combinazione, quattro semi e tre impostazioni:

1. fast, dt=0,05 ms, impostazione attuale;
2. fast, dt=0,025 ms;
3. funzione di trasferimento esatta, dt=0,05 ms.

Budget: 8×4×3 = 96 simulazioni da 220 s.

Controllare finitezza, durata, rate e probabilità di presenza degli episodi, senza pretendere identità delle singole traiettorie stocastiche fra passi diversi. Quattro semi sono un controllo preliminare: se emerge una differenza sistematica dubbia, ampliare quel confronto prima di continuare. Errori numerici interrompono il job; non vengono convertiti in tracce silenti. La convergenza non è certificata in tutto il prior da questo piccolo controllo. Se occorre cambiare la configurazione numerica, la successiva comparazione deve essere ridisegnata coerentemente, non mescolare vecchie etichette e nuove simulazioni.

Nel programma, richiedono revisione variazioni relative superiori al 5% del rate medio o al 10% della durata media che superino anche tre errori standard combinati fra repliche. Una differenza assoluta superiore a 0,5 nella probabilità di nessun episodio richiede anche intervalli Wilson al 95% non sovrapposti. Sono criteri conservativi di attenzione dichiarati prima della campagna, non test statistici calibrati. Se attivati, producono un report e arrestano la crescita con stato `needs_numerical_review`.

## 2. Dataset ampliato e confronto controllato

Recuperare le 1.024 coppie originali solo dopo verifica di identità di codice, configurazione, parametri, semi e statistiche. Non risimulare quelle corrette.

Generare 3.072 nuovi circuiti IID dallo stesso prior, con semi nuovi e una realizzazione per circuito. Assegnarli al train. La validazione resta quella originale di 163 circuiti per tutti i confronti; i 148 test originali restano esclusi dal training e vengono usati solo come regressione descrittiva, essendo già stati esaminati.

| Dimensione complessiva del dataset di sviluppo | Train effettivo | Validation fissa | Vecchio test, escluso dal fit |
|---|---:|---:|---:|
| 1.024 | 713 | 163 | 148 |
| 2.048 | 1.737 | 163 | 148 |
| 4.096 | 3.785 | 163 | 148 |

I nuovi circuiti hanno assegnazione train esplicita: questa tabella non assume un nuovo split 70/15/15. I train sono annidati; tutti i modelli vedono gli stessi 713 circuiti iniziali. I primi 1.024 nuovi circuiti costituiscono l'incremento intermedio.

Tre inizializzazioni neurali fissate per dimensione (194, 4194, 8194): nove modelli complessivi. Il modello già consegnato con seed 194 può essere riutilizzato come uno dei tre modelli da 713 train se identità e procedura coincidono; altrimenti va riportato come confronto storico separato. Nessuna selezione del miglior seed in base ai risultati test.

Confrontare likelihood condizionale nello stesso spazio logit dei parametri, copertura, ampiezza degli intervalli ed errore delle mediane in coordinate del prior. Riportare variabilità fra inizializzazioni; non chiamare i nove fit nove dataset indipendenti.

## 3. Nuovo test indipendente

Generare 256 nuovi circuiti IID dal prior, con parametri e semi separati dalle fasi precedenti. Congelare lista, metriche, regole dei grafici e codice prima di leggerne le statistiche. Nessun circuito viene eliminato perché privo di episodi o di CV.

Usare tutti i 256 casi per confrontare i nove modelli: 512 campioni posterior per caso e per modello, copertura marginale a 50/80/90%, rank, contrazione e recupero dei parametri. Mostrare incertezza campionaria. Copertura vicina al nominale non basta se la distribuzione resta ampia come il prior.

Il protocollo non comprende una ricerca di iperparametri sul test. Dopo l'esame, questi casi diventano un benchmark di sviluppo per eventuali modifiche future e non possono essere riutilizzati come verifica finale indipendente di modifiche scelte su di essi.

## 4. Nuove simulazioni predittive su 32 bersagli

Prendere i primi 32 ID del nuovo test, senza filtrare per qualità del fit o per presenza di episodi. Confronto predittivo principale fra i due estremi (713 e 3.785 train), per tutte le tre inizializzazioni. Il livello intermedio resta nel confronto di likelihood/calibrazione, senza PPC completo per contenere il costo.

Per ciascun bersaglio:

- 16 repliche con parametri veri e nuovi semi;
- 8 circuiti dal prior × 2 semi, riutilizzati come baseline per tutti i modelli;
- per ognuno dei 6 posterior: 8 combinazioni di parametri × 2 semi.

Budget: 32×(16+16+6×16) = 4.096 nuove simulazioni. Il campionamento dal flow per la calibrazione non richiede altre simulazioni C. Le nuove osservazioni sono già fra i 256 casi e non vanno riprodotte inutilmente se le tracce sono salvate.

Semi e sorgenti casuali separati e registrati; le repliche dello stesso circuito non sono casi indipendenti. Le aggregazioni e i confronti appaiati sono per bersaglio; la variabilità del training è riportata separatamente.

### Misure da leggere separatamente

1. Distanza complessiva delle 18 statistiche con scaler comune congelato.
2. Distribuzione della durata mediana per traccia, confrontata con le repliche ai parametri veri, usando distanza in secondi e scarto con segno. Riportare anche quante repliche hanno una durata disponibile.
3. Distribuzione del numero di episodi e probabilità di non avere episodi completi, confrontate con il controllo ai parametri veri; non classificare il circuito usando soltanto la singola osservazione casuale.
4. Distribuzioni di IBI e CV quando disponibili, accompagnate dalla probabilità che le misure non siano calcolabili. Mai trasformare un CV mancante in un CV biologicamente nullo. La distanza condizionale da sola non basta.
5. Recupero dei quattro parametri, in particolare informatività di g_SFA e tau_STD.

Il controllo ai parametri veri è una distribuzione di riferimento stimata con campione finito, non un posterior esatto né un minimo matematico della distanza.

### Figure

Per ciascun bersaglio mostrare osservazione, repliche ai parametri veri e campioni posterior in ordine, senza scelta dei soli casi belli. Layout con traccia intera di 200 s e zoom di episodio che arrivi fino alla fine anche per eventi lunghi. Niente compressione del tempo o normalizzazione indipendente dell'altezza nel confronto principale; allineamento al proprio picco ammesso per confrontare la forma, dichiarato.

Una pagina separata può mostrare le 10 repliche con distanza minima fra le 16 di ciascun posterior/bersaglio: classifica con criterio dichiarato, non prova di qualità media. Mostrare anche tutte le 16 repliche e le distribuzioni. Il punto con oscillazioni e il test_000061 già noti sono esempi diagnostici secondari, mai aggiunti a posteriori all'aggregato dei nuovi test.

## Interpretazione prevista, senza promettere il risultato

- Durata/regime migliorano insieme alle altre diagnostiche: evidenza che il budget iniziale limitava l'approssimazione nella regione studiata.
- Likelihood migliora ma durata o presenza degli episodi rimangono scorrette: esaminare statistiche, estrattore e informatività condizionale. Non concludere automaticamente che il generatore non può produrre il bersaglio, che per costruzione proviene dal generatore stesso.
- g_SFA resta poco informativo mentre altre proprietà migliorano: possibile debole identificabilità sotto osservazione/prior attuali; da studiare con analisi di sensibilità o nuove osservabili. Non si risolve semplicemente aggiungendo parametri.
- Il comportamento cambia sensibilmente con passo o funzione di trasferimento: priorità al controllo numerico prima di interpretazioni biologiche.

Per il successivo confronto con Sara/iPSC servirà una fase distinta sul modello di osservazione: un rate medio per neurone simulato non equivale automaticamente al rate medio per elettrodo. Guadagno e contributo E/I non vanno scelti a posteriori per rendere i grafici simili. Se diventano parametri incerti, occorrono prior espliciti e training coerente. v4.3 può definire gli eventi sperimentali di interesse, ma la sincronizzazione multicanale non è osservabile dai soli due rate di popolazione simulati.

## Budget proposto

| Blocco | Nuove simulazioni C |
|---|---:|
| Controllo numerico multipunto | 96 |
| Incremento del dataset | 3.072 |
| Test indipendente | 256 |
| Predizioni multiseed sui 32 bersagli | 4.096 |
| Totale ordinario | **7.520** |

Nove modelli complessivi, otto nuovi fit se il baseline è riutilizzabile; nessun allungamento delle finestre in questo confronto. Eventuali prove brevi dei componenti e approfondimenti numerici condizionati sono separati dal totale.

Dal throughput osservato (1.377 simulazioni in 579,5 s su 8 worker), una semplice proiezione del solo C dà circa 53 minuti. Come stima operativa preliminare: circa 1–2 ore su risorse analoghe, esclusa coda e salvo approfondimenti numerici; non un tempo garantito. Per il futuro job proporre 8 CPU, 16 GB e limite 4 ore, da aggiornare dopo una prova breve del nuovo programma. Non occorre GPU per questa scala.

## Fondamento metodologico

Queste scelte sono un nostro disegno sperimentale, non un protocollo copiato da un paper. Il modello originale tratta il ruolo delle fluttuazioni finite e della vicinanza a instabilità oscillatoria: Gigante et al. (2015), https://doi.org/10.1371/journal.pcbi.1004547. Le estensioni del C usato nel nostro esperimento restano distinte dal paper.

La valutazione su più budget e più diagnostiche segue l'impostazione generale del benchmarking SBI: Lueckmann et al. (2021), https://proceedings.mlr.press/v130/lueckmann21a.html. La verifica di calibrazione su parametri e osservazioni simulati ha riferimento in Talts et al., https://arxiv.org/abs/1804.06788. Nessuna di queste fonti garantisce che 4.096 circuiti siano sufficienti per il nostro caso: questo è ciò che l'esperimento deve verificare.
