# Risultati del primo pilota Gigante SBI

Data 2026-10-22. Questi sono risultati di esecuzioni reali del C e di un posterior neurale addestrato; non sono prove sui dati MEA.

## Cosa è stato verificato

La versione Dropbox è stata compilata con Clang 23.1.4 a -O3, senza fast-math. Il C ricevuto rimane identico alla fonte. L'uscita è mediata su tutti i passi in bin di 2 ms; non si usa la decimazione per simulare conteggi integrati. La versione estesa e quella originariamente allegata hanno stdout identico nel test con estensioni spente. Sono passati 18 test, compresi semi, parametri indipendenti tra thread, conservazione dei conteggi, censura, assenza di eventi, flow su distribuzione nota e importatore MEA.

La revisione ha individuato un rischio reale da dizionario mutabile condiviso: nel preflight 7 righe su 512 differivano dalla rigenerazione corretta. Quel preflight è marcato superseded, non entra nei risultati qui presentati. Il campione finale è stato rigenerato integralmente, conserva i 37 parametri effettivi di ogni circuito e sette circuiti sono stati risimulati indipendentemente con identità esatta delle statistiche. Il target PPC viene anch'esso ricostruito e controllato prima della pubblicazione del report.

## Il regime con ringing esiste nel simulatore, con un'estensione

Sono state effettuate 18 simulazioni al punto fornito: dt 0.1/0.05/0.025 ms, transfer interpolata/esatta, deterministico e due seed stocastici. La durata mediana degli episodi stocastici varia da 1.036 a 1.054 s in queste prove; il profilo non scompare con il passo più fine. Tutti i sei controlli deterministici non mostrano episodi dopo il burn-in. Il transitorio iniziale deterministico converge tra i passi e viene escluso dal training.

Questo sostiene la plausibilità numerica del profilo a quel punto, non prova equivalenza delle distribuzioni degli intervalli. I conteggi, il CV e i massimi secondari variano tra realizzazioni; due seed e pochi intervalli sono insufficienti per certificarne la distribuzione. Il ringing è lento (~4 Hz). Inoltre il punto usa SFA e il drive sovralineare -x: non è il solo modello pubblicato nel 2015. Il drive sovralineare è fenomenologico, non una corrente NMDA biofisica.

## Dataset e rete davvero addestrata

512 circuiti da prior locale IID; 363 train, 77 validation e 72 test. Sono inferiti w_exc, w_inh, tau_STD e g_SFA, con gli altri parametri fissati. Il prior locale della figura è stretto: non stiamo ricostruendo arbitrariamente 17 variabili né dimostrando una sostituzione universale di AutoMIND.

Generazione: 211.4 s (3.52 min), quattro worker su questo computer. Il campo sum_simulation_wall_s somma le durate dei sottoprocessi, NON il tempo CPU misurato. I tempi di fit qui sotto escludono importazione librerie, compilazione, simulazione e diagnostiche; non sono stime garantite per l'HPC.

È stato addestrato un neural spline flow condizionale nuovo, con tre trasformazioni, 8 bin spline e due strati nascosti da 64 unità. Parametri in coordinate logit del prior; log1p e standardizzazione delle caratteristiche calcolata solo sul train, checkpoint dalla validation ed early stopping. Non viene usato alcun checkpoint AutoMIND.

| Circuiti nel train | NLL sul medesimo test (più bassa è meglio) | Fit, secondi |
|---|---|---|
| 128 | 7.957 | 1.75 |
| 256 | 7.344 | 2.47 |
| 363 | 7.212 | 3.27 |

La baseline prior sullo stesso test ha NLL 8.038. Quindi aumentando i dati la rete apprende informazione utile. NLL non significa percentuale di burst corretti e non misura somiglianza diretta di una traccia.

## Recupero dei parametri e incertezza

64 casi sintetici heldout. Per un intervallo nominale al 90%, la verità dovrebbe risultare coperta circa nel 90% dei casi, con variabilità dovuta al campione finito. L'ampiezza qui è misurata nella coordinata 0–1 del prior (l'intervallo centrale 90% del prior stesso ha ampiezza 0.9).

| Parametro | Copertura osservata al 90% | Ampiezza media dell'intervallo |
|---|---|---|
| w_exc | 81.2% | 0.759 |
| w_inh | 92.2% | 0.669 |
| tau_STD | 79.7% | 0.286 |
| g_SFA | 85.9% | 0.837 |

Il recupero della depressione è il segnale più informativo: errore medio del punto mediano in unità del prior 0.079, contro 0.288 usando il centro del prior. Però la copertura è inferiore al nominale: la rete può essere troppo sicura. g_SFA resta quasi non identificato; l'errore del punto è sostanzialmente quello del prior. Non possiamo dichiarare il posterior già calibrato o pronto a inferire meccanismi biologici. Il mancato rigetto dei test marginali SBC non annulla questa osservazione: SBC da sola non basta.

## Simulazioni predittive

Il report distingue i primi campioni non selezionati e le dieci più vicine. Il target principale è il primo caso test con almeno tre episodi completi; questa regola usa l'osservazione, non la riuscita della ricostruzione. Tutti i casi scelti restano nella calibrazione, inclusi i silenti.

Sul singolo target illustrato la distanza mediana standardizzata è 0.215 per 12 posterior PPC e 1.148 per 12 prior PPC. È un confronto locale e su un solo target, non un vantaggio globale dimostrato.

C'è anche una prova separata sul punto della figura con seed nuovo: 5 episodi, durata mediana 1.048 s, CV 0.733 da soli 4 intervalli. I primi campioni posteriori includono un episodio con profilo oscillante simile, ma anche episodi troppo brevi o con plateau più lungo. Le durate mediane delle 12 nuove realizzazioni variano da 0.299 a 1.436 s: la forma non è riprodotta in modo affidabile per ogni estrazione. Scegliere solo il caso più bello nasconderebbe questo limite.

## Cosa fare dopo

Il prossimo passo è valutare il pacchetto sul cluster e poi confrontare 1024/2048 circuiti con test indipendenti e più casi di calibrazione. Se g_SFA resta poco informativo, più dati di training da soli potrebbero non bastare: occorre analizzare sensibilità, degenerazioni e descrittori della forma. Per il CV sono utili osservazioni più lunghe e ripetizioni, con training coerente alla nuova finestra.

Prima di Sara/iPSC serve un modello di osservazione MEA: rate per canale e rate per neurone non coincidono. L'importatore esplorativo è pronto ma richiede un guadagno dichiarato, non una conversione scelta per abbellire i risultati. Una futura osservazione con campionamento E/I e guadagno come nuisance richiede riaddestramento. Non è ancora stato eseguito un confronto sperimentale scientificamente validato.
