# Protocollo v2: rilevamento di episodi di rete UTSA

Stato: ipotesi da verificare, non metodo validato. Parametri fissati in
`detector_v2.CONFIG` prima di eseguire v2 sui dati reali. Non si cambiano dopo
aver letto le annotazioni di verifica.

## Problema da v1
v1 conta i canali con almeno uno spike in bin da 100 ms contro mediana/MAD su 60 s.
Nelle 16 finestre di sviluppo perde episodi deboli o su fondo tonico alto (W01,
W06, W14: 1-5 canali sotto soglia) e accetta una fluttuazione di un solo bin
(W05, 304.05 s). Abbassare la soglia o imporre una durata minima non risolve:
il primo aumenta le rilevazioni nel fondo tonico, il secondo rischia burst brevi veri.

## Ipotesi v2
1. Un canale tonico non deve contare solo perche' e' attivo: conta se aumenta
   rispetto al proprio fondo.
2. Un episodio di rete e' un aumento congiunto di piu' canali, che non si spiega
   con coincidenze casuali dell'attivita' individuale.
3. La persistenza si misura come area in eccesso calibrata sul nullo, non come
   durata minima rigida.

## Algoritmo (scala temporale 100 ms)
- Fondo per canale: media del canale nei bin in cui gli ALTRI canali sono nella
  meta' piu' quieta (quantile 0.5 dell'occupazione), finestra centrata di 60 s,
  ancore ogni 1 s, minimo 0.1 Hz.
- Elevazione: bin elevato se conteggio >= minimo c con P(Poisson(fondo*0.1 s) >= c) <= 0.05.
  Il Poisson e' un riferimento operativo.
- E(k): canali elevati nel bin k.
- Nullo: 20 surrogate. Ogni riga della matrice di elevazione viene spostata
  circolarmente di un ritardo indipendente in [2, 30] s con segno casuale.
- Soglia di prosecuzione: E > quantile 0.95 locale del nullo (60 s) ed E >= 2.
  Unione di pause <= 200 ms (come v1).
- Accettazione: area = somma(E - mediana nulla)+ * 0.1 s. Si accetta se supera la
  soglia oltre la quale le surrogate producono <= 0.1 episodi/min (per registrazione).
- Controllo di calibrazione: 5 surrogate indipendenti con soglie gia' fissate.
  Il tasso di episodi accettati deve restare vicino a 0.1/min.
- Sensibilita' dichiarata, NON usata per scegliere: tassi 0.05 e 0.2/min.
- Diagnostica per evento: canali reclutati, picco, area, tasso nullo all'area,
  censura ai bordi, pausa e rapporto di avvallamento dal precedente (doppiette).

## Assunzioni del surrogate
Conserva per ogni canale: numero di bin elevati, autocorrelazione (inclusi i burst
del singolo canale) e non stazionarieta' oltre ~30 s. Rompe l'allineamento fra
canali a scala 0.1-2 s. Rimuove anche la co-modulazione lenta comune fra 2 e 30 s,
che non e' burst ma puo' rendere il nullo permissivo (piu' rilevazioni). Il giunto
circolare unisce fine e inizio. Assume che sotto il nullo i canali siano
indipendenti alla scala dei burst. In registrazioni dominate da burst frequenti
le coincidenze casuali aumentano e la sensibilita' cala: e' un limite atteso.

## Controlli
- v1 ricalcolato con `candidate_v1.py`, identico byte per byte. Riproduzione
  confrontata con l'hash degli eventi del job 144876.
- AutoMIND originale: eventi congelati del job 144846 (global/local, official/r05/r02).
- Rate AutoMIND invariato. I rate negativi restano una questione aperta separata,
  senza clipping.

## Sviluppo e verifica
- Sviluppo: 21 finestre gia' viste (W01-W16 e D01-D05 in `annotations_dev.json`).
  Non cieche, alcune arricchite di disaccordi. Servono a descrivere il
  comportamento, non a stimare l'accuratezza.
- Verifica: 2 finestre nuove da 20 s per registrazione, scelte in ordine fisso
  (600, 1500, 450, 1050, 1350, 750, 1650, 150, 900, 1700 s), a >= 20 s da ogni
  finestra gia' esaminata (rapporto 144846, sviluppo). Ordine casuale con seed
  20261013, etichette V01-V16, mappa in `SIGILLATO_aprire_dopo_annotazione/`.
  Pannelli senza uscite dei rilevatori.
- Sono finestre temporalmente separate di 8 registrazioni dello stesso organoide,
  NON repliche biologiche indipendenti.

## Matching (tolleranze prefissate)
L'annotazione deve cadere entro 0.3 s dall'intervallo di un rilevatore a intervalli
(v1/v2), oppure entro 0.5 s dal picco di un rilevatore puntiforme (AutoMIND).
Abbinamento uno a uno, il piu' vicino per primo. Categorie separate: matched,
missed, missed_edge, missed_uncertain, merged, merged_ambiguous, unlocated, split,
extra, extra_edge, extra_uncertain (vedi `matching.py`). Bordo = entro 0.5 s o
evento censurato. Non si riducono le categorie a una sola accuratezza;
precisione/recall solo sulle finestre di verifica cieche, con le incertezze dichiarate.

## Criteri di lettura, fissati prima della verifica
v2 migliora davvero v1 solo se nelle finestre V cieche riduce i missed interni
senza aumentare gli extra interni, e se il controllo di calibrazione resta
vicino a 0.1/min. Se fallisce, si documenta: non si ritoccano i parametri sulle
stesse finestre V chiamando il risultato verificato.

## Fuori ambito
Nessun training, inferenza, posterior, simulazione o rifacimento SpiQ. Le durate
v2 NON sono burst_width AutoMIND. Non si inseriscono nel posterior originale
senza una definizione coerente fra simulazioni e osservazioni. Nessuna
conclusione farmacologica o biologica da questo pilot.
