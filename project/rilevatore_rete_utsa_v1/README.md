# UTSA: candidato multicanale e revisione in un unico gruppo

Solo rianalisi degli spike esistenti. Nessun training o nuova simulazione.
Richiede i risultati originali del job 144846 ancora su HPC e le cartelle SPK
originali. Verifica gli hash degli input: se diversi si ferma senza modificarli.
Controlli AutoMIND e rate sono quelli congelati dal job precedente.

## Operazione utente

Caricare rilevatore_rete_utsa_v1.zip in /scratch1/fmanisi/automind_sara_test/.
Eseguire in MobaXterm:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d rete_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e rilevatore_rete_utsa_v1.zip "$p"; bash "$p/rilevatore_rete_utsa_v1/avvia.sh"'
```

UN job ulow, 2 CPU, 12 GB, limite 2 ore (non stima di durata; attesa in coda esclusa).
Scaricare dal percorso stampato report_rilevatore_rete_utsa_da_condividere.tar.gz.
Non cancellare i risultati precedenti. Su fallimento condividere comunque archivio
e log; non rilanciare alla cieca.

## Dopo il job

Aprire prima DA_ANNOTARE: 16 PNG e SVG (2 per registrazione), con una sola scheda
RISPOSTE.csv. Scrivere per W01-W16 conteggio e tempi approssimativi, oppure incerto.
Possibile inviare tutte le risposte in un unico messaggio. Nessun bisogno di
indicare ampiezze o precisione al centesimo. I pannelli non mostrano output dei
rilevatori, soglie o condizione. Le finestre sono prefissate, escluse quelle del
precedente rapporto. La posizione temporale e la scala restano visibili.

## Contratto scientifico

Candidato esplorativo con parametri fissi: bin 100 ms; fondo mediana/MAD su 60 s;
almeno 3 e 20% dei canali attivi; soglia di inizio mediana + max(2,3 MAD scalate),
prosecuzione mediana + max(1,1.5 MAD scalate); entrambe rispettano il minimo di
canali. Unisce pause fino a 200 ms. Fondo interpolato ogni secondo. Nessuna ricerca
automatica per vincere sui cinque esempi annotati. Fondo denso e canali attivi
possono influire; non e' una prova statistica di sincronia o un metodo validato.

development_comparison.json confronta solo conteggi nelle cinque finestre gia'
annotate (non cieche, alcune selezionate per disaccordo). Uguali conteggi non
significano stessi eventi. La precisione visiva dichiarata non e' certificata.
L'ultimo evento vicino a 44.7 s ha fine sconosciuta. Non calcolare la sua durata
dal bordo del grafico.

Le nuove durate NON sono burst_width di AutoMIND e NON vanno usate direttamente
nel posterior originale. Prima di inferenza servono coerenza delle definizioni
tra simulazioni e osservazioni, controllo di supporto e PPC. Il problema dei rate
negativi nella precedente morfologia resta aperto; qui non si tagliano i valori
negativi e non si ricalcola quella morfologia.

I test sintetici non dimostrano riuscita HPC o correttezza biologica. PNG/SVG reali
vengono prodotti sull'HPC con Matplotlib; gli errori di rendering sono espliciti.
