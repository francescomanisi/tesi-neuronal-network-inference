# Posterior allargato con l'altezza (ablazione 4 contro 5 statistiche)

Domanda: se il posterior riceve anche l'altezza media dei picchi (`burst_peak_fr_mean`), propone
circuiti diversi? Le loro simulazioni hanno burst di altezza piu' vicina a quella reale?

Cosa fa il job (un solo sbatch, 16 CPU, 64 GB, limite 12 h, stima 5-9 h):

1. **Staging** della tabella di training degli autori (`training.zip`, SHA256 verificato): stesso QC del
   pool NSF (102.526 righe) + altezza finita > 0. Le righe con altezza non valida escono da entrambi i bracci.
2. **Due training** in parallelo sulle stesse righe e sullo stesso split per gruppo: `nsf4` (IBI medio,
   CV, larghezza, offset) e `nsf5` (le stesse + altezza). Architettura del pilota; dettagli nostri, non degli autori.
3. **Bersagli**: le stesse finestre del job 146611 / 146901 (Glutamate 1020-1220.1 s; iPSC DIV20 370-570.1 s),
   statistiche dell'analisi originale, file copiati e verificati per hash.
4. **Campionamento** con la ricetta della Demo 2: 4000 proposte nel cubo dei parametri, le 20 piu' dense.
   Il supporto del bersaglio nel training viene misurato e riportato; fuori supporto si procede comunque
   ma il braccio e' etichettato FUORI SUPPORTO (non e' un'inferenza valida).
5. **80 simulazioni** (2 bersagli x 2 bracci x 20 candidati, un seme fissato e uguale nei due bracci),
   analisi originale `compute_spike_burst_features`.
6. **Report**: `APRI_QUI.html` con le gallerie migliori10 nello stesso layout del job 146901
   (raster simulato | reale, rate sotto, intera finestra e primo burst), il censimento completo e una figura
   di confronto per bersaglio con i 20 candidati di ciascun posterior e il valore reale di ogni statistica.

Classifica dentro ogni braccio: D4 (regola Demo 2). Per tutti i candidati si riportano anche D5 e il
rapporto altezza simulata / reale. Rate per neurone (simulazioni) e per canale (dati) non sono unita'
equivalenti: l'altezza confronta numeri, non una calibrazione MEA.

## Avvio

Caricare `posterior_altezza_v1.zip` in `/scratch1/fmanisi/automind_sara_test/` e lanciare:

```bash
cd /scratch1/fmanisi/automind_sara_test && rm -rf posterior_altezza_v1 && unzip -q posterior_altezza_v1.zip -d posterior_altezza_v1 && bash posterior_altezza_v1/avvia5.sh
```

A fine job scaricare `report_posterior_altezza.tar.gz` dal percorso stampato e aprire `APRI_QUI.html`.
Prima della parte scientifica il job esegue i test, inclusa una prova di training e campionamento su dati
sintetici nell'ambiente HPC. I modelli addestrati (.pickle/.pt) restano sull'HPC.
