# Verifica del rilevatore UTSA — fase 1

Diagnostica e preparazione della revisione manuale. NON e' ancora una validazione
biologica conclusa. Non cambia SpiQ, dati, posterior o impostazioni originali.

Il rate usa lo stesso preprocessing AutoMIND. Il detector originale viene
richiamato con rapporto ufficiale, 0.5 e 0.2. Nel codice degli autori il rapporto
moltiplica il massimo entro burst_max_window; il risultato e' una soglia di
prominenza se use_burst_prominence e' vero, di altezza altrimenti. Non e' sempre
una semplice soglia di altezza. Le impostazioni effettive e le sorgenti delle
funzioni utilizzate sono archiviate dal job.

Confrontiamo la traccia intera con finestre da 200.1 s, incluso il resto finale
(marcato come piu' corto). Il rate locale e' un taglio del rate globale: mantiene
lo smoothing, ma il detector risente del contesto, del massimo e dei bordi.
Non concatenare IBI attraverso finestre; i bordi degli eventi sono esportati.
Le 4 statistiche seguono le formule temporali degli autori senza calcolare la
matrice quadratica delle correlazioni fra burst. Con meno di 3 eventi sono
lasciate vuote, anche se AutoMIND puo' restituire CV=0 con soli due eventi.

## Avvio

Caricare validazione_burst_utsa_v1.zip in /scratch1/fmanisi/automind_sara_test/.

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d burst_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e validazione_burst_utsa_v1.zip "$p"; bash "$p/validazione_burst_utsa_v1/avvia_validazione.sh"'
```

Un job ulow, 2 CPU, 24 GB, limite 3 h. Non sono nuove simulazioni.
Scaricare report_validazione_burst_utsa_da_condividere.tar.gz dal percorso stampato.
Codice 3 = risultati parziali/errori tecnici, non rifiuto biologico del dato.
Il report include sorgenti, configurazione, log e stato finale anche su fallimento.

## Lettura

Aprire recordings/<registrazione>/index.html dopo aver estratto l'archivio.
Gli SVG sono immagini vettoriali apribili nel browser e zoomabili, senza librerie
grafiche da installare. La panoramica conserva minimi e massimi di ogni pixel
temporale per non nascondere picchi stretti. Ogni zoom contiene raster di tutti
i canali e sei righe con marcatori. La scala rate e' locale, dichiarata.

Esaminare prima rate e raster, poi i marcatori. Compilare windows_to_review.csv
e aggiungere in manual_events.csv eventi con inizio/fine/picco, etichetta
burst/not_burst/uncertain, revisore e note. Gli eventi non proposti da alcun
detector vanno aggiunti: altrimenti non si possono valutare i falsi negativi.
I primi tre zoom sono prefissati (inizio, centro, fine); gli altri, al massimo
tre, sono arricchiti di disaccordi e non rappresentano la prevalenza di errori.
Non calcoliamo precisione/recall prima di avere annotazioni indipendenti.

L'errore morfologico dell'inventario viene riprovato sui segmenti completi con
QC immutato. morphology.json contiene errore, traceback, dt, estremi e negativi
del rate. Non si tagliano valori negativi e non si modifica il QC per ottenere
curve. I profili sono salvati solo se realmente calcolabili. Questa fase non
ricalcola distanze dalle simulazioni ne' dichiara supporto del training.

I test locali sono sintetici: non dimostrano la correttezza dell'installazione
AutoMIND sull'HPC. L'esecuzione reale e la revisione manuale restano da fare.
