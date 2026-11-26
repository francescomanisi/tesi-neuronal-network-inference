# Controllo numerico v4.2 e figure dai raw salvati

Questo e un nuovo job di analisi, piu lungo del recupero JSON. Non simula e non allena reti.
Richiede i raw gia presenti sull'HPC, la selezione del job 145463 e le sue opzioni AutoMIND.

## Avvio

Caricare `controllo_v42_raw_v1.zip` in `/scratch1/fmanisi/automind_sara_test`, poi:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n -q controllo_v42_raw_v1.zip && bash controllo_v42_raw_v1/avvia.sh
```

Input predefinito: `/scratch1/fmanisi/automind_sara_test/verifica_v42/20261015T133454Z_2Rde55`.
Se spostato, passare quel percorso ad avvia.sh. Nessun input viene modificato.
Risorse: ulow, 8 CPU, 48 GB, limite 6 ore. Termine morbido del calcolo a 330 minuti.
Non e il job di recupero da pochi secondi: ricostruisce i rate di 559 raw in due viste
e ricalcola il detector per un campione di 24 viste. Il tempo effettivo dipende dal runtime.

## Tre verifiche

1. Per tutte le 559 simulazioni analizzate (1118 viste), ricostruisce il rate e i picchi ufficiali.
   Confronta AutoMIND e le formule applicate agli stessi picchi: tempi, altezze, larghezze,
   estremi, epoche e quattro feature. Tolleranza assoluta 1e-9, valori non finiti falliscono.
2. Confronta le feature e i picchi ufficiali ricostruiti con quelli salvati, tolleranza 1e-8.
   Ripete esattamente i semi MEA del vecchio job (20261015 + indice numerico S/B).
3. Per 24 viste scelte prima del nuovo calcolo, ricalcola v4.2 e la sua componente v4.1.
   Confronta i risultati con la cache e salva figure, eventi, rifiuti dell'ancoraggio,
   supporti sovrapposti e larghezze ufficiali che includono altri picchi.

Il campione e stratificato: 10 recuperati, 4 con aggiunte a casi gia misurabili,
4 con rifiuti di ancoraggio, 4 ancora non misurabili e 2 controlli invariati,
bilanciando le due viste. Ordinamento SHA256 dichiarato in audit.py.
Uno strato insufficiente viene documentato senza riempimento discrezionale.
I 17 raw esclusi per early stop nel vecchio run non sono rianalizzati.

Questi sono dati di sviluppo gia visti. Non si calcolano precisione/recall biologiche,
non si ottimizzano soglie, non si cambia il significato di burst. Un controllo interno
superato dimostra coerenza numerica, non la correttezza biologica dei nuovi eventi.
Le sovrapposizioni di larghezze e i duplicati rifiutati sono indicatori per la revisione,
non giudizi automatici di fusione/suddivisione sbagliata. Nessun clipping del rate.

## Cosa condividere

Scaricare `report_controllo_v42_raw.tar.gz` dalla directory stampata all'avvio.
Aprire `FIGURE/APRI_QUI.html` dopo aver estratto tutto l'archivio.
Contiene REPORT.md, CHECK_SUMMARY.json, CHECK_RESULTS.json, FAILURES.json,
EXAMPLE_SELECTION.json, TASK_PLAN.json, PROVENANCE.json e le figure sotto tasks/.

Ogni figura comprende rate ufficiale, attivita per canale a 100 ms e inviluppi breve/lungo.
Le fasce rosse sono i supporti degli eventi lunghi aggiunti. Per ogni esempio viene salvata
la traccia intera e fino a due zoom. Il raster di queste figure e discretizzato, non raw sub-ms.

Ogni worker ha log e risultato persistenti. Input mancanti, mismatch e timeout producono
esito parziale/fallito e un archivio diagnostico, senza trasformarsi in controlli superati.
Il preflight numerico sull'HPC esegue anche test reali scipy sui picchi piatti e sui burst
lunghi. Il PC di preparazione non dispone di tutte le dipendenze del runtime HPC.
