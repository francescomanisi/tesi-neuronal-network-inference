# Controllo globale e locale del fondo — Contesto v1

Quattro bracci sugli stessi dati: v4.2, v4.3, v4.3 solo filtro e Contesto v1.
I primi tre sono congelati e devono riprodurre il job147844. Contesto v1 e
una nuova prova esplorativa: puo aggiungere o togliere candidati. Non e un
rilevatore validato, un posterior o una nuova simulazione AdEx.

## Avvio HPC

Caricare confronto_contesto_v1_fix2.zip in /scratch1/fmanisi/automind_sara_test:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n confronto_contesto_v1_fix2.zip
bash confronto_contesto_v1_fix2/avvia.sh
```

Lo ZIP contiene gia la cartella; non aggiungere un secondo -d. Ogni avvio
crea una run distinta e invia un solo job. Sul login: integrita e presenza;
sul compute: test, calibrazione, analisi e figure. Nessuna installazione.
8 CPU, 16 GB, ulow, limite 4 ore (non e una previsione della durata).
Il job precedente impiegava pochi minuti per l'analisi; qui si aggiungono
calibrazione, contesto e figure. Il tempo effettivo viene registrato nei JSON.
Scaricare il percorso stampato, terminante in report_confronto_contesto.tar.gz.
Estrarlo e aprire APRI_QUI.html. Anche i fallimenti producono log e censimento.

## Dati e calibrazione

- 48 controlli separati di calibrazione: tonico, deriva lenta, blocchi,
  singolo canale; 60/120/200 unita; quattro semi/livelli per combinazione.
  Target empirico aggregato 0.1 eventi/min. Nella prova di sviluppo kappa=4,
  16 eventi su 160.08 minuti. Non e una garanzia per dati futuri o ogni regime.
- 98 casi gia osservati: 50 nativi (12 circuiti con originale e tre semi,
  Sara e iPSC), 8 UTSA, 40 controlli. Etichetta development_existing.
- 64 nuovi controlli con semi disgiunti: 40 delle otto famiglie pregresse e
  24 negativi con diverse unita/livelli. Etichetta validation_new. Regola
  congelata prima della verifica; validazione interna ai generatori, non biologica.
- 3 challenge con drive comune rapido: unlabelled_challenge, senza imporre zero.

Totale: 165 confronti +48 calibrazione. Le annotazioni UTSA sono gia viste:
regioni incerte e conteggi senza tempi restano separati. 0831770 non ha verita
annotata certa: il raster mostra anche coattivazioni, non imponiamo zero burst.
Le finestre UTSA di recupero sono scelte dal report precedente.

## Risultati

Figure a quattro bracci: rate lineare dove disponibile, occupazione, raster,
marcatori. Dettagli dei tre circuiti, Sara/iPSC e recuperi UTSA. Grafici di
media/soglia, punteggio/kappa e supporto. I punti di soglia rappresentano
candidati su durate diverse: non sono una curva istantanea.

RISULTATI.csv: eventi nativi e ancore distinti, IBI/CV dopo20, altezza, D legacy.
CONTROLLI_NOTI.csv e CONTROLLI_AGGREGATI.csv: TP/FP/FN, extra/min e errori
IBI/CV, abbinamento uno a uno; sviluppo e nuovi casi separati.
CONTESTO_CANDIDATI.csv: tutte le durate, anche scarti, non testabili, duplicati.
CONTESTO_DIAGNOSTICA.csv: contesto globale descrittivo e censimento.
CALIBRAZIONE.csv e calibration_model.json: campione, esposizione e soglia.
ANNOTAZIONI_UTSA.csv, CANDIDATI.csv: finestre e diagnostica dei parenti.
CENSIMENTO.csv, run_status.json, figure_status.json: guasti espliciti.

Stessi spike, rate ufficiale, griglia, smoothing, rumore e formule MK1.
Tutte le unita eccitatorie native, senza canali artificiali. Il nuovo nucleo
decisionale non ridefinisce inizio/fine fisiologici: conserviamo geometria
proposta e ancoraggio MK1. Il filtro conserva la proprieta delle ancore v4.2.
Nessun nuovo training o ranking globale delle 1024 righe.

Un conteggio inferiore, un CV alto o una distanza piccola non certificano gli
eventi. D legacy mantiene convenzioni pregresse non omogenee (IBI simulato
dopo20, reale intero) ed e solo descrittiva. Leggere METODO.md per le formule.

33 test locali riusciti, una integrazione MK1/SciPy/Brian2 da eseguire sul
compute prima dell'analisi. SHA256, AST, LF e semi disgiunti controllati.
Le immagini finali vengono prodotte e controllate per errori nel job HPC.

Correzione fix1: risolto il metodo temporary mancante nel test HPC del job147877.
L’errore avveniva prima dell’analisi: nessun risultato scientifico di quella run.
Rilevatori, calibrazione, dati, semi, riferimenti e risorse identici alla v1.
Aggiunto controllo locale della cartella temporanea anche senza dipendenze HPC,
e messaggio esplicito nel report se falliscono i test preliminari.

Correzione fix2 dopo job147878: il grafico legge la durata dal record misurato,
non dalla scheda nativa che non contiene duration_s. I test dei grafici sono
ora separati da MK1, per eseguirli localmente con Matplotlib. Prodotti 17 PNG
e verificati CSV, HTML, archivio; eseguita anche la pipeline con48 calibrazioni
e un controllo pregresso. Nessun nuovo seme di verifica usato in questi test.
Rilevatore e calibrazione invariati. Rimane da rieseguire l'integrazione HPC.
