# posterior_csv_altezza_v43_v1 — AutoMIND classico contro AutoMIND con altezza, rilevatore v4.3

## Cosa fa

Ripete l'esperimento "4 contro 5 statistiche" del job 147757 cambiando una sola cosa: il
rilevatore che misura il dato sperimentale e le nuove simulazioni passa da **v4.2** a **v4.3**.

| Fase | Procedura |
|---|---|
| Posterior | I due NSF già addestrati nel job 147742 sul CSV completo degli autori (102.541 righe valide): **4 statistiche** (IBI medio, CV degli IBI, larghezza, offset; il condizionamento classico di AutoMIND) e **5 statistiche** (le stesse + altezza media dei picchi). Non vengono riaddestrati. |
| Dato sperimentale | Sara Glutamate e iPSC DIV20 (stesse finestre, fissate per hash), misurati con **v4.3** |
| Inferenza | Ricetta Demo 2: 4.000 proposte nel prior, i 20 circuiti a densità più alta, per ogni posterior e ogni dato |
| Simulazioni | 2 posterior × 2 dati × 20 circuiti = **80 simulazioni nuove**, simulatore AutoMIND invariato, semi appaiati per indice |
| Verifica | Reale e simulato misurati con v4.3; l'estrattore originale degli autori è conservato come diagnostica |

Classifica dei circuiti: D5 = Σ |log10(sim) − log10(reale)| sulle 5 statistiche, uguale nei due bracci;
D4 (solo tempi) è riportata a parte.

## Che cosa c'è di nuovo rispetto al job v4.2

- `mk1_backend_v43.py`: stessa misura del backend congelato (rate a segno, ancoraggio v2,
  formule dell'autore), con gli eventi presi da `detector_v43.py`.
- `detector_v41b.py` e `detector_v43.py`, copie identiche a quelle validate, con l'hash fissato in `PROTOCOLLO.json`.
- `confronto45.py`: figure per la tesi in `FIGURE_TESI/`. Sono cinque figure: le prime quattro
  per ciascun dato reale, l'ultima un riepilogo unico su entrambi.
  - **A**: distribuzione a posteriori dei 28 parametri nei due modelli.
  - **B**: quanto ogni parametro si sposta e si restringe aggiungendo l'altezza.
  - **C**: le 5 statistiche delle simulazioni contro il dato reale, con l'errore per statistica.
  - **D**: rate del dato reale e del circuito migliore di ciascun posterior.
  - **E**: riepilogo su entrambi i dati di altezza simulata/reale, D4 e D5.
- `campiona5.py` salva anche le 4.000 proposte del posterior (`sampling/posterior_samples.npz`),
  usate per le figure A e B. I 20 circuiti simulati sono scelti esattamente come prima.

## Nomi dei bracci

Le cartelle restano `csv4_v42` e `csv5_v42` perché sono i nomi con cui i due fit sono stati
addestrati e firmati nel job 147742: il recupero li verifica per hash. **Le misure in questo
run sono tutte v4.3** (`measurements/v43/`, `MEASUREMENT_CONTRACT` in `contratto5.py`). Nelle
figure i bracci si chiamano "4 statistiche (classico)" e "4 + altezza".

## Avvio su HPC

Caricare `posterior_csv_altezza_v43_v1.zip` in `/scratch1/fmanisi/automind_sara_test`, poi:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n posterior_csv_altezza_v43_v1.zip -d posterior_csv_altezza_v43_v1
bash posterior_csv_altezza_v43_v1/avvia_recupero.sh
```

Il lanciatore fa questi controlli:
- verifica il pacchetto (SHA256, LF), il CSV di training, il prior e le finestre reali;
- copia in un run nuovo i due fit del run 147742, verificandoli per hash; il run sorgente resta in sola lettura;
- rifiuta di partire se un job `csv_alt_v43` è già in coda.

Se manca un fit si ferma: non riaddestra mai. Poi invia un solo job: partizione `ulow`, 16 CPU,
64 GB, limite 12 ore. Il job non addestra nulla; fa solo misure, campionamento, 80 simulazioni e report.

All'inizio il job esegue i test del pacchetto. Alla fine produce `report_csv_altezza_v43.tar.gz`;
il percorso esatto viene stampato al lancio. Si apre da `APRI_QUI.html`, con questi contenuti:
- `APRI_QUI.html`: indice, stato, le quattro gallerie Top10 nel layout classico della Demo 2 e le figure per la tesi;
- `FIGURE_TESI/INDICE.html`: le figure A–E con didascalie;
- `TUTTI_ESITI.csv`: tutti gli 80 esiti, con D4, D5 e il rapporto altezza simulata/reale;
- `RIFERIMENTI_COMUNI.csv`: le distanze con entrambi gli estrattori (v4.3 e originale);
- `TRANSITORIO.csv`: CV e altezza sull'intera finestra e dopo 20 s (solo diagnostica).

Per riprendere dopo un'interruzione, a job terminato:

```bash
bash /percorso/del/run/code/avvia_confronto.sh --resume /percorso/del/run
```

## Limiti dichiarati

- Training sulle statistiche originali del CSV, ingresso e verifica con v4.3: è un esperimento
  esplorativo con estrattori diversi. La loro compatibilità non è dimostrata dal controllo di supporto.
- L'altezza delle simulazioni (rate per neurone) e quella dei dati (rate per canale) non sono
  unità fisicamente equivalenti: il confronto è numerico.
- I Top10 sono scelti dopo la PPC: non misurano la calibrazione del posterior.
- I test locali verificano il codice su dati artificiali; i risultati scientifici esistono solo dopo il job HPC.
