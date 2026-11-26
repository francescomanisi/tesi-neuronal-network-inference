# Vicini dopo 20 s: il ritmo irregolare e della rete o del seme?

Nella ricerca dei vicini con statistiche che escludono i primi 20 s, i circuiti
del training piu vicini a Sara Glutamate e all'iPSC DIV20 hanno spesso un ritmo
irregolare (CV degli intervalli fra burst dopo 20 s alto). Questo job controlla se
quel ritmo si ripete simulando gli stessi circuiti con semi nuovi. Non addestra
nulla e non campiona dal posterior.

## Circuiti (fissati prima del lancio, scelta a posteriori)

* Vicini di Sara (primi 5 per D_late): riga_0240122, riga_0135112, riga_0693289,
  riga_0407325, riga_0831770.
* Vicini dell'iPSC (primi 5): riga_0736496, riga_0199961, riga_0547729,
  riga_0524257, riga_0857462. I 10 circuiti sono tutti diversi.
* Controlli metronomici: riga_0478747 (101 burst dopo 20 s, CV 0.007) e
  riga_0012969 (63 burst, CV 0.006). Regola: fra le righe misurate del job 147140
  non gia fra i vicini, con CV dopo 20 s < 0.02 e almeno 30 burst dopo 20 s
  (15 candidate), le 2 con piu burst dopo 20 s.

Le liste dei vicini sono state ricalcolate da `preparazione/prepara_protocollo.py`
(non nello ZIP) dai dati del job 147140: coincidono con quelle richieste. Il pool
del job 147140 (1024 righe di train/validation/test gia filtrate dal QC originale)
non e un campione del prior: 3 vicini sono in validation o test.

## Cosa esegue

1. Verifica SHA256 del pacchetto, dei moduli AutoMIND installati, del contratto
   del simulatore, di prior, opzioni MK1, staging NSF (theta, split e semi di ogni
   circuito) e dei 12 raw/params originali.
2. Rimisura i 12 raw originali e i 2 dati reali con la misura del job 147140
   (`compare_extract.measure_both`, copia identica): tutte le 200 unita exc
   native, formato a 25 kHz, v4.2 + ancoraggio v2 e rilevatore ufficiale
   AutoMIND. Il backend del pacchetto `verifica_vicini_pilota_v1` (vista proxy a
   60 canali) NON e confrontabile con `remeasured/<task>/result.json` e non viene
   usato per la misura.
3. Gate: ancore, tempi dei burst (1e-9 s), 5 statistiche v4.2 e 5 ufficiali
   (rtol 1e-8, atol 1e-10) devono coincidere per tutti i 14 riferimenti; se uno
   fallisce le simulazioni nuove non partono.
4. 36 simulazioni nuove di 200.1 s: ogni circuito con le coppie
   `202610211,202610311`; `202610212,202610312`; `202610213,202610313`.
5. Report: statistiche dopo 20 s (n burst, IBI, CV ddof=0, CV2 locale),
   larghezza e offset ufficiali (tutti i burst e solo quelli con picco >= 20 s),
   le 4 statistiche intere v4.2 e quelle del rilevatore ufficiale con il numero
   di picchi, D_late, mediana/min/max fra i semi e valore del seme originale.
   Etichetta per circuito fissata prima: "irregolare riproducibile" se CV dopo
   20 s >= 0.2 in almeno 2 semi su 3; "metronomo" se <= 0.05 in almeno 2 su 3;
   altrimenti "dipende dal seme". Nessun intervallo di confidenza o p-value.

I dati reali (finestre di spike del job 146611) sono inclusi nello ZIP come NPZ
senza pickle (`reale_*_spikes_window.npz`), con SHA256 uguale ai pin del job
147140; se l'originale sull'HPC esiste deve avere lo stesso hash.

## Avvio HPC (un solo comando)

Caricare `vicini_cv_dopo20_v1.zip` in `/scratch1/fmanisi/automind_sara_test`, poi:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n vicini_cv_dopo20_v1.zip -d vicini_cv_dopo20_v1 && bash vicini_cv_dopo20_v1/avvia_vicini_cv.sh
```

Il launcher crea una cartella nuova sotto `vicini_cv_dopo20/`, copia il codice e
invia un job `vicini_cv`: partizione ulow, 4 CPU, 32 GB, limite 6 h, al massimo
4 task in parallelo, timeout 1 h per task, stop cooperativo su USR1 10 min prima
del limite. Stima: rimisure ~15 min, 36 simulazioni ~1.5-2.5 h (una simulazione
di 200.1 s richiedeva 4-6 min, piu ~3 min di misura), esclusa la coda.

## Cosa restituire

Il file stampato dal launcher:
`.../vicini_cv_dopo20/<run>/report_vicini_cv_dopo20.tar.gz` (anche in caso di
errore). Contiene `APRI_QUI.html`, `RAPPORTO.md`, `RISULTATI.csv`,
`RIEPILOGO_CIRCUITI.csv`, `summary.json`, `original_reproduction.json`, figure,
log, tracce di rate v4.2 e il codice. Raw pickle e spike nativi restano sull'HPC.

## Limiti tecnici

Lock atomico del run (un secondo coordinatore esce con 75), gruppi di processi,
timeout per task, scadenza software, trap EXIT nello script Slurm che genera il
report se l'archivio manca. Un kill -9, un guasto del nodo o il disco pieno
possono impedire l'archivio; i file scritti restano sull'HPC. Nessun riavvio
automatico. I test (`test_*.py`) usano fixture e simulatore sostituito; girano
anche sul nodo prima del job.
