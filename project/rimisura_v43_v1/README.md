# Rimisura v4.2 / v4.3 di tracce gia simulate (esplorativo)

Questo job NON simula e NON addestra nulla. Rimisura tracce gia simulate con due rilevatori di burst:

* **v4.2** (congelato, quello usato finora);
* **v4.3** = v4.2 con UNA sola modifica, dichiarata prima di questo job e non sintonizzata: nel calcolo del
  rumore di `detector_v41.episodes` il pavimento fisso di 1 canale diventa
  `max(1 canale, sqrt(fondo lento dell'occupazione))`, per entrambe le scale (fondo 10 s e 30 s) e per le
  surrogate. File nuovi: `detector_v41b.py` (copia di `detector_v41.py` con la sola riga del rumore cambiata) e
  `detector_v43.py` (copia di `detector_v42.py` che importa `detector_v41b`). I file congelati non sono toccati.

v4.3 e esplorativa. Nelle registrazioni UTSA le finestre W/V/T erano gia note durante lo sviluppo (non cieche);
solo le finestre cieche U sono rimaste invariate in locale (36/37 burst annotati trovati, come v4.2).

## Cosa esegue

1. Verifica SHA256 del pacchetto, dei moduli riusati (copie identiche del job 147745), dei rilevatori nuovi,
   delle fixture, delle opzioni MK1 e dei moduli AutoMIND installati.
2. **Fase 1** (obbligatoria): le 50 tracce del job 147745 (12 circuiti x {seme originale, 3 semi nuovi} + Sara e
   iPSC reali). Per ogni traccia: SHA256 del raw e semi, misura v4.2 identica al 147745 (200 unita E native,
   25 kHz, rate ufficiale a segno, ancoraggio v2, formule MK1) e misura v4.3 con lo stesso backend
   (`misura_v43.BackendV43`: cambia solo il metodo `events`). **Controllo**: ancore, tempi (1e-9 s), altezze e
   statistiche v4.2/ufficiali (rtol 1e-8, atol 1e-10) devono coincidere con il 147745; se un solo task fallisce i
   numeri v4.3 non sono usati e la fase 2 non parte.
3. **Fase 2** (a tempo, risultati parziali dichiarati): le 1024 righe del job 147140 (7 raw mancanti restano
   mancanti). Prima 20 righe di controllo (row_id minore) misurate anche con v4.2, poi tutte con v4.3 in una
   permutazione fissa (seme 20261021). Alla scadenza software la fase 2 si ferma; il report della fase 1 resta
   completo.
4. Report: per traccia e per rilevatore tempi e altezze dei burst, burst dopo 20 s, IBI/CV/CV2 dopo 20 s,
   larghezza, offset, D_late (bersagli reali v4.2 del 147745 e, a parte, bersagli reali rimisurati con v4.3),
   burst tolti/aggiunti da v4.3; etichette per circuito con la regola del 147745 sotto v4.2 e v4.3; fase 2:
   distribuzioni del CV dopo 20 s, primi 10 vicini di Sara e iPSC, AUC dei parametri (irregolari >= 0,3 contro
   metronomi < 0,1, 500 bootstrap). Attese scritte prima del lancio in `PROTOCOLLO.json`
   (`expectations_declared_before_run`), non usate come criterio di successo.

## Avvio HPC (un solo comando)

Caricare `rimisura_v43_v1.zip` in `/scratch1/fmanisi/automind_sara_test`, poi:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n rimisura_v43_v1.zip -d rimisura_v43_v1 && bash rimisura_v43_v1/avvia_rimisura.sh
```

Il launcher verifica gli hash (anche i 48 raw della fase 1), crea una cartella nuova sotto `rimisura_v43/` e
invia un job `rimisura43`: partizione ulow, 16 CPU, 64 GB, 12 h, 10 worker (limite di memoria 5,5 GB di RSS per
worker: oltre, il task e un guasto tecnico), timeout 30 min per task, USR1 20 min prima del limite (stop
cooperativo), scadenza software della fase 2 a ~11 h. Stima: test sul nodo ~5 min, fase 1 ~5-10 min, fase 2
~1 h (circa 30 s per riga e worker), esclusa la coda.

## Cosa restituire

Il file stampato dal launcher: `.../rimisura_v43/<run>/report_rimisura_v43.tar.gz` (prodotto anche in caso di
errore, dalla trap EXIT dello script Slurm). Contiene `APRI_QUI.html`, `RAPPORTO.md`, i CSV, `summary.json`, i
controlli di riproduzione, `fase1/<task>/analysis.json` e `fase2/<riga>/analysis.json`, figure, log e codice.
Raw pickle, spike nativi e rate della fase 2 restano sull'HPC.

## Limiti tecnici

Lock atomico del run (un secondo coordinatore esce con 75), gruppi di processi, timeout per task, scadenza
software, report di emergenza che legge i risultati parziali dei task. Un kill -9, un guasto del nodo o il disco
pieno possono impedire l'archivio; i file scritti restano sull'HPC. I test (`test_*.py`, inclusa la regressione
v4.3 contro la prova locale) girano anche sul nodo prima del job.
