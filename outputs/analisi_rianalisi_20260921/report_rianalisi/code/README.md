# Rianalisi morfologica degli spike gia simulati

Nessuna nuova simulazione, nessun training, nessun dato UTSA.
Si esamina il pilota prior del job 142703, conservando gli originali.
Controlla 200 stati discovery e 21 stati delle ripetizioni; gli arresti precoci
restano censurati. Per i 89 casi completi legge simulation_raw.pickle e ricalcola
rate e rilevamento con le funzioni originali gia verificate. Confronta i tempi
dei picchi con quelli archiviati prima della nuova analisi. Non cambia soglie
del detector. Il riferimento e ricalcolato dagli spike originali del benchmark.

## Controlli e misure nuove

Prima di normalizzare ogni epoca, controlla ampiezza sopra baseline rispetto al
picco totale e alle fluttuazioni della baseline. Baseline: mediana tra -1 e -0.5 s;
fluttuazioni: MAD * 1.4826 dello stesso rate. Non e rumore strumentale e non sono
nuovi spike: e un controllo di qualita della finestra morfologica.

Criteri principali esplorativi: ampiezza >=5% del picco e >=5 volte la misura
delle fluttuazioni. Sensibilita dei conteggi su 2/5/10% e 2/5/10 volte. Le soglie
NON sono convalidate biologicamente; si riportano tutte senza sceglierne una in
base al migliore fit. I casi di MAD zero sono espliciti, senza divisione per zero.
Non si corregge il denominatore con un valore arbitrario e non si ritagliano
i valori negativi del profilo normalizzato. La parte positiva si usa soltanto
negli integrali di area, definiti esplicitamente nel protocollo.

Epoche con baseline inadeguata restano salvate ma non entrano nei profili QC.
Un burst lungo puo occupare anche la baseline: scarto NON equivale ad assenza
di burst o attivita non biologica. Stesso principio per nessun picco rilevato.
Si conservano spike originali su HPC, e nuove epoche grezze e motivi di esclusione.
Meno di tre epoche QC: nessun confronto di forma. CV degli intervalli pari a zero
non blocca le misure morfologiche, a differenza dei vecchi score logaritmici.

Misure: altezza sopra baseline, larghezze al 10/50%, salita e decadimento,
occupazione sopra 80% nel primo secondo, tempo totale sopra 50% nei tre secondi
successivi al picco, area 0-1 s, area 1-3 s, frazione tardiva e livello 2.5-3 s.
Mediane, quartili e conteggi per ogni misura; attraversamenti mancanti = null.
Plateau e mancato ritorno sono etichette descrittive sovrapponibili, non classi
biologiche: occupancy80 >=0.5; livello tardivo >0.1. Non causano scarto.
Non viene introdotto un nuovo punteggio pesato o una graduatoria convalidata.
La nuova analisi sui vecchi semi di verifica e esplorativa, non test indipendente.
Altezza per elettrodo e per neurone: resta una differenza del modello di osservazione.

## Output e provenienza

Gli originali e gli stati sono letti, mai sovrascritti. Hash dei raw confrontati
con quelli registrati; sorgenti AutoMIND confrontati con provenienza del pilota;
hash dei file letti ricontrollati a fine analisi. Output in cartella nuova.
Report con tutti gli stati, conteggi QC/sensibilita, misure, epoche, profili e figure.
Ogni figura mostra contesto 200 s, esempi grezzi con baseline, profilo dopo QC.
Figure per riferimento, casi problematici scelti prima della rianalisi e tutte
le ripetizioni. I rate completi nuovi restano in rate.npz sull'HPC e non nel report.
I risultati originali delle classifiche non vengono riscritti.

## Lancio

Caricare rianalisi_burst_v1.zip in /scratch1/fmanisi/automind_sara_test/ e lanciare:

```bash
cd /scratch1/fmanisi/automind_sara_test/ &&
unzip -n rianalisi_burst_v1.zip &&
bash rianalisi_burst_v1/avvia_rianalisi.sh
```

Il launcher include sbatch: 2 CPU, 16 GB, limite 30 minuti. E un limite di
risorse, non un tempo garantito. Analisi sequenziale per contenere memoria e I/O.
Input prior: esplorazione_prior/prior_20260921T102142Z_RX77f6.
Input benchmark: benchmark_riferimento/demo2_20260918T152400Z_n6wWa2.
Entrambi sotto /scratch1/fmanisi/automind_sara_test/.
Ambiente gia esistente: /scratch1/fmanisi/tesi_automind/env_automind.
Si importano librerie necessarie a leggere i pickle, ma non si esegue run_simulator.

A fine job scaricare report_rianalisi_da_condividere.tar.gz dalla nuova cartella
stampata dal launcher. Il collettore funziona su job parziali; se Slurm interrompe
forzatamente prima del trap, dopo la fine del job eseguire:
`python CARTELLA_RUN/code/collect_report.py CARTELLA_RUN`.
Nessun riavvio o job aggiuntivo automatico.

La verifica locale include test sintetici con risultati attesi e controlli sui
profili mediani disponibili del riferimento e del caso 045. Questi ultimi non
sostituiscono la rianalisi delle epoche individuali, che sono nel raw sull'HPC.
Il flusso completo HPC e le figure nuove non sono eseguibili in questo ambiente
locale privo delle dipendenze scientifiche HPC; vedere VERIFICA_LOCALE.md.
