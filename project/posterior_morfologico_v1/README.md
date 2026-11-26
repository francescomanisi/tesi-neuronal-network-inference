# Posterior temporale e morfologico: esperimento 4 vs 6

Nuovi posterior a 28 parametri fisici: confronto fra le quattro feature temporali
e le stesse quattro piu burst_mean_fr_mean (rapporto medio/picco) e
burst_numsubpeaks_mean. Sono due descrittori aggregati, non tutta la forma d'onda.
Nessuna garanzia di miglioramento; provenienza dei singoli batch non certificata.

## Primo passaggio
Copia posterior_morfologico_v1.zip in /scratch1/fmanisi/automind_sara_test/.

## Lancio dopo il trasferimento
```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d posterior_morfologico_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e posterior_morfologico_v1.zip "$p"; bash "$p/posterior_morfologico_v1/avvia_posterior_morfologico.sh"'
```

Un job ulow: 2 CPU, 16 GB, massimo 6 ore (limite, non stima della durata).
Hash, dipendenze e sorgenti verificate; piccolo selftest sintetico sbi prima del
training scientifico. Dataset letto a blocchi; identiche righe QC e split per
circuito 70/15/15 per entrambi i modelli. Heldout ufficiale non usato per fitting.
Normalizzazioni solo train. Adapter vincolato a sbi 0.22.0: un solo train con
get_dataloaders personalizzato per gli indici dichiarati; niente split casuale
aggiuntivo. Massimo circa 200 epoche, pazienza 60 epoche senza miglioramento,
ripristino del modello migliore sulla validazione. I flag legacy chunk-epochs e
max-rounds definiscono solo il prodotto del limite, non blocchi ripresi.
Il flag legacy validation-fraction non ridefinisce gli split congelati.

Ricalcolo del riferimento Demo2 a 200.1 s, poi 2000 campioni per modello.
Nessun overwrite del posterior ufficiale. Il report compatto da inviare e:
`CARTELLA_RUN/report_posterior_morfologico_da_condividere.tar.gz`.
Modelli, dataset staged e raw rimangono sul cluster e non entrano nell'archivio.
Se fallisce, il rapporto include stato/errore; non rilanciare cambiando le soglie.

## Valutazione delle simulazioni (secondo job)
Dopo revisione del report di addestramento, e disponibile:
`bash CARTELLA_RUN/code/avvia_ppc_morfologico.sh CARTELLA_RUN`.
20 circuiti per modello, stessi semi, senza selezione dei migliori.
Valuta le sei feature e il profilo normalizzato, plateau, coda e durata sopra
soglia tramite diagnostiche congelate. Un seme per candidato: controllo iniziale,
non prova di robustezza multiseed. Non eseguire il secondo job prima del primo.

## Verifiche e limiti
48 test locali: 46 superati, 2 saltati per dipendenze sbi/torch assenti.
Nessun modello reale addestrato localmente, nessuna simulazione HPC eseguita qui.
Il selftest reale viene eseguito nel nodo di calcolo. Bash non disponibile qui:
script controllati per lettura e terminatori LF, non eseguiti localmente.
Il QC e il dominio delle trasformazioni selezionano un sottoinsieme del dataset;
il conteggio puo differire da 102744 dell'audit precedente. Le esclusioni sono
riportate. Le feature aggiunte non creano dinamiche mancanti nel simulatore.
Punteggi conditional density e posterior troncato distinti; nessuna calibrazione
o migliore morfologia dedotta dal solo punteggio. Il riferimento non e UTSA.
