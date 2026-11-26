# Posterior v4.2 condizionata anche all'altezza

Due reti NSF nuove, stesso prior a28 parametri e stesso simulatore AutoMIND:

| Rete | Ingressi | Rilevatore training/dato reale/PPC |
|---|---|---|
| v42_4 | IBI medio, CV degli IBI, larghezza media, offset medio | v4.2 originale |
| v42_5 | le stesse quattro + altezza media dei picchi | v4.2 originale |

Non usa ibrido, Poisson o recupero monocanale. Non modifica soglie o
segmentazione v4.2. Il checkpoint ufficiale a4 ingressi non viene spacciato per
un modello a5: queste due reti sono addestrate da zero. Il confronto sul
fine-tuning a4 ingressi resta nel suo pacchetto separato, intatto.

## Altezza e osservazione

La quinta statistica e `burst_peak_fr_mean`: media aritmetica del rate di
popolazione agli istanti di TUTTI i picchi v4.2 ancorati al rate ufficiale.
Non e il massimo della registrazione, un voltaggio o la media dei soli kernel
completi. Eventi rilevati sui conteggi100ms, misure sul rate con binning e
smoothing congelati degli autori. Nessuna normalizzazione al massimo individuale.

Il rate e in Hz per serie registrata: tutte le unita eccitatorie native salvate
nelle simulazioni, tutti i canali nella registrazione reale, inclusi quelli
silenti. Un canale MEA non e fisicamente un neurone simulato: il fit dell'altezza
e numerico, non prova la calibrazione del modello di osservazione.

## Addestramento

Il job riapre tutte le1024 simulazioni grezze gia disponibili, in sola lettura.
Verifica identita dei28 parametri/semi e ricalcola le5 misure con v4.2, su
osservazione eccitatoria nativa, senza proxyMEA60. L'analisi originale serve
solo da diagnostica e controllo del rate: il suo valid5 NON decide l'inclusione.
Si richiedono almeno3 picchi v4.2 e5 statistiche finite nel dominio, compresa
altezza positiva. Gli esiti esclusi sono censiti; non vengono sostituiti da zero.

Le stesse righe/split entrano nei due fit. Minimi300 train,50 validation,50 test;
se non bastano il job si ferma. Trasformazione log10 delle5 misure e scaler
fittato SOLO sul train; nessun fit di scaler su Sara, validation o test.
Stessi seed e budget: Adam5e-4, batch256, massimo200 epoche, pazienza20 sulla
validation, migliori pesi e checkpoint completo per riprendere. Prior fisico
e trasformazione unit-cube invariati.

La coorte1024 proviene gia da una selezione con QC originale: non e l'intero
training degli autori ne un campione incondizionato del prior. E una prova
pilota; non promette miglioramenti di altezza, CV o morfologia.

## Inferenza, nuove simulazioni e report

Finestre Sara Glutamate e iPSC DIV20 fissate per percorso/hash. Per ciascuna
rete/dato si propongono4000 circuiti e si selezionano20 ad alta densita, come
nella procedura Demo2. Non sono20 estrazioni posterior non selezionate.
2 dati x2 reti x20 circuiti =80 nuove simulazioni, con semi appaiati per indice.
Tutti gli80 esiti sono riportati, anche se incompleti o senza burst.

Quattro gallerie Top10 nel layout Demo2: raster simulato/reale, rate sulla
stessa scala e su scale proprie,200.1s, primo evento completo dopo60s e zoom
fisso60-80s. Rango principale D5 identico nei due bracci: somma dei5 errori
assoluti in log10. D4 temporale e rango D4 separati. Pesi uguali nei log-errori
sono una scelta esplorativa, non incertezze o percentuali di accuratezza.
L'altezza va confrontata su tutti i candidati, non soltanto sul migliore.

TRANSITORIO.csv riporta n eventi, IBI, CV e altezza media/mediana sull'intera
finestra e dopo20s, per reale/simulato. E SOLO diagnostico: non cambia training,
condizionamento o graduatoria. Con pochi intervalli il CV manca, non diventa zero.
L'aggiunta dell'altezza non garantisce burst di forma corretta o CV persistente.

Modelli e scaler restano su HPC in RUN/models/v42_4/ e RUN/models/v42_5/:
posterior.pickle, density_estimator.pickle, transform.json, checkpoint.
Il piccolo archivio di report esclude raw e pesi grandi; conservarli sul cluster.

## Avvio HPC

Caricare posterior_altezza_v42_v3.zip in /scratch1/fmanisi/automind_sara_test:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n posterior_altezza_v42_v3.zip -d posterior_altezza_v42_v3
bash posterior_altezza_v42_v3/avvia_confronto.sh
```

Cartella nuova, senza mescolare versioni. Il launcher verifica hash/LF,
rifiuta duplicati altezza_v42, crea snapshot unico e invia Slurm ulow16CPU,
64GB, massimo12ore. Non installa dipendenze e non allena sul login node.
Richiede ambiente HPC e percorsi raw/prior/MK1/dati gia usati; le mancanze
producono errori espliciti. Il controllo Torch/sbi autentico e incluso nel job
prima del training; sul PC viene esplicitamente saltato.

Scaricare a fine job il percorso stampato per report_altezza_v42.tar.gz.
La ripresa usa il codice del run stesso, dopo aver controllato che il job sia finito:

```bash
bash /percorso/del/run/code/avvia_confronto.sh --resume /percorso/del/run
```

Non rimuovere lock mentre un job e attivo. Un timeout non e convergenza.
Training completo e simulazioni scientifiche non eseguiti sul PC.
