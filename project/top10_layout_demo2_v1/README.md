# Migliori10 - layout Demo2

Questo job completa i candidati gia estratti dal job146611, senza nuovo training,
nuovo campionamento dal posterior o modifiche del simulatore.

Due target: Sara-glutammato [1020,1220.1)s e iPSC-DIV20 [370,570.1)s.
Due ingressi: rilevatore originale e v4.2. Le simulazioni sono analizzate sempre
con la funzione originale AutoMIND, come nel confronto precedente.

20 candidati distinti per combinazione, primo seme gia fissato:80 slot totali.
16 risultati sono riutilizzati dal precedente run (inclusi early stop e
statistiche insufficienti),64 sono simulazioni nuove. Il secondo seme non viene
usato per scegliere una replica favorevole. I raw originali devono essere ancora
presenti sull'HPC: se mancano o hanno hash diversi, il job non li ricrea in silenzio.

## Avvio

Caricare lo ZIP in /scratch1/fmanisi/automind_sara_test, poi eseguire:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -q top10_layout_demo2_v1.zip -d top10_layout_demo2_v1
bash top10_layout_demo2_v1/avvia_top10.sh
```

Il launcher stampa ID, cartella del nuovo run e percorso dell'archivio da scaricare.
Nuova cartella sotto top10_layout_demo2/. Il vecchio run non viene modificato.
Un solo job ulow,4CPU,32GB,limite8ore; stima2-4ore piu coda, molto variabile.
I test e una vera prova di rendering Matplotlib vengono eseguiti prima delle
nuove simulazioni; nessuna installazione di dipendenze.

Scaricare report_top10_layout_demo2.tar.gz, estrarlo e aprire APRI_QUI.html.
Ci sono quattro gallerie separate, numerate rango01-10. Ogni candidato presenta:

- Raster simulato a sinistra e reale a destra, rate sotto; vista completa200.1s.
- Versione con la stessa scala numerica del rate e versione a scale proprie.
- Ingrandimento fisso60-80s e primo evento completo dopo60s, allineato al proprio
  picco in una finestra[-1,+1.5]s, senza dilatazione del tempo.
- Immagini PNG e SVG, parametri, seed, score, tabella delle quattro statistiche.
- Censimento di tutti20 gli esiti, compresi i casi esclusi, e diagnostica IBI/CV
  dopo20s. I dati nativi completi restano disponibili nei file NPZ.

## Interpretazione

Classifica Demo2: somma di |log10(simulato)-log10(reale)| su intervallo medio,
CV degli intervalli, larghezza e offset. I candidati vengono riordinati DOPO la
simulazione, mantenendo anche il loro precedente ordine di densita del posterior.
Non si ottimizzano altezza o forma. Se meno10 candidati sono validi, vengono
mostrati quelli disponibili, dichiarando il numero. Un risultato parziale e
sempre etichettato come tale.

Ogni ingresso ha il proprio vettore reale: gli score interni di originale/v4.2
non costituiscono automaticamente un confronto su uno stesso riferimento.
Il CSV include anche score rispetto ai due riferimenti comuni per ispezione.
Le top10 sono una selezione descrittiva, non una percentuale di accuratezza.

Il rate usa tutte le serie native; soltanto il raster e sottocampionato, al massimo
200 righe, includendo le serie silenti. Nessuna conversione neuronale in canali
MEA e nessuna riscalatura di ampiezza. Un neurone simulato e un canale registrato
non sono unita fisicamente equivalenti; la scala comune mostra il divario numerico,
non dimostra una calibrazione biologica.

L'archivio esclude pickle raw e cache compilate, che restano nella cartella HPC.
Il report contiene spike nativi, rate, tabelle, identita e provenienza verificabili.
SHA256 dei sorgenti/dati controllati prima e dopo il job; identita dei28 parametri
e semi ricostruita indipendentemente anche per i16 riusi.
