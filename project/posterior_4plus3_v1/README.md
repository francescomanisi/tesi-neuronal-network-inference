# Posterior 4 contro 4+3 — pilota pesato

Questo pacchetto addestra nuovi conditional density estimators NSF e poi esegue
simulazioni posterior predictive. NON riutilizza i pesi del vecchio posterior
come se accettasse sette ingressi, e NON modifica il posterior ufficiale.

## Confronto

- x4: intervallo medio, CV degli intervalli, larghezza media, offset medio.
- x7: le stesse quattro piu salita 10–90%, discesa 90–10%, quota di area
  tardiva (area positiva 1–3 s / area positiva 0–3 s dal picco).
- Theta resta a 28 parametri; stessi limiti fisici del prior verificato.
- Le tre nuove feature sono mediane delle misure sulle epoche accettate,
  NON misure sulla curva mediana. Il codice di estrazione e identico per
  riferimento e simulazioni. Finestre, attraversamenti e QC sono quelli gia
  usati nel round mirato. Nessuna imputazione degli attraversamenti mancanti.
- I due bracci usano ESATTAMENTE le stesse righe valide x7 e gli stessi split.
  Quindi anche il controllo x4 e ristretto a questo pool: non va scambiato
  per il controllo ufficiale addestrato sul dataset completo.

## Correzione del campionamento e limiti

Solo le 1500 righe selezionate dal training originale sono eleggibili. Il piano
sorgente verificato conserva le probabilita di inclusione dei due strati. La
loss e -sum(w_i log q(theta_i|x_i))/sum(w_i), w_i=1/pi_i, senza clipping dei pesi.
Questa correzione riporta il rischio empirico verso il pool originale QC,
ulteriormente condizionato alla validita delle nuove feature nel replay.
Non recupera il prior incondizionato, non corregge limiti del simulatore e non
crea informazione nuova. Le 500 perturbazioni con clipping, i circuiti scelti,
i round OAT e i multiseed NON entrano in questo training.

Il modello e ricostruito con architettura NSF documentata nei tentativi precedenti
(5 trasformazioni, 50 hidden, 10 bins, embedding 100 -> 25). La likelihood pesata
e implementata direttamente sul conditional flow di sbi 0.22.0; non si passa una
proposal fittizia a SNPE. I campioni fuori dal box vengono rifiutati, non tagliati
ai bordi. Le scelte non osservabili della ricetta originale restano scelte di
questo esperimento. L'ordine degli argomenti del builder e theta, x.

Tre semi di training, massimo 300 epoche e patience 30 su validazione pesata.
Lo standardizzatore e stimato solo sul train con gli stessi pesi. Il test
del dataset e solo diagnostico: e gia stato esaminato in analisi precedenti.
Un peso elevato riduce la numerosita effettiva (ESS). Soglie operative dichiarate:
train >=300 righe e ESS>=100; validation e test >=50 righe e ESS>=20.
Sono soglie per poter eseguire il pilota, NON garanzie di accuratezza in 28D.
Se mancano dati/identita/split validi il job si ferma e consegna la diagnostica.

## Simulazioni e immagini

Per ciascuno dei 3 fit per braccio: primi 8 circuiti estratti, due semi di
simulazione per circuito. Totale 96 simulazioni nuove, 48 per braccio, 200.1 s.
Stessi semi random e batch accoppiati fra bracci; circuiti non necessariamente
identici. Nessun ranking favorevole. Fallimenti e QC insufficienti restano nei
denominatori. I due semi dello stesso circuito non sono repliche indipendenti
del training. Report per training seed e per circuito; nessuna significativita
statistica automatica o promessa di miglioramento.

figure/supporto_target.png: distribuzioni marginali pesate e target.
models/*/learning_curve.png: curve di training e validazione.
figure/confronto_profili.png: confronto normalizzato x4 / x7 / riferimento.
figure/x*.png: tutti i task, tracce complete a scale separate e burst normalizzati.
Una figura esplicita anche gli esiti senza traccia confrontabile. Le ampiezze
native MEA e modello NON sono calibrate e non vanno confrontate direttamente.

## Avvio su HPC

Caricare posterior_4plus3_v1.zip in /scratch1/fmanisi/automind_sara_test.

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n posterior_4plus3_v1.zip && bash posterior_4plus3_v1/avvia.sh
```

Il launcher usa l'ambiente env_automind gia presente, ulow, 4 CPU, 24 GB e 6 ore.
Prima del lavoro reale esegue test e un selftest sintetico con il vero sbi.
Nessuna libreria viene installata automaticamente. Non lanciare pipeline.py
sul nodo di login. I vecchi run sono input in sola lettura.

Il job produce sempre, salvo kill forzato prima della finalizzazione:
`report_posterior_4plus3_da_condividere.tar.gz` nella nuova cartella stampata.
Condividere quello. Posterior e checkpoint restano in models/ sull'HPC;
le tracce PPC e i risultati grezzi restano in ppc/. Il tar condivisibile contiene
rapporti, figure, log e metadati, non pickle dei modelli o raw.

La pausa software arriva a 5.5 h e preserva checkpoint con optimizer, RNG,
early stopping e pesi migliori. Per riprendere un run terminato senza lock:

```bash
bash posterior_4plus3_v1/avvia.sh /scratch1/fmanisi/automind_sara_test/posterior_4plus3/CARTELLA_STAMPATA
```

Se rimane RUNNING.lock o un PPC e stato interrotto, non cancellare alla cieca:
verificare lo stato Slurm e condividere il rapporto. Il programma evita rilanci
automatici illimitati di simulazioni fallite. Ripresa rifiutata se codice,
versioni o input cambiano. Un timeout non autorizza modifiche alle soglie.

## Validazione locale e limiti di esecuzione

I test locali controllano correzione dei pesi, split, feature, semi, archivi e
contratti. Non sostituiscono il runtime HPC: torch/sbi/Brian e Matplotlib non
sono disponibili nel Python locale usato per preparare il pacchetto. Il selftest
HPC verifica builder NSF, log_prob/sample e gradienti in entrambe le dimensioni
prima del training. Nessun posterior reale e gia stato creato sul PC.
