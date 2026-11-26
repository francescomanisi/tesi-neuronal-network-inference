# Pilota Gigante: calibrazione empirica e prova sui dati reali

Questo job riutilizza, senza riaddestrarli, i tre posterior NSF del run scaling da
4.096 circuiti. Estrae parametri compatibili con le statistiche di due registrazioni
reali e li rimette nel simulatore C, con nuovi semi casuali. Il risultato contiene
le tracce reali, tutte le repliche simulate in ordine e le migliori dieci separate.

## Avvio su Aries

Caricare `gigante_pilota_reale_v1.zip` in `/scratch1/fmanisi/automind_sara_test`:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n gigante_pilota_reale_v1.zip
bash gigante_pilota_reale_v1/avvia_pilota.sh
```

Il lanciatore verifica SHA256 e script LF, controlla il run scaling completato e i
checkpoint, prepara una copia autonoma di dati e codice e invia **un job** Slurm:
4 CPU, 8 GB, partizione ulow, limite un'ora. Non installa pacchetti. Usa la `.venv`
di `gigante_sbi_v1`; `GIGANTE_PYTHON` consente di indicarne un'altra compatibile.
Un percorso sorgente diverso si passa come primo argomento di `avvia_pilota.sh`;
deve contenere lo stesso run verificato, non un altro esperimento.

La riga finale stampa il percorso esatto di
`report_gigante_pilota_reale.tar.gz`. Scaricarlo, estrarlo e aprire `APRI_QUI.html`.
Controllo coda: `squeue -u fmanisi`. Il tempo in coda non è incluso nelle misure.
Se l'invio sbatch fallisce dopo la preparazione, il run resta disponibile; usare
lo script di ripresa indicando il percorso stampato o presente sotto `runs/`.

Per riprendere uno stesso run interrotto:

```bash
bash gigante_pilota_reale_v1/riprendi_pilota.sh /percorso/completo/del/run
```

Il lock impedisce esecuzioni contemporanee sul medesimo run. Cache, campioni,
parametri, semi, hash del codice e tracce vengono verificati; artefatti alterati
causano un errore esplicito. Nessuna modifica al run scaling o ai pacchetti precedenti.

## Cosa calibriamo, cosa proviamo

- 64 nuovi circuiti IID dal prior: stimano quattro fattori di espansione, uno per
  parametro, nelle coordinate logit del prior. Un fattore non può essere minore di 1.
- Altri 64 circuiti IID, separati: misurano copertura marginale 50/80/90%, intervalli
  Wilson, ampiezza degli intervalli e errore mediano. Non scelgono la correzione.
- Primi quattro casi audit prefissati: PPC originale/corretto, sei parametri
  estratti e due nuovi semi ciascuno: 96 simulazioni.
- Due finestre reali: Sara Glutamate 1020–1220 s, 60 canali; i23252 R05 DIV20
  baseline 370–570 s, 120 canali. Sono copie per canale già verificate, tagliate da
  200,1 a 200 s per rispettare il contratto del modello. Canali silenti inclusi.
- Ogni reale usa quattro scale: gain=1; scala diagnostica g0; 0,9g0 e 1,1g0.
  g0 = mediana delle altezze disponibili nel SOLO training / (massimo del rate
  reale smussato meno la sua mediana). Regola fissata prima delle simulazioni,
  senza ottimizzazione di gain o offset sui risultati PPC.
- Otto ingressi reali × due nubi × sei circuiti × due semi = 192 simulazioni.
  Totale massimo **416 nuove simulazioni C**, ciascuna 20 s di transitorio + 200 s
  analizzati. Nessuna simulazione del milione AutoMIND, nessun training aggiuntivo.

Ogni posterior ha visto 3.785 circuiti di training, su 4.096 totali comprendenti
validation/test. Sono tre fit degli stessi circuiti, non 12.288 circuiti distinti.
Si usa una miscela a pesi uguali; gli estratti sono interlacciati fra i tre fit.
I primi sei contengono due parametri da ciascuno. I semi C delle coppie
originale/corretto sono uguali per confrontare il cambiamento dei parametri.

La correzione è una **espansione empirica marginale dei campioni**, non un nuovo
posterior bayesiano esatto, non un fine-tuning e non una correzione delle dinamiche
del simulatore. Non si calcola una NLL della nube corretta. Il rango di calibrazione
è ceil((64+1)×0,9)=59; ogni parametro viene espanso intorno alla mediana logit
del proprio ingresso. Supporto e saturazione numerica sono riportati.
Un audit di 64 casi rimane preliminare, con incertezza statistica rilevante.

## Il punto delicato: l'osservazione MEA

Il modello genera rate di popolazione E/I. Il dato reale è un rate medio per
elettrodo: non sono quantità automaticamente intercambiabili. Numero di elettrodi
e numero di neuroni non coincidono. La miscela E/I del modello resta quella del
training (0,8); il codice non pretende di identificarla dalle registrazioni MEA.

Perciò il report mostra la traccia reale nella scala originale e dichiara i gain.
Le prove normalizzate consumano informazione sull'altezza e **non possono
dimostrare la riproduzione dell'ampiezza biologica**. Possono segnalare somiglianze
di forma/tempi o incompatibilità. Il gain=1 è anch'esso una convenzione osservativa
da verificare, non una prova di uguaglianza fisica delle unità osservate.

Si mantiene l'estrattore a 18 feature che ha addestrato i flow: bin 2 ms, sigma
10 ms, soglia robusta e floor Poisson. **Non è il rilevatore multicanale v4.3**.
Inserire feature v4.3 direttamente in questi flow cambierebbe il contratto.
L'estrattore riconosce episodi di rate; non certifica sincronizzazione MEA.
Le flag has_ibi, has_cv e has_shape distinguono feature mancanti da valori biologici
nulli. Le finestre senza eventi vengono comunque mostrate, con zoom al massimo.

OOD: distanza euclidea dal vicino di training nello spazio log1p standardizzato;
soglia 95% ricavata dai vecchi 256 casi di test congelati. Non si usa il nuovo audit
per scegliere la soglia. Avvisi e feature fuori range sono mostrati. Non si fermano
le figure per un ingresso OOD: i suoi PPC sono marcati come esplorativi.
Essere entro la soglia non dimostra che il modello osservativo sia corretto.

## Come leggere le figure

Aprire prima il dato reale con rate per canale e canali attivi. Quindi aprire uno
scenario: contiene tutte le repliche, ordinate per campione e seme, e le Top10,
ordinate per distanza sulle **stesse 18 feature**, con scaler del primo fit salvato.
D è RMS delle differenze log1p standardizzate; non una probabilità di correttezza.
Le Top10 selezionano i casi migliori fra 12 repliche e non misurano da sole la
qualità del posterior. Riportare la distribuzione su tutte le repliche e le flag.

Ogni figura ha ingresso in alto, 200 s a sinistra e un intero episodio a destra.
L'episodio completo più vicino alla durata mediana viene scelto con regola fissa.
Lo zoom allinea il proprio picco a zero; non comprime il tempo. Non impone ulteriore
gain né rinormalizza picchi delle simulazioni. Assi verticali propri sono dichiarati.
Per leggibilità, le sole figure dell'intera traccia raggruppano cinque bin in 10 ms;
feature e zoom restano a 2 ms. Le bande mostrano gli episodi del medesimo estrattore.

## File e verifiche

- `inputs/contract.json`, `inputs/plan.json`, `INPUT_MANIFEST.json`: contratto,
  dati reali, checkpoint, esclusione semi, scelte prefissate e hash.
- `correction.json`, `audit_metrics.json`: fattori e controllo indipendente.
- `posterior_samples.csv`: tutti i campioni originali/corretti, parametri fisici,
  coordinate del prior, componente e selezione PPC esplicita.
- `PPC_PLAN.json`, `ppc_results.csv`: tutti i parametri e risultati delle repliche.
- `simulations/*/result.json`, `trace.npz`: tracce, feature, censura e hash.
- `RESULT.json`, `STATUS.txt`, `failure.json` quando necessario: esito tecnico.
- `environment.json`, `compiler_build.json`: ambiente e compilatore.

Test automatici: split/seed, rango, espansione/supporto/saturazione, canali silenti,
confini temporali, flag mancanti, bilanciamento delle tre reti, verifica cache e
input alterati, errore C non convertito in zero burst, report di fallimento.
Il pacchetto è destinato all'ambiente scientifico già installato su Aries.

Smoke locale separato: 12 calibrazione + 8 audit + 6 PPC sintetici + 48 PPC reali
= 74 C; 32 campioni/fit. Tutti i report smoke sono marcati come verifiche tecniche.
Il lanciatore standard usa sempre il budget completo 416, non quello smoke.

## Riferimenti metodologici

Talts et al., *Validating Bayesian Inference Algorithms with Simulation-Based
Calibration*: https://arxiv.org/abs/1804.06788 . La nostra prova è un audit empirico
marginale, non un SBC esaustivo con ranghi e garanzia universale.

Angelopoulos e Bates, *A Gentle Introduction to Conformal Prediction and
Distribution-Free Uncertainty Quantification*: https://arxiv.org/abs/2107.07511 .
Il rango e la separazione calibrazione/audit seguono quella logica; nessuna
garanzia conformal viene trasferita automaticamente alla nube bayesiana completa,
alla singola osservazione o ai dati reali fuori distribuzione.
