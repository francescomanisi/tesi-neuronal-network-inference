# Step 2 — ricerca ampliata senza addestramento

Obiettivo: verificare se il posterior originale della Demo 2 puo proporre circuiti
che, dopo simulazione e selezione, riproducono meglio anche altezza e profilo.
Le quattro feature restano gli unici ingressi del posterior. Nessun training,
nessuna modifica ad AutoMIND, nessun dato UTSA.

## Esperimento deciso prima dei risultati

1. **Discovery:** 50 campioni ordinari dal posterior e 50 selezionati per alta
   densita fra 10.000 estrazioni (fattore 200, metodo della Demo 2).
   I seed di campionamento sono distinti e fissati; per le simulazioni i due
   bracci usano la stessa lista di 50 seed. Le estrazioni del posterior non sono
   simulazioni: in questa fase vengono simulati 100 circuiti.
2. Ogni circuito viene simulato per 200.1 s, con gli stessi limiti di arresto
   anticipato del benchmark. Si analizzano gli spike con il controllo morfologico
   gia verificato, senza calcolare PCA o PSD che non servono a questo confronto.
3. Tre misure di distanza: quattro caratteristiche temporali, altezza mediana
   e RMSE del profilo mediano normalizzato. Pesi e scale sono dichiarati in
   search_protocol.py e vengono salvati in protocol.json prima del campionamento.
4. Per ciascun braccio si selezionano il migliore sulle sole quattro feature
   e i primi due sul punteggio esteso. ID ripetuti vengono deduplicati.
5. I circuiti selezionati (massimo sei) e il candidato 1 storico sono ripetuti
   con tre nuovi seed. Selezione congelata prima dei risultati: nessuna
   riselezione successiva. Massimo **121 simulazioni totali**.

I tre seed verificano ripetibilita stocastica sullo stesso target. Non sono una
validazione su nuovi organoidi o registrazioni. Risultati sfavorevoli, arresti e
assenza di burst vengono riportati, senza sostituirli automaticamente con nuovi run.

## Misure e limiti

- Il conditioning usa il riferimento ufficiale intero (250 s) e le quattro
  feature/verifiche originali. Il posterior viene caricato direttamente; non
  occorre rileggere il CSV da 468 MB per campionare.
- Per la valutazione, target e circuiti usano una finestra comune 5.1-200 s,
  bin 1 ms e smoothing 5 ms. Anche le quattro feature temporali sono ricalcolate
  su questa finestra. Non si confronta il nuovo score direttamente con la
  vecchia distanza numerica del notebook.
- Occorrono almeno tre picchi e tre epoche complete per la selezione;
  quattro feature positive e finite. "Valutabile" non significa "buon fit".
- Blocco tempi: media di |ln(feature/target)|, divisa per ln(1.25).
- Blocco altezza: |ln(altezza/altezza_target)|, divisa per ln(1.25).
- Blocco forma: RMSE delle curve normalizzate, divisa per 0.1.
- Score esteso: media dei tre blocchi. 25% e 0.1 sono scale convenzionali
  scelte prima dei risultati, NON soglie scientifiche validate.
- Le componenti restano visibili; vengono esportati anche i candidati non
  dominati sulle tre misure (frontiera di Pareto). Non si dichiara miglioramento
  globale se migliora una componente e peggiora un'altra.
- Il target misura spike per elettrodo, i modelli per neurone registrato.
  L'altezza assoluta resta una misura esplorativa legata all'osservazione.
- Le epoche hanno finestra -1/+3 s, baseline -1/-0.5 s e allineamento al picco.
  Non si modifica la durata per far coincidere artificialmente i profili.
- Il detector rimane invariato: questo esperimento non ne valida la sensibilita.

## Ingressi, conservazione e risorse

Si usano i risultati completi gia presenti in:
`/scratch1/fmanisi/automind_sara_test/benchmark_riferimento/demo2_20260918T152400Z_n6wWa2`

Posterior e impostazioni:
`/scratch1/fmanisi/automind_sara_test/demo2_data/`

Il programma controlla le impronte del posterior, delle impostazioni e dei
moduli AutoMIND rispetto al benchmark. Legge gli originali e scrive in una nuova
cartella `ricerca_circuiti/step2_...`. I nuovi spike, parametri e log rimangono
sull'HPC. Il pacchetto congelato viene copiato nella cartella del job.

Richiesta SLURM: **20 CPU, 40 GB, limite 1 ora**. Il limite non e una previsione
della durata. Nessun rilancio automatico se il tempo non basta. La raccolta
del report su errore normale e prevista; un arresto forzato dal cluster puo
richiedere raccolta manuale dai file gia scritti.

## Lancio dopo il trasferimento

Caricare ricerca_circuiti_v1.zip in `/scratch1/fmanisi/automind_sara_test/`, poi:

```bash
cd /scratch1/fmanisi/automind_sara_test/ &&
unzip -n ricerca_circuiti_v1.zip &&
bash ricerca_circuiti_v1/avvia_ricerca.sh
```

Ogni lancio crea un nuovo job: non ripeterlo se e gia stato sottomesso.
Il launcher stampa job ID e cartella. A fine esecuzione trasferire:
`report_ricerca_da_condividere.tar.gz`.

## File principali nel report

- REPORT.md: stati dei due bracci, selezione, riepilogo dei nuovi seed.
- REPORT.json, tables/: risultati di tutti i circuiti, anche non valutabili.
- selection.json: criteri/ID congelati prima dei nuovi seed, hash ricontrollato.
- target/: vettore di conditioning e misure del confronto su finestra comune.
- figures/: profili dei selezionati e delle ripetizioni.
- discovery/ e validation/: stati, eventi, profili selezionati; i pickle completi
  sono esclusi dall'archivio leggero.
- provenance/: versioni, codice, hash e input verificati.

## Verifica locale

Test numerici delle distanze, estrazione delle quattro caratteristiche sulla
finestra comune, esclusioni, selezione dei controlli, deduplicazione, frontiera
di Pareto, conteggio dei fallimenti nei nuovi seed e archivio parziale.
Gli helper per simulazione e morfologia sono copie dei pacchetti gia eseguiti
sull'HPC. Il nuovo workflow completo non e stato eseguito localmente: posterior,
spike originali e librerie HPC non sono presenti qui. Consultare VERIFICA_LOCALE.md.
