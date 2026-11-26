# Pilota morfologico dal prior AutoMIND

Questo pacchetto campiona 200 circuiti dal file originale 5065886_prior.pickle.
Usa il riferimento ufficiale Demo 2 LFP_Sp_161223.mat, non i dati UTSA.
Non addestra e non campiona il posterior. Il posterior viene letto solo per
verificare nomi, unita, distribuzioni marginali e valori del riferimento.
Il metodo di campionamento e quello del sorgente ufficiale runners.py:
prior.sample, tabella con prior.names e fill_params_dict con prior.as_dict.

## Protocollo fissato prima dell'esecuzione

- 200 circuiti indipendenti estratti dal prior, seed 2026092301.
- Semi di simulazione 410001-410200. Durata 200.1 secondi simulati.
- Preprocessing e rilevatore identici allo step 2. Finestra comune 5.1-200 s;
  bin 1 ms, smoothing 5 ms, epoche complete da -1 a +3 s rispetto al picco.
- Valutabili: almeno 3 picchi e 3 epoche; quattro statistiche positive/finite.
- Score tempi: media dei quattro errori assoluti logaritmici / ln(1.25).
- Score altezza: errore assoluto logaritmico del picco mediano / ln(1.25).
- Score forma: RMSE tra profili mediani normalizzati / 0.1, senza deformare il tempo.
- Score esteso: media dei tre score. Le scale sono convenzionali, non soglie validate.
- Selezione: primo per tempi, primi due per forma, primi due per score esteso;
  deduplicazione, massimo 5 circuiti. Nessuna scelta manuale a posteriori.
- Tutti ripetuti con tre nuovi semi 920001, 920002, 920003, insieme ai controlli
  old_001, high_density_018, high_density_043: massimo 224 simulazioni totali.
- Selezione salvata e congelata prima delle ripetizioni. Nessuna riselezione sui
  semi di verifica. Riportare anche simulazioni fallite e non valutabili.

I tre controlli provengono da esperimenti precedenti. I loro parametri vengono
riutilizzati, ma le loro simulazioni sono ripetute con i nuovi semi del pilota.
Quelli dello step 2 sono verificati contro la tabella parametri dello stesso run.
I file sorgente AutoMIND sono confrontati con gli hash del benchmark verificato.
Tutti gli input letti vengono sottoposti a controllo di integrita finale.

## Cosa puo dirci

Un buon profilo ripetibile e prova che quel circuito sa generarlo nelle condizioni
esaminate. L'assenza di buoni profili in 200 campioni NON dimostra impossibilita:
il prior ha 28 dimensioni. Questo e un pilota di screening casuale, non una
procedura ABC calibrata, un nuovo posterior o una ricerca adattiva.

Gli arresti anticipati del simulatore restano attivi, come negli esperimenti
precedenti: quei circuiti sono censurati e non dimostrano assenza di burst tardivi.
Il criterio positivo sulle quattro feature puo escludere circuiti perfettamente
periodici; viene mantenuto per confrontabilita con lo step 2. Il numero escluso
e riportato. Detector invariato: assenza di picchi rilevati non prova assenza
biologica di eventi. Anche la forma mediana non esaurisce la variabilita dei burst.
La normalizzazione per elettrodo sperimentale e per neurone simulato non rende le
due osservazioni equivalenti: altezza esplorativa. Tre semi su un riferimento
non sono una dimostrazione di generalizzazione.

Salviamo profili, misure di salita/decadimento, area, eventi e parametri, oltre ai
pickle grezzi sull'HPC. Questi 200 campioni sono un pilota e non automaticamente
un dataset sufficiente per addestrare il futuro posterior.

## Esecuzione

Caricare esplorazione_prior_v1.zip in /scratch1/fmanisi/automind_sara_test/.
Nel terminale MobaXterm:

```bash
cd /scratch1/fmanisi/automind_sara_test/ &&
unzip -n esplorazione_prior_v1.zip &&
bash esplorazione_prior_v1/avvia_ricerca.sh
```

Il launcher include la sottomissione sbatch: 20 CPU, 40 GB, limite 1 ora.
Il limite e un budget, non una previsione di completamento: circuiti del prior
possono avere costi molto diversi da quelli del posterior. Nessuna risottomissione
automatica. Ogni lancio crea una cartella nuova; non sovrascrive esperimenti.
Gli helper del simulatore e della morfologia sono quelli verificati sullo step 2.

Prerequisiti preesistenti:

- env /scratch1/fmanisi/tesi_automind/env_automind
- modelli /scratch1/fmanisi/automind_sara_test/demo2_data
- benchmark benchmark_riferimento/demo2_20260918T152400Z_n6wWa2
- step 2 ricerca_circuiti/step2_20260921T084812Z_fCVRWY

Il launcher verifica la presenza prima di sottomettere; nel job si controllano
contenuto e compatibilita, prima delle simulazioni. Non aggiorna l'ambiente.

Output in esplorazione_prior/prior_DATA_ID/. Condividere solo
report_prior_da_condividere.tar.gz. Contiene REPORT.md, REPORT.json, stati di
tutti i circuiti, parametri, misure, profili selezionati, figure e provenienza.
I pickle pesanti restano sull'HPC. Il collettore funziona anche su run parziali.
In caso di interruzione forzata Slurm il trap potrebbe non completarsi: dopo
la fine del job si puo eseguire `python CARTELLA_RUN/code/collect_search.py CARTELLA_RUN`
con Python standard per produrre il rapporto parziale, senza rilanciare simulazioni.

Leggere VERIFICA_LOCALE.md per i controlli realmente eseguiti e i loro limiti.
