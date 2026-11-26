# Ricerca mirata AutoMIND — esperimento 1

Domanda: vicino a circuiti gia esplorati esistono configurazioni del modello originale che migliorano il profilo del burst, conservando tempi ragionevoli? Il job usa il riferimento **reale ufficiale Demo 2**, non i dati UTSA e non un nuovo riferimento sintetico.

## Cosa cambia e cosa viene verificato

Sono nuove la proposta di parametri e la selezione morfologica. Il simulatore AutoMIND, i 28 parametri disponibili, le unita, il prior e il detector rimangono quelli verificati. Il posterior viene letto per i controlli di compatibilita e del riferimento, mai campionato o riaddestrato. Non aggiungiamo sinapsi dinamiche o altri meccanismi biologici.

Il codice verifica gli hash AutoMIND contro il benchmark precedente, gli hash dei modelli, il prior del pilota e il riferimento. Controlla i parametri dei centri contro le tabelle dei run sorgente. Verifica all'inizio le 7 epoche QC del riferimento, occupancy80=0.114 e frazione di coda=0.4386003181. Un controllo fallito interrompe il job: non modifica soglie per farlo passare.

## Protocollo fissato prima dei risultati

- 50 perturbazioni attorno a high_density_043: precedente compromesso, ma plateau lungo.
- 50 attorno a prior_108: picco piu breve, coda carente.
- 50 attorno a prior_187: permanenza vicino al massimo simile al riferimento, ma coda carente e tempi lontani.
- 50 nuovi campioni indipendenti dal prior originale.

Le proposte locali muovono 4, 10 o 28 coordinate casuali in scala lineare normalizzata sul loro intervallo originale. Le deviazioni standard sono 0.5%, 2% o 8% dell'intervallo. I limiti sono riflessi, non estesi. Questo e un singolo round multistart riproducibile, non una ricerca esaustiva e non un ottimizzatore adattivo. I tre centri non sono tre successi: rappresentano compromessi diversi da cui cercare.

Rate exc, bin 1 ms e smoothing 5 ms; finestra comune 5.1–200 s. Rilevatore originale e QC dell'ultima rianalisi invariati. Anche i fallimenti, le epoche respinte e gli arresti anticipati sono conservati. Burst giudicati piatti non vengono esclusi per la loro forma: il QC elimina epoche non interpretabili secondo i criteri dichiarati, mentre la distanza morfologica determina la graduatoria.

La selezione considera quattro aspetti: tempi, profilo completo normalizzato, frazione del primo secondo vicina al picco (occupancy80) e frazione d'area della coda tra 1 e 3 secondi. Altezza e altre misure sono esportate ma l'altezza non guida lo score primario: rate per elettrodo e per neurone non sono equivalenti. Per il CV usiamo ora una differenza assoluta, ammettendo CV=0: il nuovo timing_score **non e direttamente confrontabile** con quello dei precedenti job. Le feature grezze restano confrontabili sulla stessa finestra.

Massimo 6 nuovi circuiti: primi 2 score bilanciato, primi 2 score morfologico, primo profilo completo e primo timing, deduplicati. La selezione viene scritta e congelata prima della verifica. Ogni selezionato e i 3 controlli sono ripetuti con i semi nuovi 930001, 930002, 930003. Totale massimo **227 simulazioni**. Nessuna riselezione sui semi di verifica.

Protocollo completo leggibile e machine-readable: protocol.py/protocol.json. Soglie QC: quality_core.py/quality_protocol.json. Le scale degli score sono esplorative, non soglie biologiche convalidate. Un miglioramento dello score medio puo nascondere un peggioramento di una componente: leggere le metriche separate e i confronti appaiati.

## Lancio

Caricare ricerca_mirata_v1.zip in `/scratch1/fmanisi/automind_sara_test/` con MobaXterm. Dal terminale HPC:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n ricerca_mirata_v1.zip && bash ricerca_mirata_v1/avvia_mirata.sh
```

Il launcher verifica i percorsi e gli hash, crea una cartella nuova e sottomette il job. Contiene gia il file `.slurm`: non scrivere un altro `.sh` e non avviare direttamente Python sul nodo di login. Ripetere il comando crea un altro job; non ripeterlo se il primo e stato accettato.

Risorse: 20 CPU, 40 GB, **limite di 2 ore**, non una previsione di durata. La ricerca locale potrebbe produrre piu simulazioni complete del pilota prior e richiedere piu tempo. L'HPC mantiene gli spike e i parametri di ogni simulazione. Modelli, dati e vecchi risultati non sono sovrascritti; gli hash degli input letti vengono ricontrollati alla fine.

Sorgenti attese, senza scaricare nuovi modelli:

- benchmark_riferimento/demo2_20260918T152400Z_n6wWa2
- ricerca_circuiti/step2_20260921T084812Z_fCVRWY
- esplorazione_prior/prior_20260921T102142Z_RX77f6
- demo2_data, tutti sotto /scratch1/fmanisi/automind_sara_test

Ambiente: /scratch1/fmanisi/tesi_automind/env_automind. Gli script importati previous_search.py, search_protocol.py, morphology_core.py e benchmark_core.py sono helper conservati dal pacchetto precedente; l'unico programma lanciato dal nuovo job e search_targeted.py. Non eseguire le vecchie entry point incluse come dipendenze.

## Risultati da restituire

Nella cartella stampata dal launcher: **report_mirata_da_condividere.tar.gz**. Contiene LEGGIMI_RISULTATI.md, protocollo, tabelle di tutti i tentativi, riepilogo dei nuovi semi, confronti appaiati, figure, profili/epoche dei selezionati e controlli, log di errore e provenienza. I pickle voluminosi degli spike rimangono sull'HPC.

Ogni figura mostra tre burst individuali accettati, profilo mediano con quartili e confronto del rate assoluto. Non confondere quartili tra burst con intervalli di confidenza. Il report indica quanti dei tre semi sono valutabili: mediane su un solo seme non dimostrano affidabilita.

Controllo coda: `squeue -u fmanisi`. A completamento leggere job_exit.json e run_status.json; l'esistenza dell'archivio da sola non dimostra successo. Il report e prodotto anche dopo molti errori. In caso di timeout o kill, il trap puo non completare: NON rilanciare tutte le simulazioni. Con l'ambiente attivato, rigenerare soltanto il report con `python PERCORSO_RUN/code/collect_report.py PERCORSO_RUN`. Una ripresa delle simulazioni parziali richiede prima verifica degli stati; questo pacchetto non la esegue automaticamente.

## Limiti e criterio di lettura

Un risultato interessante deve migliorare profilo, permanenza al massimo e coda, senza occultare tempi peggiori, e ripresentarsi nei nuovi semi rispetto ai controlli. Con soli tre semi e un solo riferimento la conclusione rimane preliminare. Nessun risultato garantito; nessuna conclusione universale sull'incapacita di AutoMIND da un esito negativo. I controlli sono scelti da analisi precedenti: questo non e un test indipendente su nuovi dati sperimentali. L'eventuale passaggio ai dati UTSA richiede comunque una verifica della loro pipeline grezza.

Verifiche locali realmente eseguite e limiti dell'ambiente: VERIFICA_LOCALE.md.
