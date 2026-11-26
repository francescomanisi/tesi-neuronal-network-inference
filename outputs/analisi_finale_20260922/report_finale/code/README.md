# Ultima valutazione congiunta dei burst

Questo pacchetto riutilizza il codice verificato di ricostruzione del rate e controllo di qualita e aggiunge una valutazione temporale piu dettagliata. **Non esegue altre simulazioni, non ottimizza parametri e non addestra un posterior.** Rivaluta 583 esecuzioni archiviate nei quattro esperimenti: benchmark 20, ricerca posterior 118, prior 221, ricerca mirata 224. Ci sono repliche e controlli ripetuti: non sono 583 circuiti distinti.

La domanda e se, tra i circuiti gia prodotti, qualcuno soddisfi contemporaneamente criteri espliciti di tempi e forma. Cambiare la valutazione non puo migliorare fisicamente un burst gia simulato: serve a scegliere o escludere candidati con un metro trasparente e a chiudere questa fase.

## Criteri congelati

PROTOCOL_FROZEN.json e CALIBRAZIONE_RIFERIMENTO.json sono inclusi e verificati. Il job ricostruisce il riferimento dai suoi spike e deve riprodurre la calibrazione locale prima di leggere le simulazioni. I limiti non vengono modificati se nessun candidato passa.

- Detector AutoMIND e QC precedenti identici: stessa popolazione exc, bin 1 ms, smoothing 5 ms, finestra 5.1–200 s, epoche -1..3 s, stessa normalizzazione sopra baseline. Nessuna deformazione dell'asse temporale.
- Salita e discesa: livello medio normalizzato in otto bande, da -0.1 a 3 s, tempo di salita 10–90% e permanenza sopra l'80% nel primo secondo.
- Coda: frazione di area positiva accumulata entro 0.5, 1 e 2 s e tempi per accumularne il 50% e il 90%. Una coda piatta non viene valutata soltanto per la sua area totale.
- Risalite: incrementi positivi del rate mediato in bin di 20 ms. Anche 10 e 50 ms sono esportati come sensibilita descrittiva. Questa misura NON identifica la natura biologica dei sottopicchi ed e sensibile a rumore, sincronizzazione e numero/unita delle serie osservate.
- Tempi: intervallo medio, larghezza e offset entro un fattore 1.25 dal riferimento; differenza di CV <=0.10. Sono le scale gia dichiarate nella ricerca mirata, ora trasformate in limiti operativi.

I limiti morfologici derivano dalla mediana e dalla massima deviazione osservata nei SETTE burst del riferimento, con margini minimi espliciti: 0.05 per livelli normalizzati e frazioni, 20 ms per salita, 50 ms per tempi di area, 0.10 per risalite. Non dipendono dai valori delle simulazioni. Questi margini sono scelte operative esplorative, non soglie biologicamente convalidate. L'inviluppo e conservativo rispetto agli eventi osservati e puo allargarsi per un evento anomalo; la sensibilita lasciando fuori ogni burst rende visibile questo limite.

**Nessuna compensazione tra score:** tutte le medie temporali e tutte le misure devono rispettare i propri limiti. Le mediane delle misure sono confrontate separatamente; in aggiunta almeno meta delle epoche QC deve soddisfare TUTTI i limiti morfologici contemporaneamente. Questo evita di costruire un buon burst virtuale mettendo insieme proprieta appartenenti a eventi diversi.

Servono almeno 5 epoche QC, almeno il 50% dei picchi nella finestra accettato dal QC e sufficiente disponibilita delle misure. Altrimenti l'esito e inconclusivo. I dati non vengono imputati e i casi esclusi rimangono nel report. I limiti strict (0.75 volte) e lenient (1.5 volte) sono calcolati per tutti, senza scegliere a posteriori la versione piu conveniente. Decide primary.

## Limiti del giudizio e arresto

Questo protocollo e definito DOPO aver visto i risultati precedenti: e una rianalisi retrospettiva, non una preregistrazione o una validazione indipendente. Sette burst non sono sette organoidi indipendenti. Non calcoliamo p-value o intervalli di confidenza fittizi dai milioni di punti del rate.

Il controllo interno lascia fuori un burst e costruisce i limiti con gli altri sei. Se meno di quattro dei sette eventi rientrano simultaneamente, il sistema segnala limiti instabili e la decisione globale e inconclusiva. Il valore quattro e una regola operativa di cautela, non un livello di significativita. Le soglie non vengono corrette per superare questo controllo. La variabilita della coda e delle risalite merita particolare attenzione.

Ogni seme e trattato separatamente. Un gruppo puo essere segnalato come compatibile nelle repliche soltanto se almeno tre tentativi distinti gia archiviati passano tutti. Questi semi sono gia stati osservati: nessuna pretesa di nuovo test confermativo. Un candidato compatibile solo in discovery rimane preliminare. I raw hash e gli input sono ricontrollati; la provenienza delle repliche e riportata, senza sommare i burst come se fossero esperimenti indipendenti.

**Regola di arresto:** una sola rianalisi di questi run, senza nuova ricerca. Se nessun gruppo e congiuntamente compatibile, oppure il riferimento e insufficiente a sostenere il giudizio, chiudiamo questa fase e passiamo al controllo del dataset di training. Non cambiamo ancora soglie o feature per cercare un vincitore. Se un gruppo passa, le figure richiedono revisione: il passaggio non equivale a validita biologica, equivalenza dell'ampiezza o generalizzazione agli UTSA.

Se il job completo porta a chiudere la ricerca, genera automaticamente anche training_inventory.json: inventario limitato delle cartelle note, dimensioni e intestazioni CSV. Non carica dataset/pickle e non addestra nulla. Un file summary_data_merged.csv con x_o potrebbe essere un insieme posterior predictive, NON il dataset originale sul prior. Per ricostruire nuove feature occorrono spike/rate e metadati, non bastano quattro statistiche scalari.

## Lancio: un solo job

Caricare valutazione_finale_v1.zip in /scratch1/fmanisi/automind_sara_test e incollare:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n valutazione_finale_v1.zip && bash valutazione_finale_v1/avvia_finale.sh
```

Il file Slurm e gia incluso. Sono richieste 2 CPU, 16 GB, limite 2 ore (non una previsione). L'HPC ricostruisce i rate dagli spike archiviati dei casi completi; gli arresti anticipati restano censurati. Tutto viene salvato in una cartella nuova sotto valutazione_finale. Nessun originale e sovrascritto. Non lanciare Python direttamente sul nodo di login e non ripetere il comando dopo che il job e stato accettato.

Le quattro sorgenti sono indicate esplicitamente in audit_saved.py, coerenti con i report ricevuti. Un percorso assente produce un errore leggibile: non viene sostituito con un altro run scelto automaticamente.

## File da restituire

**report_finale_da_condividere.tar.gz**, nella cartella stampata dal launcher. Include:

- LEGGIMI_RISULTATI.md e decision.json: esito, limiti e passo successivo.
- all_cases.csv, all_criteria.csv e replicas.json: tutti i casi, criteri, violazioni e repliche.
- Profili temporali, figure PNG/PDF e feature dei singoli burst.
- Calibrazione, controllo interno del riferimento, sensibilita, protocollo e hash.
- Eventuale training_inventory.json per preparare il controllo successivo.

L'archivio puo essere prodotto anche per un job fallito: controllare run_status.json, job_exit.json, conteggi ed errori. Un timeout puo impedire il completamento del report. In tal caso non rilanciare simulazioni: con l'ambiente attivo, `python PERCORSO_RUN/code/collect_final.py PERCORSO_RUN` ricrea soltanto il report parziale.

## Verifiche e fonte metodologica

Le verifiche realmente eseguite sono in VERIFICA_LOCALE.md. I test sintetici controllano formule, casi limite e regole decisionali; non costituiscono una convalida biologica. Il modulo del simulatore non viene chiamato dal nuovo programma.

La distinzione tra inferenza e controllo dell'adeguatezza del simulatore segue la letteratura generale su [simulation-based inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC7720103/). Il criterio qui implementato e specifico della tesi e NON e validato da quella pubblicazione. Il confronto per elettrodo e per neurone puo richiedere un modello dell'osservazione, soprattutto per ampiezza e fluttuazioni fini.
