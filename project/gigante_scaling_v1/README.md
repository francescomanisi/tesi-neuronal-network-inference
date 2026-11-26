# Gigante SBI: crescita controllata a 4.096 circuiti

Pacchetto separato: riutilizza il run Gigante da1.024 circuiti e addestra nuovi posterior sullo stesso modello/prior/estrattore. Non modifica AutoMIND, il vecchio run o il rilevatore v4.3. Il C e l'engine originale sono conservati byte per byte. Il modello esteso include le estensioni dichiarate nel materiale fornito; non presentarlo come il solo modello originale del paper.

## Avvio HPC

Caricare `gigante_scaling_v1.zip` nella stessa cartella usata in precedenza, quindi:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n gigante_scaling_v1.zip
bash gigante_scaling_v1/avvia_scaling.sh
```

Il sorgente predefinito e `/scratch1/fmanisi/automind_sara_test/gigante_sbi_v1/runs/20261022T111022Z_ringing4_n1024`. Deve esistere ed essere completo. Per un altro percorso compatibile:

```bash
bash gigante_scaling_v1/avvia_scaling.sh /percorso/del/run_originale_1024
```

Riusa la `.venv` originale; niente nuove installazioni. Se necessario impostare `GIGANTE_PYTHON=/percorso/.venv/bin/python`. Invia UN job `ulow`, 8CPU,16GB, limite4ore. Il codice, i dati, il modello baseline e il disegno sono congelati **prima** di sbatch. I file originali restano in sola lettura. Il controllo di integrita impedisce di mescolare versioni.

## Contenuto dell'esperimento

1. **Controllo numerico preliminare:**8punti×3impostazioni×4semi=96simulazioni. Passo0,05vs0,025ms e funzione di trasferimento fast/esatta. I punti includono i casi diagnostici gia noti e quattro punti IID dal prior. Confronti su rate/durata e probabilita di assenza degli episodi, con dispersione fra semi esplicita.
2. **Nuovo train:**3.072 circuiti IID dallo stesso prior. Recupero verificato delle1.024coppie precedenti. Dataset complessivi1.024/2.048/4.096, train effettivi713/1.737/3.785. Validation163fissa; vecchi148test esclusi dal fit e gia conosciuti. I nuovi circuiti sono assegnati esplicitamente al train, non si applica di nuovo uno split70/15/15.
3. **Nove modelli:**tre inizializzazioni(194/4194/8194) per dimensione, stessa architettura/optimizer/early stopping. Si riusa il modello originale per il baseline194 se identita e split coincidono; gli altri otto sono addestrati da zero. Nessun fine-tuning.
4. **Nuovo test indipendente:**256circuiti generati dopo che tutti i fit sono fissati;512campioni posterior per ciascun caso/modello, calibrazione marginale, ampiezza e recupero parametri. Nessuna selezione del modello dal nuovo test.
5. **PPC sui primi32ID senza filtro:**16repliche ai parametri veri,8prior×2semi e8posterior×2semi per ciascuno dei6modelli piccoli/grandi. Totale4.096simulazioniPPC. La dimensione intermedia serve alle curve di apprendimento e calibrazione, senza PPC completo.

Totale ordinario **7.520 nuove simulazioni C**, oltre al riuso delle1.024originali. La calibrazione e i nuovi fit non richiedono altre simulazioni C. Le prove brevi dei componenti sono escluse dal totale. Stima preliminare1–2ore su risorse analoghe, coda esclusa; il limiteSlurm di4ore non e una durata garantita.

Prima del training, il controllo numerico segnala per revisione variazioni relative>5%del rate o>10%della durata media che superino anche3errori standard combinati fra repliche. Una differenza>0,5nella probabilita di nessun episodio richiede inoltre intervalliWilson95%non sovrapposti. Sono criteri conservativi di attenzione, non test statistici calibrati o prova di convergenza. Le misure mancanti sono dichiarate. **Se scattano, il job si ferma con `needs_numerical_review` e produce un indice leggibile:** non prosegue automaticamente con un confronto potenzialmente incoerente. Errori del C/non finitezza interrompono il job e non diventano tracce silenti.

## Risultati e figure

A fine job scaricare il file indicato nel terminale:

```text
gigante_scaling_v1/runs/<RUN>/report_gigante_scaling.tar.gz
```

Estrarre e aprire **APRI_QUI.html**. Include:

- confronto apprendimento/copertura/distanze fra train713/1737/3785;
- distribuzioni di conteggi,CV,durata e altezza, con disponibilita esplicita;
-32pagine dei nuovi bersagli con tracce200s e primi campioni in ordine;
- per ciascuno dei6posterior predittivi: **tutte16repliche in ordine** e **Top10 separate**, ordinate per distanza comune sulle18statistiche;
- zoom fino alla fine dell'episodio, senza taglio fisso a2,2s, allineati al proprio picco senza riscalare tempo o altezza;
- datasetCSV/NPZ, pesi dei9modelli, piani/semi, manifest e metricheJSON.

Le tracce per figura sono medie di5bin da2ms (=10ms) per contenere l'archivio; le statistiche e gli zoom sono calcolati dai bin2ms con sigma10ms. Non sono nuovi spike o dati MEA. L'archivio dei risultati puo essere di alcune centinaia diMB per conservare tutte le repliche e le figure. I controlli usano un unico scaler PPC originale; lo scaler di ingresso di ogni rete usa soltanto il suo train.

Le Top10 sono migliori fra16repliche per modello/bersaglio, non una percentuale di accuratezza. Le due ripetizioni del medesimo circuito non sono circuiti indipendenti. Nei confronti CV/durata leggere anche le probabilita di disponibilita: una misura assente non e zero. Il controllo ai parametri veri e stocastico e a campione finito, non un posterior esatto.

## Stato e ripresa

```bash
squeue -u fmanisi
```

Ogni run contiene `progress.json`, `STATUS.txt`, logSlurm, `experiment_manifest.json`. I risultati delle singole simulazioni e dei fit sono atomici e verificati prima del riuso. Il lock impedisce due processi sullo stesso run; un nuovo avvio crea invece una campagna distinta.

Dopo un'interruzione, usare la **stessa cartella**, senza cambiare lo snapshot:

```bash
bash gigante_scaling_v1/riprendi_scaling.sh /scratch1/fmanisi/automind_sara_test/gigante_scaling_v1/runs/<RUN>
```

Un fit completato e riutilizzato con hash; un fit interrotto prima del suo manifesto finale riparte da zero, senza risimulare il dataset. La ripresa verifica anche le tracce in cache. Il vecchio archivio e sostituito atomicamente a fine job. Il report viene tentato anche in fallimento, ma nessun trap puo garantire un archivio dopo uno spegnimento forzato immediato: i checkpoint su disco restano la fonte da cui riprendere. Il caso `needs_numerical_review` richiede lettura dei risultati, non un rilancio automatico identico.

## Prova locale ridotta

Non e il confronto scientifico:24nuovi train,8nuovi test,2bersagli,5epoche per9fit. Serve a verificare l'intera pipeline a costo contenuto. Il manifesto la etichetta SMOKE e l'indice avverte di non interpretarne la qualita scientifica.

```bash
python design.py --source-run /percorso/run1024 --out runs/prova_tecnica --smoke
python runs/prova_tecnica/code/experiment.py --inputs runs/prova_tecnica/inputs --out runs/prova_tecnica --workers 4
```

Per una campagna locale completa usare il freeze senza `--smoke`. Per Windows occorre un compilatoreC configurato tramite `CC`. Nessuna simulazione o invioHPC parte all'importazione dei moduli.

## Interpretazione e passo successivo

Un vantaggio con piu dati sostiene un limite del budget precedente. Un mancato vantaggio non dimostra da solo incapacita del generatore: statistiche, degenerazioni e approssimazione neurale restano da distinguere. g_SFA puo rimanere poco identificato. Nuove modifiche scelte osservando questo test richiederanno poi altri bersagli indipendenti.

Il prior resta esplorativo e locale: w_exc/w_inh±3%,tau_STD/g_SFA±20%,con tau_STD log-uniforme. Non sono range fisiologici approvati dal professore. Questo job non esegue fitSara/iPSC: prima serve un modello di osservazione che distingua rate per neurone e rate per elettrodo. Il rilevatore operativo del modello non e v4.3.

Protocollo completo: `PROTOCOLLO.md`. Riferimenti metodologici: Gigante etal.2015 https://doi.org/10.1371/journal.pcbi.1004547; Lueckmann etal.2021 https://proceedings.mlr.press/v130/lueckmann21a.html; Talts etal. https://arxiv.org/abs/1804.06788. Budget e soglie sono scelte dichiarate del nostro esperimento, non garanzie tratte dalle fonti.
