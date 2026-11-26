# Verifiche del pacchetto — 23 ottobre 2026

## Eseguito

- **16 test automatici passati**: identità fisica, split e scaler originali, disponibilità del CV, valori non finiti, budget e semi, esclusione degli eventi censurati, zoom di eventi lunghi, cache e tracce alterate, lock e doppio avvio, riuso del baseline senza optimizer, freeze indipendente da successive modifiche del sorgente.
- **Prova completa ridotta con C reale** in `runs/local_smoke_20261023`:99simulazioni,9fit da5epoche,128,389s su4worker. STATUScomplete; dataset originali verificati. Train713/725/737,8nuovi test e2bersagliPPC. E una prova tecnica, non il confronto scientifico da4.096circuiti.
- **Controllo numerico completo** in `runs/local_full_numerics_20261023`:96simulazioni sugli8punti previsti,3impostazioni e4semi;55,583s su4worker. Nessuna soglia di revisione attivata. Non e una certificazione di tutto il prior e non ha generato dataset o fit scientifici aggiuntivi.
- **Ripresa verificata** della prova99:simulatore e optimizer bloccati tramite mock che avrebbero sollevato errore. Completata con0nuove simulazioni e0nuovi fit. Rendering saltato solo in questa verifica per non duplicare la produzione delle figure.
- **Figure viste**:confronto globale, layout con traccia200s a sinistra e episodio completo a destra; campioni in ordine e Top10 separati. EtichettaSMOKE e conteggio Top10 adattati alle repliche ridotte. Statistiche originali preservate.
- **27pagineHTML e115collegamenti locali verificati** nella prova ridotta.
- **Tre scriptBash** analizzati con grammatica tree-sitter-bash e terminatoriLF. Bash/Slurm non sono stati eseguiti suWindows; ogni job esegue anche `bash -n` sul cluster.
- **30file originali dell'engine verificati byte per byte** rispetto al manifesto del pacchetto consegnato in precedenza. Nessuna modifica a generatore, prior o estrattore.
- Compilatore localeClang23.1.4,`-O3 -std=c99`,senza fast-math. Nel nuovo controller vengono verificati hash del C e dei compilati e viene salvato `compiler_build.json`. Runtime di verifica già installato,nessuna nuova dipendenza installata per il pacchetto.

Il controllo statico della skill di orchestrazione osservava rootgpt-6.1-sol,routeFlash configurata e inferenza non verificata. Esecuzione diretta con deroga già autorizzata dall'utente,nessun subagent e nessuna chiamata provider esterno.

## Non eseguito qui

La campagna scientifica completa da7.520nuove simulazioni,8nuovi fit completi e baseline riusato verra eseguita dall'utente sull'HPC. Nessun job e stato inviato da questo computer. Nessun confronto con registrazioni Sara/iPSC e nessuna validazione di v4.3 sono inclusi.

I run locali,compilatori e ambienti non sono inclusi nello ZIP del codice. Le prove e le evidenzeJSON restano nel workspace; lo ZIP contiene il programma,il protocollo e questo riepilogo. ManifestoSHA256 e archivioZIP sono verificati al confezionamento.
