# Correzione del ciclo di vita del pacchetto (v2)

Origine: il job Slurm 143342 ha superato i 48 test locali e poi si e' fermato nel
selftest. Il log mostra `Only 0.000% proposal samples are accepted` per 8 campioni,
la cancellazione per limite di tempo e, insieme, `run_status.json` a
`started`/`stage=selftest` con `job_exit.json` a 0: uno stato incompleto che
dichiarava successo. Modelli, dataset staged e raw sono rimasti sul cluster.

## Cosa e' stato corretto

1. Selftest senza rejection. Verifica import reali di sbi/torch, il prior fisico
   (hash obbligatorio, ordine, limiti, supporto), un addestramento SNPE 0.22
   sintetico a 28 dimensioni (2 epoche), salvataggio e ricaricamento di modello e
   density estimator, il campionamento GREZZO (proposal) e il log q(theta|x). La
   firma di `DirectPosterior.sample` viene solo letta: `rejection_sampling_invoked:
   false`. `tested`/`not_tested` sono scritti in `selftest_report.json`.
2. Proposal secondo la firma reale. Con pyknos.nflows (`build_maf` di sbi 0.22) la
   firma e' `sample(num_samples: int, context=None, batch_size=None)`:
   `num_samples` e un intero e l'uscita con contesto singolo e `[1, n, 28]`, di cui
   viene rimossa SOLO la dimensione singleton documentata. Con l'API moderna
   `sample_shape` la forma richiesta e `(n, 28)`. Flow incondizionati, contesti con
   piu di una osservazione, batch non singleton e forme ambigue sono errori
   espliciti: nessun flatten arbitrario, nessuna forma posizionale improvvisata.
   `proposal_call_plan` e `normalize_proposal_array` sono funzioni pure, coperte da
   test offline con un finto modulo tensoriale (nessun finto verde).
3. Training senza campionamento e con salvataggio anticipato. `train_variant` non
   campiona piu 2000 theta senza limiti per poi scartarli: il modello viene salvato
   SUBITO dopo il training e i diagnostici (anche opzionali e costosi) vengono
   dopo, cosi i pesi appresi non si perdono se un diagnostico fallisce o scade.
   Il campionamento scientifico resta solo l'export, con limite duro.
4. Prerequisiti fail-fast nel job. Il launcher controlla id Slurm, attivazione
   ambiente, `MPLCONFIGDIR`, verifica SHA256/LF del pacchetto e test locali: al
   primo fallimento il pipeline NON parte e resta uno stato durabile
   (`failed_prerequisites`, exit code nonzero).
5. Exit code del figlio reale, nessuna assoluzione. La subshell che attende il
   pipeline scrive il suo codice di uscita in `pipeline_rc.txt`; il finalizzatore
   usa quel valore. `reconcile_exit_code` non riscrive MAI un exit non zero a 0.
6. Segnali con stato terminale nonzero. Il launcher inoltra USR1/TERM al pipeline,
   che ha handler propri: lo stadio figlio attivo viene chiuso, la richiesta resta
   durabile (`signal/*.json`, `stages/<stadio>_interrupted.json`) e il run termina
   con stato non completato, scrivendo comunque stato e report. Limite dichiarato:
   la gestione e Python/finally e non promette la chiusura gentile di codice nativo
   che non torna all'interprete; il backstop resta TERM/KILL di Slurm piu il
   finalizzatore.
7. Diagnostico normalizzato disattivato per default (sottoinsieme 0) e dichiarato
   `not_computed`; se richiesto e limitato nel tempo e un timeout e un errore
   esplicito.
8. Pulizia garantita degli stadi figli: `try/finally`, chiusura dell'albero, e su
   POSIX chiusura del gruppo anche quando il leader e' gia morto (discendenti
   orfani).

## Cosa NON e' cambiato (definizioni scientifiche)

4 vs 6 feature, trasformazioni e domini, gate QC stretto, prior ufficiale e hash
obbligatorio, split per hash di theta, budget di campioni (2000, stesso seed),
addestramento (`chunk-epochs 20` x `max-rounds 10`, pazienza 3, batch 256, 2 thread,
seed 2026092501), target a 200.1 s, diagnostiche di supporto dal solo train e
stadio predittivo. Il CSV scientifico resta `samples/<modello>/*_samples_physical.csv`
con i 28 nomi fisici; nessun ritaglio, nessun campione sostitutivo, nessun
allentamento del supporto, nessun fallback non etichettato.

Lo stadio PPC (avvia_ppc_morfologico.sh, lancio_ppc_morfologico.slurm) e quello del
v1, byte per byte: NON e' corretto da questa riparazione e non viene dichiarato
sistemato.

## Verifica locale (questo ambiente)

`python -m unittest discover -s . -p 'test_*.py' -v` con Python 3.12 (numpy 2.3.5,
pandas 3.0.1). torch e sbi NON sono installati: i test che li richiedono sono
esplicitamente saltati. `bash.exe` non c'e', ma lo `sh.exe` del runtime e bash
5.2: gli script superano `sh -n` e il launcher main e' eseguito end-to-end con
stub e shell reale (prerequisiti falliti, percorso felice, USR1+TERM) nel test
`test_slurm_lifecycle.py`. Dettagli e log in
`work/posterior_timeout_fix/validation/`.

## Limiti dichiarati

- Il limite duro dell'export (600 s) e una scelta di robustezza: se il rejection
  della posterior e troppo lento l'export fallisce con stato esplicito e nessun
  CSV parziale.
- L'esecuzione reale su Slurm (sbatch, TERM/KILL del scheduler) resta HPC-only.
- La chiusura "gentile" di codice nativo che non ritorna all'interprete non e
  promessa.
- Nel PPC l'exit code puo ancora essere 0 con un PPC incompleto: e il
  comportamento del v1, fuori da questa riparazione.
- Nessun modello reale addestrato e nessuna simulazione eseguita in questo
  ambiente: la verifica scientifica resta sul cluster.
