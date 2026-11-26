# Posterior temporale e morfologico: esperimento 4 vs 6 (pacchetto v4)

Nuovi posterior a 28 parametri fisici: confronto fra le quattro feature temporali
e le stesse quattro piu burst_mean_fr_mean (rapporto medio/picco) e
burst_numsubpeaks_mean. Sono due descrittori aggregati, non tutta la forma d'onda.
Nessuna garanzia di miglioramento; provenienza dei singoli batch non certificata.

Questo pacchetto corregge il v1 dopo il job Slurm 143342: il selftest v1 si
chiudeva con il campionamento per rejection di `DirectPosterior`, che su un MAF
addestrato 2 epoche in 28 dimensioni ha accettato 0.000% dei campioni; il job e'
stato cancellato dal limite di tempo con `run_status=started`,
`stage=selftest` e `job_exit.json` a 0 (stato incompleto che dichiarava
successo). Le definizioni scientifiche non cambiano: stesse 4 vs 6 feature, stesso
gate QC, stesso prior ufficiale, stesse split per circuito, stesso budget di
campioni e stessi controlli di addestramento.

La v3 corregge il blocco preliminare del job 143736: un test dava per assente
`sbi` anche sul cluster, dove invece e' installato. Ora l'assenza e' simulata
esplicitamente nel test; il contesto mancante e' verificato separatamente come
errore di forma. I test del ciclo di vita usano percorsi POSIX su Linux, invece
di saltare per `pwd -W` (specifico di MSYS). Non sono state cambiate feature,
prior, training, campionamento scientifico o simulazioni. Il superamento di
questi test non prova ancora il successo del selftest reale o del training HPC.

La v4 corregge il blocco del job 143753 nello stadio target. I 129 test sul nodo
HPC, il selftest reale di sbi e lo staging di 1.000.000 righe sono riusciti; il
target si e' fermato prima del ricalcolo per un import diretto di
`analysis_utils` che innescava una dipendenza circolare con `data_utils` e
`dist_utils`. Ora i moduli AutoMIND vengono caricati nell'ordine gia' riuscito
nel preflight, e l'hash di `analysis_utils` viene verificato sull'oggetto appena
caricato. Training, feature e criteri scientifici restano invariati. Non e'
ancora confermato che il target e l'addestramento reale terminino sull'HPC.

## Primo passaggio
Copia `posterior_morfologico_v4.zip` in `/scratch1/fmanisi/automind_sara_test/`.

## Lancio dopo il trasferimento (comando esatto)
```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d posterior_morfologico_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e posterior_morfologico_v4.zip "$p"; bash "$p/posterior_morfologico_v4/avvia_posterior_morfologico.sh"'
```

Base nota: `/scratch1/fmanisi/automind_sara_test`
Prior noto: `/scratch1/fmanisi/automind_sara_test/demo2_data/5065886_prior.pickle`
Hash del prior (obbligatorio): `a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279`

Il launcher non addestra sul nodo di login: esegue preflight e verifica integrita
(hash + terminatori LF), crea una cartella NUOVA del run con `mktemp`, vi copia il
codice e vi scrive `LAUNCH_COMMAND.txt` con il comando `sbatch` esatto.

## Cosa fa il job (tempi, stadi e stato)
- Un job ulow: 2 CPU, 16 GB, massimo 6 ore (limite, non stima della durata).
- Ogni prerequisito e fail-fast: id del job Slurm, attivazione dell'ambiente,
  directory di lavoro, verifica SHA256/LF del pacchetto e test locali. Se uno
  fallisce il pipeline NON parte e lo stato resta durabile
  (`failed_prerequisites`, exit code nonzero).
- Dopo l'attivazione dell'ambiente l'interprete e' `python`; si puo fissare con la
  variabile `POSTERIOR_PYTHON` (la usano anche i test di ciclo di vita).
- `sbatch --signal=B:USR1@900`: 900 secondi prima del limite arriva `USR1`; il
  launcher lo inoltra al pipeline, che chiude il processo figlio attivo e termina
  con stato terminale nonzero, lasciando stato, log e report leggibili. Lo stesso
  vale per `TERM`/`INT`. Il codice di uscita del pipeline viene scritto in
  `pipeline_rc.txt` dalla subshell che lo attende: il finalizzatore usa quel valore
  reale e un exit non zero non viene mai riscritto a 0.
- Il pipeline riserva gli stessi 900 s a finalizzazione e report
  (`--report-reserve 900`) e non inizia uno stadio se il tempo residuo e' sotto la
  soglia dichiarata (`--stage-min-seconds 60`).
- Selftest ed export girano in processi figli con limite duro
  (`--selftest-walltime 300`, `--export-walltime 600`); per ogni stadio restano
  `stages/<stadio>.log` e `stages/<stadio>.json`.
- Il selftest NON invoca il rejection sampling. Verifica import reali di
  sbi/torch, prior (hash obbligatorio, ordine, limiti, supporto), addestramento
  SNPE sintetico 28D a 2 epoche, salvataggio e ricaricamento di modello e density
  estimator, campionamento GREZZO (proposal) e log q(theta|x) su coppie allineate.
  La chiamata della proposal segue la firma installata: con pyknos.nflows
  (`sample(num_samples: int, context=None, batch_size=None)`) `num_samples` e un
  intero e l'uscita con contesto singolo e `[1, n, 28]`, di cui viene rimossa SOLO
  la dimensione singleton documentata; con l'API moderna `sample_shape` la forma
  deve essere `(n, 28)`. Flow incondizionati, contesti con piu di una osservazione e
  forme ambigue sono errori espliciti, senza flatten arbitrari. L'elenco di cosa e'
  coperto e cosa no e' in
  `selftest/selftest_report.json` (`tested`, `not_tested`,
  `rejection_sampling_invoked: false`). I campioni sintetici restano sintetici:
  `scientific_samples_produced: false`.
- Durante l'addestramento NON viene campionato nulla: il modello viene salvato
  subito dopo il training e i diagnostici (anche quelli opzionali e costosi)
  arrivano dopo, cosi' i pesi appresi non si perdono. Il campionamento scientifico
  e' solo l'export, in un processo figlio con limite duro.
- L'export scientifico campiona con la posterior corretta (`DirectPosterior`) e
  verifica finitezza e supporto PRIMA di scrivere il CSV: nessun ritaglio, nessun
  campione sostitutivo, nessun allentamento del supporto, nessun fallback non
  etichettato. Il progresso sotto-passo resta in `samples/<modello>/_progress.json`.
- Il diagnostico costoso della densita posteriore propria (una chiamata per
  osservazione) e' DISATTIVATO per default (`--proper-subset 0`): il report lo
  dichiara `not_computed`, senza valori inventati. Se richiesto, e' limitato nel
  tempo e un limite scaduto e' un fallimento esplicito.
- `run_status.json` viene aggiornato a ogni stadio; `job_exit.json` e' riconciliato
  con lo stato: un run incompleto non puo' uscire con codice 0.
- Limite dichiarato dei segnali: la gestione e' Python/finally. Codice nativo che
  non restituisce il controllo all'interprete non puo' essere chiuso "gentilmente":
  il backstop resta `TERM`/`KILL` di Slurm piu il finalizzatore che riconcilia
  l'exit code con lo stato durabile.

## Esiti e dove guardare
| Codice | Significato |
|---:|---|
| 0 | `completed_for_review`: tutti gli stadi sono finiti |
| 2 | errore generico (vedi `run_status.json`, `traceback.txt`) |
| 3 | un input protetto e' cambiato durante il run |
| 4 | nessuna riga supera il gate QC |
| 5 | target fuori dominio o ricalcolo non valido |
| 6 | selftest sbi fallito o oltre il limite |
| 7 | export dei campioni fallito o oltre il limite |
| 8 | stop richiesto (segnale di anticipo) o tempo residuo insufficiente |
| 20 | run incompleto alla finalizzazione (riconciliazione) |

Per un esito leggibile: `run_status.json`, `RAPPORTO.md`,
`report_posterior_morfologico_da_condividere.tar.gz`, `stages/*.log`,
`slurm_<job>.err/.out`. Se lo stato non e' `completed_for_review` il report
dichiara che modelli e campioni sono parziali: non rilanciare cambiando le soglie.

## Valutazione delle simulazioni (secondo job)
Dopo revisione del report di addestramento, e' disponibile:
`bash CARTELLA_RUN/code/avvia_ppc_morfologico.sh CARTELLA_RUN`
20 circuiti per modello, stessi semi, senza selezione dei migliori.
Valuta le sei feature e il profilo normalizzato, plateau, coda e durata sopra
soglia tramite diagnostiche congelate. Un seme per candidato: controllo iniziale,
non prova di robustezza multiseed. Non eseguire il secondo job prima del primo.
Lo stadio PPC e' quello del v1, NON modificato da questa correzione: il suo ciclo di
vita non e' dichiarato "corretto" e non e' coperto dai test di questa riparazione.

## Verifiche e limiti
Verifica locale del pacchetto: test offline (nessuna dipendenza torch/sbi) e,
dove disponibile, `bash -n` sugli script; hash e terminatori LF verificati sul
contenuto ESTRATTO dallo ZIP. Lo `sh.exe` del runtime locale e' Bash 5.2:
sono stati eseguiti controlli `sh -n` e test del launcher con processi di prova,
inclusi prerequisiti falliti e segnali di interruzione. Non e' un test su Slurm.
Nessun modello reale addestrato localmente, nessuna simulazione HPC eseguita qui.
Il selftest reale gira nel nodo di calcolo.
Il QC e il dominio delle trasformazioni selezionano un sottoinsieme del dataset;
il conteggio puo' differire da 102744 dell'audit precedente: le esclusioni sono
riportate. Le feature aggiunte non creano dinamiche mancanti nel simulatore.
Punteggi conditional density e posterior troncato distinti; nessuna calibrazione
o migliore morfologia dedotta dal solo punteggio. Il riferimento non e' UTSA.
