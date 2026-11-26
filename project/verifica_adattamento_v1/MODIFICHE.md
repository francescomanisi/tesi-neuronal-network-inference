# Modifiche rispetto al round locale 0018 (verifica_adattamento_v1)

Questo pacchetto e' una copia di `project/round_locale_0018_v1/` (gia' corretto
dopo il job 144282 e girato con il job 144293) con queste differenze:

1. **Piano dose-risposta al posto dell'OAT.** `oat_plan.build_configs` costruisce le
   15 configurazioni dichiarate in `locale_protocol.DOSE_CONFIGS` (b, tau_w, b+tau_w,
   a oltre il prior, v_reset, Ipop.Q_gi). Nessun clamp: un passo dichiarato dentro
   il prior che ne esce e' un errore; l'uscita dal prior e' ammessa solo se
   dichiarata ed e' registrata per dimensione (`steps[].outside_prior`).
2. **Fase A su 7 semi** (generatore 20261007) invece di 3: sono le coppie della
   validazione del round locale, verificate contro `expected_pairs` sia nel
   dry-plan sia in `run_locale` prima di simulare. La replica usa 7 coppie nuove
   (generatore 20261008).
3. **Rank per forma.** `oat_selection.rank_key` ordina il fronte per `S`, poi
   massimo, somma e ID.
4. **Figure.** `sensibilita_oat` sostituita da `dose_risposta` (assi mediani contro
   la dose per famiglia); aggiunti gli zoom dei burst della fase A per ogni
   configurazione (`zoom_fase_a_<config>`, obbligatori).
5. **Nomi.** Protocollo `verifica_adattamento_0018_1`, run sotto
   `verifica_adattamento/<UTC>_adattamento/`, job `adattamento`, archivio
   `report_adattamento_da_condividere.tar.gz`, rapporto `REPORT_ADATTAMENTO.md`.
   I nomi degli script (`avvia_round_locale.sh`, ...) sono rimasti invariati.
6. **Test.** `test_oat_plan` riscritto per il piano dose (bounds reali del prior dal
   contratto, uscita dal prior non dichiarata = errore, coppie attese); conteggi e
   costanti aggiornati negli altri test; fixture con 2 dosi per dimensione.

Le sezioni seguenti sono la storia del round locale, invariata.

# Modifiche rispetto al pacchetto multi-seme accettato

Il round locale riusa il motore di `project/verifica_multiseed_v1/` (pool reale,
timeout, deadline, lock, resume, feature, archivio) e ne corregge i punti che il
brief ha esplicitamente segnalato.

1. **Selezione immutabile e riproducibile.** `oat_selection.py` calcola gli assi
   `T, S, L, G, D` (mediana su tutte le repliche pianificate), il fronte di Pareto
   non dominato e il rank `(max, somma, ID)`. `selection.json` viene scritto una
   sola volta con hash del contenuto; al resume la selezione viene ricalcolata e
   un file alterato fa **fallire** il run (`SelectionError`), senza toccare i
   risultati esistenti. Fino a 3 candidati, solo dal fronte, nessun riempimento
   dai dominati; selezione vuota gestita in modo esplicito.
2. **Verifica reale di parametri e semi.** `verify_seed_propagation` legge il
   `params_input.pickle` consumato dal worker (non solo `task.json`) e verifica
   `random_seed` **e** `batch_seed`; `prepare_tasks` riusa un task preparato solo
   dopo un controllo di contenuto (semi, durata 200.1 s, hash registrato).
   `verify_original_params` confronta l'hash del pickle dei parametri con il
   fingerprint del run sorgente e fallisce chiuso.
3. **Tutti i denominatori pianificati.** `locale_analysis.analyze_run` produce
   UNA riga per OGNI task pianificato; `denominators()` conta planned/prepared/
   attempted/analyzed/insufficient/early/failed/timeout/missing **per asse**, e
   nessuna esclusione favorevole e' possibile (un task mancante non e' un
   successo, un valore assente resta `null` con motivo).
4. **Gate di screening.** `_screening_gate` impedisce la selezione finche' ogni
   task di screening non e' terminale secondo la policy; con budget globale
   esaurito il run scrive un checkpoint `partial_for_review` con archivio e
   rapporto, e al resume riprende lo **screening** prima della selezione.
5. **Policy di retry dichiarata.** Gli stati `analyzed`, `insufficient_bursts`,
   `early_stopped`, `missing_features`, `features_out_of_domain` sono definitivi e
   non vengono mai rieseguiti. Gli altri (timeout, deadline, crash, ritorni
   vuoti, durata) vengono ritentati fino a 2 tentativi totali, archiviando prima
   il tentativo precedente sotto `attempts/<task>/<utc>/` (traccia inclusa): non
   si mescolano tacitamente errori ed esiti definitivi.
6. **Scienza congelata.** Le definizioni restano quelle dei contratti del Job 1 /
   Job 1B, riusate byte-per-byte (`FROZEN_SOURCES.json`). L'unica cosa nuova e'
   il disegno OAT `+/- 0.025` della larghezza del prior e le tre scale
   esplorative `L, G, D`, dichiarate nel protocollo **prima** del run.
7. **Nessuna ritenzione delle tracce complete.** come nel multi-seme, le metriche
   sono in streaming; `metrics.json` non contiene gli array di traccia e
   l'archivio esclude `.npz`/`.pickle` (verificato nei test).

## Giro di correzione (prima review di accettazione)

1. **Zero e' un valore.** `locale_analysis._axes` usa una verifica esplicita
   (`_finite`): un errore temporale esattamente `0.0` e' valutabile; solo `None`,
   `nan` e `inf` non lo sono. Prima `value or np.nan` trattava lo zero come
   mancante.
2. **Checkpoint parziale completo.** Un gate incompleto non interrompe piu' il
   lavoro gia' fatto: la validazione viene sempre analizzata (una riga per task
   pianificato), con riassunti, `per_task_validation.csv`, figure a slot fissi e
   manifest, e solo dopo si scrive lo stato `partial_for_review`.
3. **Selezione corrotta = fail closed.** `oat_selection.read_selection` ritorna
   `None` solo se il file NON esiste; un file presente ma illeggibile o non-JSON
   solleva `SelectionError` e non viene mai sovrascritto. Policy documentata: una
   selezione congelata COERENTE ma non piu' riproducibile dai record viene
   riusata, la divergenza finisce in `selection_divergence.json` e il run resta
   parziale.
4. **Disgiunzione prima di ogni scrittura.** `avvia_round_locale.sh` esegue
   `source_guard.py --run ... --read-only ...` PRIMA di `mkdir`/copia del codice;
   il confronto usa i percorsi reali (`os.path.realpath`, symlink risolti) e
   copre piano, riferimento, multi-seme, audit, prior e parametri. Le directory
   di input non possono contenere ne' essere contenute dal run; per i FILE di
   input e' ammesso essere "fratelli" nella stessa cartella.
5. **Prior: percorso leggero sul login, verifica autorevole sul calcolo.** Il
   dry-plan usa di default i bounds del contratto documentato e non apre mai il
   pickle (nessun bootstrap AutoMIND/Brian, nessun import circolare); il pickle
   si apre solo con `--allow-prior-pickle` esplicito. `run_locale` importa prima
   i moduli AutoMIND nell'ordine noto, carica il prior con hash obbligatorio e
   pretende `assert_contract_match` (nomi, ordine, bounds) prima di ogni
   simulazione.
6. **Preparazione come gate.** Solo i task con `params_input.pickle` verificate
   vengono inviati al pool; un task non preparato resta non terminale e il suo
   motivo e' in `<stage>_prepare_failures.json`. Il riuso di un cache richiede
   hash registrato, `theta_sha256` del piano, entrambi i semi e il confronto
   scalare con una ricostruzione dei parametri dal piano; un cache rifiutato e'
   archiviato sotto `attempts/<task>/<utc>_prepare_rejected/`.
7. **`versions.json` esplicito.** Sezione `backend` con AutoMIND/Brian/sbi/torch
   come `available` (versione + percorso) o `unavailable` (motivo): nessuna
   versione inventata. Registrato anche `automind_bootstrap` (esito import) e il
   contratto del prior.
8. **Validazione appaiata con righe esplicite.** Per ogni candidato e ogni asse
   (e ogni feature ufficiale) sono conservate le 7 righe pianificate con seme,
   task, valore del centro, valore del candidato, delta e MOTIVO quando manca;
   le statistiche usano solo i delta finiti con `n` e `n_missing`.
9. **Contabilita' degli AVVII.** `tasks_attempted_unique` e `total_attempts`
   (somma degli avvii) sono riportati separatamente da `tasks_total_planned`; gli
   avvii reali sono contati in `attempts/<task>/starts.json` e un
   `not_run_deadline` non consuma un tentativo, cosi' un archivio senza un nuovo
   lancio non fa sembrare esauriti i tentativi.
10. **Output obbligatori.** Stati tecnici, errori di metrica, tracce assenti su
    task tentati e file `metrics.json`/`features/<task>.json` mancanti producono
    motivi espliciti di parzialita': non esiste successo pulito se manca un
    output richiesto.

## Correzione dopo il preflight fallito (job 144282, 4 ottobre 2026)

Sull'HPC 10 test su 57 sono falliti con exit 3 invece di 0: nessuna simulazione
era partita. Causa unica: la figura obbligatoria `validazione_paired` veniva
saltata perche' il pannello `tabella_paired` conteneva solo l'intestazione e
`matplotlib.table` solleva `IndexError` su una tabella senza righe. In un
ambiente senza matplotlib (ripiego Pillow) il difetto non si manifestava.

1. **Tabella appaiata riempita.** `plots_locale.paired_validation_spec` scrive
   per ogni asse e candidato `mediana [q25, q75]` e `n` dei delta finiti; un
   delta assente resta `n/d` con `n = 0`. Con selezione vuota c'e' una riga
   esplicita "nessun candidato selezionato". `plot_figures.py` (sorgente
   congelata) non e' stato toccato.
2. **Motivi di parzialita' non duplicati.** `run_locale` aggiungeva due volte i
   motivi "figure" ed "errori di feature"; ora una sola volta.
3. **Test di regressione.** `test_regressions.PairedTableRenders` rende la
   figura con il backend reale, con e senza candidati.
