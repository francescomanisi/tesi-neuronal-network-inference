# Modifiche di `nsf_recupero_v1` rispetto a `nsf_ricostruzione_v1`

Scopo: rendere leggibili e completi i risultati del run gia eseguito
(`nsf_20260930T140310Z_bgtR6o`, job 143943 + 143944) **senza nuovo training e
senza nuove simulazioni**. Il protocollo scientifico (`PROTOCOL.json`) e
invariato: stessi rami, piano 20 x 3 x 2, semi, campioni, riferimento, dizionario
di analisi, QC morfologico, scale dell'errore di screening.

## 1. Profili normalizzati vuoti (bug di visualizzazione)

**Sintomo.** `confronto_profili.png`, il pannello "profilo" di ogni figura per
candidato e tutte le 120 celle delle due gallerie erano vuoti.

**Causa verificata.** `quality_core` salva i profili sulla griglia dell'epoca
`legacy_core.GRID` = -1 .. +3 s, passo 1 ms, **4001 campioni**. `figure_spec`
dava ai pannelli l'asse `trace_utils.zoom_grid()` = -1 .. +1 s, **2001
campioni**. `plot_figures._draw_panel_matplotlib` saltava senza avviso ogni
serie e banda di lunghezza diversa dall'asse. Il test della fixture costruiva i
profili proprio su `zoom_grid()`, quindi non poteva accorgersene.

**Correzione.**
- `trace_utils.profile_grid()` restituisce `legacy_core.GRID`; tutti i pannelli
  dei profili usano questa griglia. `profile_band(..., grid=...)` verifica la
  lunghezza e solleva `ProfileGridError` se non coincide.
- `plot_figures.validate_spec()` elenca ogni serie/banda incompatibile: il
  pannello mostra "SERIE NON DISEGNATE" e il problema e scritto in
  `figures_index.json` (`spec_problems`). Mai piu scarti silenziosi.
- La fixture di `test_plot_fixture.py` usa la griglia vera; `test_recupero.py`
  riproduce l'incompatibilita della v1 e verifica che venga segnalata.

## 2. Quattro analisi perse per NaN nel JSON

**Sintomo.** `nsf6_ricostruito_c012_s0/s1/s2` e `nsf6_ricostruito_c013_s1`:
simulazioni complete (200.1 s, non early-stopped) in stato `simulation_error`.

**Causa verificata (traceback in `status.json`).** `ppc_worker.analyze_and_store`
riga 220: `json.dumps(..., allow_nan=False)` su `analysis.json`. Il NaN viene
dalle righe per epoca di `quality_core.epoch_metrics`: quando il profilo
normalizzato non attraversa un livello (es. non torna sotto 0.1 entro +3 s),
`legacy_core.crossing()` restituisce NaN e quindi `width_10_s`, `decay_90_10_s`,
ecc. sono NaN. `rate_trace.npz` e `quality_profiles.npz` erano gia stati scritti
prima del crash; `simulation_raw.pickle` e conservato (default `keep_raw`).

**Correzione.**
- Nuovo `json_safe.py`: NaN/inf diventano `null` e ogni sostituzione e registrata
  in `non_finite_fields` (percorso + tipo originale). **Nessun valore e
  convertito in zero.** `allow_nan=False` resta attivo come seconda barriera.
- `ppc_worker.write_json` usa `json_safe`. La logica dopo `run_simulator` e ora
  la funzione `analyze_simulation` (codice invariato, solo estratto), cosi il
  recupero esegue **esattamente** la stessa analisi del worker.
- Il QC morfologico non cambia: le epoche con attraversamento mancante erano gia
  marcate `missing_crossing = true` e i riassunti (`*_median`) ignoravano i non
  finiti anche in v1.

## 3. Recupero dai dati conservati (`recover_run.py`)

- Legge il run, non scrive nulla nelle sue cartelle: output in `<run>/recupero_v1`.
- Inventario dei file per task (`disponibilita_dati.csv`).
- Per ogni `simulation_error` con `simulation_raw.pickle`: `analyze_simulation`
  con lo stesso `analysis_options.pickle` e lo stesso seme 2026093003; lo stato
  originale e conservato in `status.json -> recovery`; la traccia ricalcolata e
  confrontata byte per byte con il `rate_trace.npz` della v1 (`trace_identity`).
- Ricostruisce `metrics/candidates.csv` (con errori per feature e metriche di
  forma), figure, `controllo_figure.csv`, `valutazione_congiunta.json`,
  `profili_normalizzati.npz` (griglia inclusa) e `RAPPORTO_RECUPERO.md`.
- Archivio leggero `nsf_recupero_da_condividere.tar.gz` (senza pickle e senza
  tracce di rate complete).

## 4. Impaginazione e contenuto delle figure

- Figura per candidato 3 x 2: traccia completa del riferimento | della
  simulazione (scale native separate); zoom di burst -1..+3 s del riferimento |
  della simulazione (prima ±1 s su un solo asse con scale native diverse, che
  tagliava i burst di durata ~1.5 s); profilo normalizzato su -1..+3 s; tabella
  con le 6 feature (riferimento, simulazione, errore di screening), le 5 metriche
  di forma e l'eventuale nota di recupero.
- Titolo e sottotitolo a capo su piu righe, margini calcolati in pollici, note
  dei pannelli sopra l'area di disegno: niente piu sovrapposizioni.
- **Una figura per ogni task del piano** (120), anche senza dati: i pannelli
  vuoti dicono perche (es. `early_stopped`). In v1 3 figure erano saltate.
- Gallerie: assi condivisi, stato e motivo del dato mancante in ogni cella.
- `sei_caratteristiche` e `metriche_morfologiche`: punti posizionati per
  (circuito, seme) e accoppiati fra i rami. In v1 i valori disponibili erano
  compattati e uniti da linee, quindi la stessa x indicava circuiti diversi nei
  due rami. Assi log per le feature log10 del contratto.
- Nuova `valutazione_congiunta.png`: errore di screening per feature e
  |differenza| delle metriche di forma (mediana e q25-q75, con n per ramo),
  esiti sul denominatore completo.

## 5. Valutazione congiunta (`joint_eval.py`)

Descrittiva, nessuna soglia nuova: esiti su 60 simulazioni per ramo, errori per
feature sui candidati `analyzed`, metriche di forma sui candidati `compared`,
esclusioni per motivo, coerenza fra semi. Il rapporto dice metrica per metrica
quale ramo ha la mediana piu bassa e non trae conclusioni di miglioramento
morfologico generale.

## File toccati

| File | Tipo |
|---|---|
| `json_safe.py`, `recover_run.py`, `joint_eval.py`, `test_recupero.py` | nuovi |
| `avvia_recupero.sh`, `lancio_recupero.slurm` | nuovi (launcher del recupero) |
| `figure_spec.py`, `plot_figures.py` | riscritti (stessa interfaccia di `generate_all`) |
| `trace_utils.py` | griglia dei profili e finestra asimmetrica aggiunte |
| `ppc_worker.py` | `write_json` sicuro, `analyze_simulation` estratta |
| `test_plot_fixture.py` | fixture sulla griglia vera, nuovi controlli |
| `README.md`, `MODIFICHE.md`, `SHA256SUMS` | documentazione e manifest |
| tutti gli altri | copiati invariati da `nsf_ricostruzione_v1` |
