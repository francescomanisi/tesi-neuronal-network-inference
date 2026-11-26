# Esplorazione della morfologia del burst (pacchetto `esplorazione_morfologia_v1`)

Distingue tre spiegazioni del perche i posterior non riproducono la forma del
burst del riferimento Demo 2 (picco appuntito, sottopicchi, variabilita):

| Ipotesi | Test |
|---|---|
| **B. misura**: 64 canali MEA contro migliaia di neuroni simulati | Parte 1: le simulazioni del PPC gia salvate vengono "osservate come MEA" (64 neuroni, oppure 64 canali multi-unita con il rate per canale del riferimento) e rianalizzate con le stesse opzioni. Nessuna simulazione nuova. |
| **A. regione rara**: il modello puo, ma il prior la campiona poco (1.7% del training ha sottopicchi) | Parte 2: le 40 righe del training piu vicine al riferimento sulla forma vengono risimulate con i loro parametri e semi; si guarda se somigliano al riferimento. |
| **C. limite del modello** | Se A e B falliscono entrambe. |

Nessun training. Protocollo: `PROTOCOL_ESPLORAZIONE.json`.

## Caricamento e lancio

Copia `esplorazione_morfologia_v2.zip` (v2: aggiunto `run_state.py`, mancante in v1; parte 1 salvata subito e parte 2 protetta) in `/scratch1/fmanisi/automind_sara_test/`, poi:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d morf_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e esplorazione_morfologia_v2.zip "$p"; bash "$p/esplorazione_morfologia_v1/avvia_esplorazione.sh"'
```

Un job `NSF6_morfologia` (ulow, 8 CPU, 40 GB, 8 h al massimo). Scrive solo in
`<run>/esplorazione_morfologia_v1`.

## Cosa scaricare

`<run>/esplorazione_morfologia_v1/esplorazione_da_condividere.tar.gz`:
`ESPLORAZIONE_MORFOLOGIA.md`, `esplorazione.json`, `misure_per_variante.csv` e le
figure in `figure/` (misura del PPC e dei vicini, riproducibilita, una figura per
ogni vicino risimulato, gallerie dei profili).

## File

| File | Ruolo |
|---|---|
| `misura_mea.py` | osservazione delle simulazioni come MEA e riassunto di feature, spettro e forma |
| `vicini_training.py` | scelta deterministica dei 40 vicini dal training accettato |
| `run_esplorazione.py` | orchestrazione: parte 1, risimulazione, parte 2 |
| `plots_esplorazione.py`, `report_esplorazione.py` | figure e rapporto |
| `fc_names.py` | nomi delle feature e delle metriche di forma |
| `ppc_worker.py`, `pool_runner.py`, `timeout_guard.py`, `prior_guard.py`, `analysis_contract.py`, `quality_core.py`, `legacy_core.py`, `trace_utils.py`, `figure_spec.py`, `plot_figures.py`, `json_safe.py`, `feature_contract.py`, `PRIOR_CONTRACT.json` | copiati invariati da `nsf_recupero_v1` (stessa catena di simulazione, analisi e figure del PPC) |
| `spectral_check.py` | copiato invariato da `verifica_spettro_v1` |
| `avvia_esplorazione.sh`, `lancio_esplorazione.slurm` | launcher e job |
