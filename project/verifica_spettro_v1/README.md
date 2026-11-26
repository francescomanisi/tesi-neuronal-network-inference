# Verifica dello spettro come condizionamento (pacchetto `verifica_spettro_v1`)

Job breve, **senza training e senza simulazioni**, per decidere se addestrare un
posterior condizionato sullo spettro di potenza (colonne `psd_*` del training
AutoMIND) oltre alle 4 feature temporali. Protocollo e criteri, fissati prima di
vedere i dati: `PROTOCOL_VERIFICA.json`.

## Che cosa controlla

1. **Supporto**: lo spettro del riferimento Demo 2, normalizzato come fanno gli
   autori (`logPSD_scaler`), cade dentro la nuvola degli spettri delle 102.526
   simulazioni del training accettate dal QC? Per cinque bande di frequenza.
2. **Rumore di fondo**: 64 canali MEA contro migliaia di neuroni simulati. E il
   motivo piu plausibile per cui gli autori spengono la PSD sugli organoidi.
3. **Ridondanza**: quanto delle potenze di banda (e di 9 feature di burst
   candidate) e gia spiegato dalle 4 temporali.
4. **Forma**: sulle simulazioni del PPC, le potenze di banda sono legate a
   salita, decadimento e plateau del profilo?
5. Dove cadono nel training le 2 feature morfologiche usate in NSF6 (per esempio
   quanti sottopicchi valgono zero).

## Caricamento e lancio

Copia `verifica_spettro_v1.zip` in `/scratch1/fmanisi/automind_sara_test/`, poi:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d spettro_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e verifica_spettro_v1.zip "$p"; bash "$p/verifica_spettro_v1/avvia_verifica_spettro.sh"'
```

Un job `NSF6_spettro` (ulow, 4 CPU, 32 GB, 4 h al massimo). Legge il CSV di training
in streaming una volta (la parte piu lunga) e calcola gli spettri di riferimento e
PPC con la funzione ufficiale. Scrive solo in `<run>/verifica_spettro_v1`.

## Cosa scaricare

`<run>/verifica_spettro_v1/verifica_spettro_da_condividere.tar.gz`:
`VERIFICA_SPETTRO.md` (decisione proposta e tabelle), `verifica_spettro.json`,
`spettri.npz` e le figure in `figure/`.

## File

| File | Ruolo |
|---|---|
| `spectral_check.py` | funzioni numeriche, copie fedeli di `manual_filter_logPSD` e `logPSD_scaler` |
| `run_verifica.py` | orchestrazione del job, controllo di allineamento delle righe |
| `plots_spettro.py`, `report_spettro.py` | figure e rapporto |
| `feature_contract.py`, `table_io.py`, `json_safe.py`, `verifica_pacchetto.py` | copiati invariati dai pacchetti precedenti |
| `avvia_verifica_spettro.sh`, `lancio_verifica_spettro.slurm` | launcher e job |
| `test_*.py` | test locali, eseguiti anche dal job prima di partire |
