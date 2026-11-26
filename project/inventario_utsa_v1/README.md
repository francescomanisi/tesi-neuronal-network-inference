# inventario_utsa_v1 - inventario e qualita' delle registrazioni UTSA

Primo passo sui dati di Sara (UTSA), gia' passati in SpiQ. **Nessuna simulazione,
nessun campionamento dal posterior, nessun training.** Serve a decidere quali
registrazioni sono adatte all'inferenza e com'e' la loro morfologia rispetto a
quello che il modello sa produrre.

## Cosa fa, per ogni cartella `.dat`

1. Legge frequenza e durata da `meta.toml` (Tick, Nsamples): niente `t_end` fisso.
2. Controlla gli spike di `SPK/spk_*.txt` (2 colonne, valori finiti, ordinati,
   dentro [0, durata)); canali vuoti e problemi finiscono nel rapporto.
3. Scrive un NPZ per registrazione (`<run>/npz/`, resta sull'HPC) nel formato del
   riferimento della Demo 2.
4. Calcola con AutoMIND (impostazioni di analisi del posterior ufficiale, invariate)
   le feature sull'intera registrazione e conta i burst con la soglia ufficiale e
   con le soglie di prova 0,5 e 0,2.
5. Divide la registrazione in **segmenti da 200,1 s** (la durata delle simulazioni:
   8 segmenti per 1800 s) e per ognuno calcola feature ufficiali, posizione nel
   training (z del posterior), forma del burst con la stessa pipeline della Demo 2
   e la **distanza di forma minima dalle 1.810 simulazioni gia' eseguite**
   (`simulazioni_forma.csv`). Per confronto, per la Demo 2 quel minimo e' 1,30.

## Come si lancia

Carica `inventario_utsa_v1.zip` in `/scratch1/fmanisi/automind_sara_test/`, poi:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d inv_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e inventario_utsa_v1.zip "$p"; bash "$p/inventario_utsa_v1/avvia_inventario.sh"'
```

Di default legge `dati_.dat_nuovi/`; per un'altra cartella aggiungere il percorso
come argomento di `avvia_inventario.sh`. Il job (`ulow`, 2 CPU, 24 GB, 3 h) esegue
prima gli unittest. A fine job scaricare
`<run>/report_inventario_utsa_da_condividere.tar.gz`.

## Cosa contiene l'archivio

`REPORT_UTSA.md`, `registrazioni.csv` (una riga per registrazione),
`segmenti.csv` (una riga per segmento), `profili_normalizzati.npz`,
`esclusioni.json`, figure (`reg_<ora>_<condizione>.png` e
`riepilogo_condizioni.png`), log Slurm. Gli NPZ restano sull'HPC.

## Regole

- I flag (`pochi burst`, `non stazionaria`, `fuori dal training`, `forma poco
  misurabile`) sono etichette descrittive dichiarate in `PROTOCOL_UTSA.json`, non
  criteri biologici; nessuna registrazione viene esclusa dalle tabelle per un flag.
- Un valore non calcolabile resta `n/d` con motivo, mai zero.
- `simulazioni_forma.csv` e' verificata dai test: rispetto alla Demo 2 riproduce
  esattamente il minimo 1,298.
- `legacy_core`, `quality_core`, `shape_features`, `round_protocol`, `trace_utils`,
  `feature_contract`, `json_safe`, `verifica_pacchetto` sono copie invariate dei
  pacchetti precedenti.
