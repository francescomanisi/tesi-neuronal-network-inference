# Recupero del PPC NSF6 contro controllo ufficiale (pacchetto `nsf_recupero_v1`)

Pacchetto **correttivo** per il run gia eseguito di `nsf_ricostruzione_v1`
(`/scratch1/fmanisi/automind_sara_test/nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o`,
job 143943 training + 143944 PPC). **Non rifa training ne simulazioni**: legge i
dati conservati sul cluster, rianalizza le 4 simulazioni la cui analisi era
fallita per un NaN nel JSON e rigenera figure, tabelle e rapporto.

Che cosa e cambiato e perche: `MODIFICHE.md`. Il protocollo scientifico
(`PROTOCOL.json`) e invariato.

## Primo passaggio

Copia `nsf_recupero_v2.zip` in `/scratch1/fmanisi/automind_sara_test/` (MobaXterm).
(`v2` = stesso codice di v1; il launcher scrive il registro del comando nella
cartella del run invece che in quella del codice: in v1 quel file faceva
fallire il test del manifest e il job 143989 si e fermato prima del recupero.)

## Lancio (un solo comando)

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d recupero_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e nsf_recupero_v2.zip "$p"; bash "$p/nsf_recupero_v1/avvia_recupero.sh"'
```

Il launcher, sul nodo di login, fa solo controlli in lettura (integrita del
pacchetto, presenza di piano e target, quanti task `simulation_error` hanno
`simulation_raw.pickle`), copia il codice in `<run>/code_recupero_<utc>` (il
`code/` originale resta intatto) e sottomette **un job** `NSF6_recupero`
(ulow, 2 CPU, 16 GB, 2 h). Il job verifica il pacchetto, esegue i test locali e
lancia `recover_run.py`. Per un run diverso: `bash .../avvia_recupero.sh CARTELLA_RUN`.

## Cosa scaricare

`<run>/recupero_v1/nsf_recupero_da_condividere.tar.gz` (se `recupero_v1` esisteva
gia, la cartella ha un suffisso temporale: il percorso esatto e nel log
`slurm_recupero_<job>.out`). Contiene:

| File | Contenuto |
|---|---|
| `RAPPORTO_RECUPERO.md` | correzioni, dati disponibili, rianalisi, controllo figure, valutazione congiunta |
| `figures/candidati/*.png/pdf` | una figura per ognuna delle 120 simulazioni (anche senza dati, con motivo) |
| `figures/*_galleria.png` | profilo di ogni circuito e seme, per ramo |
| `figures/confronto_profili.png` | profili normalizzati -1..+3 s: riferimento contro i due rami |
| `figures/sei_caratteristiche.png`, `metriche_morfologiche.png` | per circuito e seme, accoppiati fra rami |
| `figures/valutazione_congiunta.png`, `stati.png` | tempi + forma + esiti sul denominatore completo |
| `metrics/candidates.csv` | stato, feature, errori di screening, metriche di forma per task |
| `disponibilita_dati.csv`, `controllo_figure.csv` | file presenti per task; pannelli senza dati e motivo |
| `valutazione_congiunta.json`, `profili_normalizzati.npz` | riassunti e profili con la loro griglia |
| `candidates/<task>/` | solo i task rianalizzati: `status.json` (con `recovery`), `analysis.json` |

## Exit code del job

`0` recupero completo e figure senza problemi di specifica; `3` recupero
parziale (task non rianalizzabili, figure mancanti o traccia non identica alla
v1: tutto elencato nel rapporto); `2` errore.

## Limiti (invariati)

Un solo riferimento reale; ampiezze native non calibrate; soglie del QC
morfologico esplorative; il confronto ufficiale contro ricostruito non isola
l'effetto delle due feature aggiunte; le metriche di forma esistono solo per i
candidati con almeno 3 epoche accettate.

## Pacchetto originale

I file del training e del PPC (`avvia_nsf_ricostruzione.sh`, `lancio_*_nsf.slurm`,
`run_pipeline_*.py`, ...) sono copiati invariati perche i test e i moduli
condivisi li richiedono; **non vanno rilanciati** per questo recupero.
