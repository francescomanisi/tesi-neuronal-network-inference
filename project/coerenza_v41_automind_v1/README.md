# Coerenza v4.1 / AutoMIND (nessun training, nessuna nuova simulazione)

Domanda: se i burst li trova v4.1 e larghezza/offset li calcola il codice AutoMIND
sullo stesso rate, le 4 feature temporali del posterior coincidono con quelle del
rilevatore ufficiale usato nel training? Se si, le feature v4.1 dei dati UTSA sono
compatibili col posterior originale. Se no, serve riaddestrare solo il posterior.

Input (sola lettura): i `simulation_raw.pickle` gia salvati sull'HPC (fino a 256)
e le opzioni di analisi del target NSF. Criteri e decisione in `PROTOCOL.json`,
scritti prima dei risultati.

## Avvio (un comando)

Caricare lo ZIP in `/scratch1/fmanisi/automind_sara_test/` e lanciare:

```bash
cd /scratch1/fmanisi/automind_sara_test && rm -rf coerenza_v41_automind_v1 && unzip -q coerenza_v41_automind_v1.zip && bash coerenza_v41_automind_v1/avvia.sh
```

Risorse: ulow, 8 CPU, 48 GB, 12 h. A fine job (anche se fallisce) scaricare
`<cartella>/report_coerenza_v41_automind.tar.gz` (percorso stampato all'avvio).

## Cosa aprire

- `REPORT.md`: verdetto per vista e metodo, tabella delle feature.
- `confronto_native.png`, `confronto_60_exc_neurons.png`: ufficiale vs v4.1.
- `tasks/000..011/*.png`: tracce di esempio (blu ufficiale, rosso v4.1 ancorato).
- `evaluation.json`, `comparison.csv`, `results.json`, `failures.json`.
- `diagnostica_sintetica_v41.txt`: test sintetico non bloccante.
