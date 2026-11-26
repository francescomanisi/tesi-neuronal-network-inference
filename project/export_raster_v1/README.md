# export_raster_v1

Estrae il raster per unità (bin di 100 ms) di 12 simulazioni già presenti sul cluster:
- righe 0831770, 0693289 e 0240122;
- per ciascuna, la versione originale e i semi 1–3.

Serve a mostrare il raster, oltre al rate di popolazione, nel secondo set di annotazione cieca.

Cosa fa e cosa no:
- Non simula niente: legge solo i pickle esistenti (circa 25 MB l'uno).
- Controlla lo SHA-256 di ogni pickle prima di leggerlo.
- Non modifica nessun file di ingresso.

## Come lanciarlo

1. Copia la cartella sul cluster.
2. Attiva l'ambiente Python dei job AutoMIND precedenti: serve brian2 per aprire i pickle.
3. Lancia:
   ```bash
   sbatch run_export.sh
   ```
   In alternativa, in una sessione interattiva:
   ```bash
   python export_raster.py elenco.json risultati
   ```

Ci vogliono pochi minuti.

## Risultato

`export_raster_risultati.tar.gz`, da riportare in locale, contiene:
- `risultati/raster_<nome>.npz`, un file per simulazione, ciascuno di qualche decina di KB;
- `risultati/manifest.json`, con l'esito per ogni simulazione.

Se un pickle ha uno SHA diverso o manca, quella voce risulta `ok: false` e le altre vengono esportate comunque.
