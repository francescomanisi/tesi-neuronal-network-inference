# Avvio AutoMEA UTSA

Modalita: Max Interval originale + correzioni dichiarate + sensibilita alla
partecipazione. NON usa il modello neurale preaddestrato. Vedere PROTOCOLLO.md.

Carica automea_utsa_v1.zip in /scratch1/fmanisi/automind_sara_test/ e lancia:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d automea_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e automea_utsa_v1.zip "$p"; bash "$p/automea_utsa_v1/avvia.sh"'
```

Non cancellare la cartella del job144846 o le cartelle SPK: vengono rilette.
Nessuna installazione, training, nuova simulazione o modifica di SpiQ.
Limite 6 ore, 16GB/2CPU; non e una stima di durata o attesa in coda.

A fine job scarica dal percorso stampato:
report_automea_utsa_da_condividere.tar.gz

Condividi prima l'archivio per verificare stato ed errori. Immagini:
recordings/<nome>/overview.png e reviewed_Wxx.png, anche in SVG.
NUOVE_FINESTRE/APRI_QUI.html raccoglie 16 pannelli non annotati dagli algoritmi;
RISPOSTE.csv permette eventuale revisione in un solo gruppo. Non occorre inviare
16 messaggi separati. Se il job fallisce, condividi comunque archivio e log.
