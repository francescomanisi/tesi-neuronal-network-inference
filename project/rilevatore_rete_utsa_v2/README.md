# UTSA: rilevatore di rete v2 (esplorativo) e verifica cieca

Solo rianalisi degli SPK esistenti. Nessun training, inferenza o simulazione.
Servono, ancora sull'HPC, il rapporto del job 144846 e le cartelle SPK originali.
Gli hash degli input vengono verificati: se cambiano, l'analisi si ferma senza
modificarli. Metodo e assunzioni sono in PROTOCOLLO.md.

## Operazione utente

Caricare rilevatore_rete_utsa_v2.zip in /scratch1/fmanisi/automind_sara_test/ ed eseguire:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d rete2_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e rilevatore_rete_utsa_v2.zip "$p"; bash "$p/rilevatore_rete_utsa_v2/avvia.sh"'
```

Parte UN job ulow con 2 CPU, 12 GB e limite di 2 ore (il limite non e' una stima di
durata). A fine job scaricare dal percorso stampato:
report_rilevatore_rete_utsa_v2_da_condividere.tar.gz. L'archivio viene creato anche
se il job fallisce. Non rilanciare alla cieca: condividere comunque archivio e log.

Codici di uscita: 0 completo; 3 errori tecnici o di rendering parziali (vedi
failures.json e render_errors.json); 4 analisi completata ma test di resa grafica
fallito; altro: preflight o test falliti (vedi slurm_*.err).

## Dopo il job

1. Aprire SOLO DA_ANNOTARE_V2: 16 finestre nuove V01-V16 in PNG/SVG, in ordine casuale.
   Compilare una sola scheda (RISPOSTE_V2.csv o un unico messaggio V01: ... V16: ...).
2. Non aprire prima SIGILLATO_aprire_dopo_annotazione, recordings, REPORT.md o
   development_*.json.
3. Solo dopo: lettura di REPORT.md, dei pannelli recordings/*/sviluppo_*.png
   (v2, v1, controlli e annotazioni sovrapposti; raster rosso = bin elevati)
   e di riepilogo_registrazione.png (aree osservate vs nullo, eventi/minuto).

## Avvertenze
- I test sintetici verificano il comportamento previsto dal progetto, non
  l'accuratezza su dati reali. L'esecuzione HPC prova solo che la pipeline gira.
  La validazione scientifica richiede le annotazioni cieche V.
- Le finestre di sviluppo non sono ground truth cieca; i loro confronti non sono accuratezza.
- Le durate v2 NON sono burst_width AutoMIND e non vanno nel posterior originale.
- Rate negativi/morfologia: questione aperta separata, senza clipping.
- v2_traces.npz contiene conteggi per canale in bin da 100 ms (uint8) ed elevazione
  compattata. Permette analisi per canale in locale senza rileggere gli SPK, alla
  sola scala di 100 ms.
