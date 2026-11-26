# UTSA: rilevatore di rete v3 (ibrido) e nuova verifica cieca

Solo rianalisi degli SPK esistenti. Nessun training, inferenza o simulazione.
Servono, ancora sull'HPC, il rapporto del job 144846 e le cartelle SPK originali; gli hash
degli input vengono verificati. Metodo, storia delle scelte e limiti in PROTOCOLLO.md.

## Operazione utente

Caricare rilevatore_rete_utsa_v3.zip in /scratch1/fmanisi/automind_sara_test/ ed eseguire:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d rete3_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e rilevatore_rete_utsa_v3.zip "$p"; bash "$p/rilevatore_rete_utsa_v3/avvia.sh"'
```

Parte UN job ulow con 2 CPU, 12 GB e limite di 2 ore. A fine job scaricare dal percorso stampato:
report_rilevatore_rete_utsa_v3_da_condividere.tar.gz. L'archivio viene creato anche su fallimento.

Codici di uscita: 0 completo; 3 errori tecnici o di rendering parziali; 4 analisi completa ma
test di resa grafica fallito; altro: preflight o test falliti (vedi slurm_*.err).

## Dopo il job
1. Aprire SOLO DA_ANNOTARE_V3: 16 finestre nuove T01-T16. Annotare da soli, in una sola
   scheda (RISPOSTE_V3.csv o un unico messaggio T01: ... T16: ...).
2. Non aprire prima SIGILLATO_aprire_dopo_annotazione, recordings o REPORT.md.
3. Solo dopo: REPORT.md e recordings/*/sviluppo_*.png. Le tracce mostrano v3, il regime
   di burst, v2 accettati/respinti, v1 e i controlli AutoMIND.

## Avvertenze
- I test sintetici verificano il comportamento previsto, non l'accuratezza sui dati reali.
- v2 e v1 vengono ricalcolati e confrontati con gli hash dei job 144879 e 144876.
- Le durate NON sono burst_width AutoMIND e non vanno nel posterior originale.
- Rate negativi/morfologia: questione aperta separata, senza clipping.
