# UTSA: rilevatore di rete v4 (inviluppo) e nuova verifica cieca

Solo rianalisi degli SPK esistenti. Nessun training, inferenza o simulazione.
Servono, ancora sull'HPC, il rapporto del job 144846 e le cartelle SPK originali; gli hash
vengono verificati. Metodo, scelte e limiti in PROTOCOLLO.md.

## Operazione utente

Caricare rilevatore_rete_utsa_v4.zip in /scratch1/fmanisi/automind_sara_test/ ed eseguire:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d rete4_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e rilevatore_rete_utsa_v4.zip "$p"; bash "$p/rilevatore_rete_utsa_v4/avvia.sh"'
```

Parte UN job ulow con 2 CPU, 12 GB e limite di 3 ore (100 surrogate per registrazione).
Scaricare report_rilevatore_rete_utsa_v4_da_condividere.tar.gz dal percorso stampato.
L'archivio viene creato anche su fallimento.

Codici di uscita: 0 completo; 3 errori tecnici o di rendering parziali; 4 resa grafica
fallita; altro: preflight o test falliti (slurm_*.err).

## Dopo il job
1. Aprire SOLO DA_ANNOTARE_V4 (U01-U16), annotare da soli, una sola scheda o un unico messaggio.
2. Non aprire prima SIGILLATO_aprire_dopo_annotazione, recordings o REPORT.md.
3. Dopo: REPORT.md e recordings/*/sviluppo_*.png, con inviluppo, soglia e tracce di v4,
   unione, v3, v2, v1 e AutoMIND.

## Avvertenze
- I test sintetici verificano il comportamento previsto, non l'accuratezza sui dati reali.
- v1, v2 e v3 vengono ricalcolati e confrontati con gli hash dei job 144876, 144879 e 144917.
- Le durate NON sono burst_width AutoMIND e non vanno nel posterior originale.
