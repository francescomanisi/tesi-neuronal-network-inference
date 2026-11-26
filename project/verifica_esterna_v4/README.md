# Verifica esterna v4: inventario + rilevazione congelata + finestre cieche

Un solo job che:
1. inventaria cartelle SpiQ, ZIP e file .h5 gia' presenti sull'HPC;
2. esclude per hash le 8 registrazioni di sviluppo della v4 e i duplicati;
3. applica la v4 congelata alle registrazioni nuove idonee;
4. prepara finestre cieche X01.. scelte senza usare le rilevazioni.

Sorgenti in sola lettura. Gli ZIP vengono estratti in una copia nella cartella del job.
Nessun training, posterior o simulazione. Regole e criterio di verifica in PROTOCOLLO.md.

Questa NON e' la validazione sui nuovi organoidi Crt-Crt: usa i dati gia' disponibili.

## Operazione utente

Caricare verifica_esterna_v4.zip in /scratch1/fmanisi/automind_sara_test/ ed eseguire:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d est4_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e verifica_esterna_v4.zip "$p"; bash "$p/verifica_esterna_v4/avvia.sh"'
```

Di default cerca in /scratch1/fmanisi/automind_sara_test, sottocartelle comprese (salta
output e pacchetti dei job precedenti). Altre cartelle si aggiungono come argomenti di avvia.sh.
Job ulow con 2 CPU, 24 GB e limite di 6 ore. Scaricare
report_verifica_esterna_v4_da_condividere.tar.gz dal percorso stampato. L'archivio viene
creato anche su fallimento e non contiene le copie estratte degli spike.

Codici di uscita: 0 completo; 3 errori tecnici o di rendering; 4 resa grafica fallita;
altro: preflight o test (slurm_*.err).

## Dopo il job
1. Leggere REPORT.md: contiene solo l'inventario (cosa e' stato trovato, escluso e perche').
2. Aprire DA_ANNOTARE_ESTERNO e annotare da soli X01..; una sola scheda o un unico messaggio.
3. Non aprire SIGILLATO_aprire_dopo_annotazione prima di aver finito: contiene la mappa
   delle finestre e i risultati v4.
