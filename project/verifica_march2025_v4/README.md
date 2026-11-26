# Verifica v4 su sara_march2025.zip (Mesh-MEA)

Stessa procedura della verifica esterna (job 145000), applicata SOLO a sara_march2025.zip:
1. apre lo ZIP e ne copia le registrazioni SpiQ nella cartella del job (l'originale non viene
   toccato; il suo SHA256 finisce nel rapporto);
2. esclude per hash le registrazioni di sviluppo della v4 e i duplicati;
3. applica la v4 congelata a tutte le registrazioni idonee (attese 12);
4. prepara 20 finestre cieche M01-M20: 5 registrazioni per serie del nome (M416, M424) x 2
   finestre, scelte senza usare le rilevazioni.

Nessun training, posterior o simulazione. Regole e criterio in PROTOCOLLO.md.

## Operazione utente

Caricare verifica_march2025_v4.zip in /scratch1/fmanisi/automind_sara_test/ ed eseguire:

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d mar25_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e verifica_march2025_v4.zip "$p"; bash "$p/verifica_march2025_v4/avvia.sh"'
```

Job ulow con 2 CPU, 16 GB e limite di 4 ore. Scaricare
report_verifica_march2025_v4_da_condividere.tar.gz dal percorso stampato (creato anche su
fallimento; non contiene le copie degli spike).

## Dopo il job
REPORT.md contiene solo l'inventario. Annotare da soli DA_ANNOTARE_MARCH2025 (M01-M20); non
aprire SIGILLATO_aprire_dopo_annotazione prima di aver finito.
