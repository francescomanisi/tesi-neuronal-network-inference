# Fattibilita del riaddestramento del solo posterior con v4.1

Nessun training e nessuna inferenza. Due parti:

- **A (circa 30 min, nessuna simulazione):** stesse 256 simulazioni del job 145197, con
  l'ancoraggio corretto. Dice quanto del NON_COERENTE dipendeva dal difetto di ancoraggio.
- **B (circa 3 ore):** 320 righe accettate del training, scelte a caso, risimulate con i loro
  parametri e semi. Misura tempo per simulazione, riproducibilita, quante sono misurabili con
  la procedura v4.1 in osservazione MEA (60 canali) e stima le ore CPU del riaddestramento.

Regole in `PROTOCOL.json`, scritte prima dei risultati.

## Avvio (un comando)

Caricare lo ZIP in `/scratch1/fmanisi/automind_sara_test/` e lanciare:

```bash
cd /scratch1/fmanisi/automind_sara_test && rm -rf fattibilita_riaddestramento_v1 && unzip -q fattibilita_riaddestramento_v1.zip && bash fattibilita_riaddestramento_v1/avvia.sh
```

Risorse: ulow, 8 CPU, 48 GB, 12 h. A fine job (anche se fallisce) scaricare
`report_fattibilita_riaddestramento.tar.gz` dal percorso stampato. Gli spike risimulati
restano sull'HPC (servono per il riaddestramento) e non entrano nell'archivio.

## Cosa aprire

`REPORT.md`, `A_ancoraggio_v1_v2.png`, `B_distribuzioni_procedura.png`, `B_summary.json`.
