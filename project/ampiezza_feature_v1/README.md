# Misure di ampiezza: il simulatore riesce a produrre i valori UTSA?

Nessuna simulazione nuova, nessun training. Si rileggono i `simulation_raw.pickle` gia' salvati:

- **training** (decisivo): le righe accettate del training risimulate dal job 145246;
- **altre** (solo descrittivo): simulazioni PPC/vicini di altri job, non un campione del prior.

Ogni simulazione viene vista come una MEA a 60 canali (stessa funzione dei job precedenti),
binnata a 100 ms e analizzata con il rilevatore v4.2. Su ogni evento si misurano quattro grandezze
senza unita': reclutamento dei canali al picco, contrasto picco/fondo, frazione di spike nei burst,
occupazione di fondo. I valori reali UTSA (`reali_utsa.json`) sono stati calcolati in locale con lo
stesso `features.py` sui conteggi a 100 ms delle 8 registrazioni. Le regole di esito sono in
`PROTOCOL.json`, scritte prima dei risultati.

## Avvio (un comando)

Caricare lo ZIP in `/scratch1/fmanisi/automind_sara_test/` e lanciare:

```bash
cd /scratch1/fmanisi/automind_sara_test && rm -rf ampiezza_feature_v1 && unzip -q ampiezza_feature_v1.zip && bash ampiezza_feature_v1/avvia.sh
```

Risorse: ulow, 16 CPU, 32 GB, 4 h (stima: 30-60 min). A fine job, anche se fallisce, scaricare
`report_ampiezza_feature.tar.gz` dal percorso stampato.

## Cosa aprire

`REPORT.md`, `distribuzioni_ampiezza.png`, `valutazione.json`, `risultati_simulazioni.csv`.
