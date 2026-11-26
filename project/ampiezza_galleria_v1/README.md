# Galleria delle simulazioni del controllo di ampiezza

Nessuna simulazione nuova e nessun training. Rilegge le 320 simulazioni del training gia' usate dal job 146873
e salva, per ciascuna, i conteggi dei 60 canali virtuali a 100 ms, gli eventi v4.2 e il rate E a 10 ms
(stessa vista MEA e stessi semi del job 146873). Con questi file le immagini raster/rate vengono disegnate in locale.

Avvio:

```bash
cd /scratch1/fmanisi/automind_sara_test && rm -rf ampiezza_galleria_v1 && unzip -q ampiezza_galleria_v1.zip && bash ampiezza_galleria_v1/avvia.sh
```

Risorse: ulow, 16 CPU, 32 GB, 3 h (stima 20-40 min). Scaricare `report_ampiezza_galleria.tar.gz`
(circa 30-60 MB, contiene i file .npz).
