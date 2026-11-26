# Verifica della v4 su sara_march2025.zip (Mesh-MEA)

Seconda verifica su dati aggiuntivi, separata dalla verifica esterna X01-X20 (job 145000, 3D MEA
di altri organoidi). Qui il dispositivo e' diverso: Mesh-MEA, ME21Combi60, 59 canali.
L'inventario del job 145000 indica 12 registrazioni di 1800 s, idonee ma non elaborate perche'
era stato raggiunto il limite di 40. Hanno attivita' molto rada: 3.7-27 spike/s su tutto
l'array, contro una mediana di 44 nello sviluppo. Non e' la validazione sui nuovi organoidi
Crt-Crt. Nessuna identita' o condizione biologica dedotta dai nomi.

## Rilevatore
v4 CONGELATO, byte-identico al job 144936 (FROZEN_SOURCES.json). Nessun parametro modificato
per i dati radi o per il nuovo dispositivo. Nessun ritocco dopo le annotazioni.

## Procedura, fissata prima dei risultati
- Sorgente: solo /scratch1/fmanisi/automind_sara_test/sara_march2025.zip. Lettura in sola
  lettura; copia delle registrazioni SpiQ nella cartella del job; SHA256 dello ZIP nel rapporto.
- Esclusioni e idoneita' come nella verifica esterna: hash in comune con lo sviluppo,
  duplicati, QC SPK, durata >= 120 s, >= 8 canali con spike, >= 100 spike.
- v4 su tutte le registrazioni idonee.
- Campione: 10 registrazioni, alternando le serie del nome "Mesh-MEA-Mxxx" (attese M416 e M424,
  5 ciascuna), ordine casuale con seed 20261014. La serie serve solo al bilanciamento: non e'
  un'etichetta biologica.
- 2 finestre da 20 s per registrazione: partenze multiple di 10 s in [20, durata - 40],
  distanza >= 40 s, scelte senza usare le rilevazioni. Etichette M01-M20, ordine casuale,
  mappa sigillata. Pannello: rate di popolazione dagli spike, raster, canali attivi.

## Criterio, fissato prima delle annotazioni (come la verifica esterna)
- >= 85% dei burst annotati interni trovati;
- extra interni <= 0.2/min di finestre annotate;
- calibrazione <= 0.15 falsi/min per registrazione.

I risultati si riportano separatamente da X01-X20, perche' riguardano un altro dispositivo.

## Limiti
- Due serie di registrazione, possibilmente lo stesso materiale in giorni successivi:
  non sono repliche indipendenti. Da chiarire con Sara.
- Un annotatore. Durate non verificate.
- Le statistiche v4 non sono feature AutoMIND.
