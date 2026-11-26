# Confronto separato con i criteri Trujillo/Gao 2019

Questo job puo essere lanciato indipendentemente dal fix ibrido. Legge gli stessi
ingressi, scrive in una cartella nuova e non cambia nessun rilevatore precedente.
Non simula nuovi circuiti, non addestra posterior e non e una v5 gia validata.

## Cosa cambia e perche

Usa i treni di spike gia disponibili; binarizza ogni canale a1ms, somma i canali
e applica gausswin100 normalizzata, alpha2.5 (sigma19.8ms). La scala risultante e
conteggio di canali con spike, smussato, per bin1ms; non Hz medi per canale.
Spike multipli nello stesso bin dello stesso canale contano una volta sola;
il report registra quante collisioni avvengono.

Tre confronti fissati prima dell'esecuzione:

- ratio80_codefloor: soglia80% del massimo, floor1 nella scala nativa dello script;
- ratio75_codefloor: soglia75%, floor1 nella stessa scala, come nella riga del codice;
- ratio80_total1hz: soglia80%, floor0.001 nativo, equivalente a1spike/s TOTALE:
  controllo della scala assoluta, non una replica certificata delle unita del testo.

Tutti richiedono1s fra principali. Si scelgono prima i piu alti, non il primo in
ordine temporale; parita risolta col primo indice. Finestre dei principali:
[-0.5,+2.5]s. Picchi interni: altezza25% del massimo del kernel, larghezza a meta
prominenza50ms, distanza200ms, prominenza normalizzata1/A, massimo10 picchi.

Si distinguono principale, altro principale nella finestra, picco precedente e
candidato secondario. Si riportano tutti i picchi inclusi quelli principali e
separatamente i candidati secondari. Epoche incomplete non vengono riempite con
zeri. Finestre sovrapposte e altri principali sono segnalati: la finestra3s non
definisce la durata reale, ne certifica un episodio unico. I candidati secondari
nelle finestre sovrapposte non sono assegnati a episodi unici automaticamente.

E un porting operativo NumPy/SciPy, non una riproduzione bit-per-bit MATLAB.
Il crop della gaussiana pari e esplicito e si preferisce il bordo sinistro dei
plateau. Differenze nelle convenzioni numeriche e nei criteri di distanza di
MATLAB/SciPy possono ancora produrre differenze: si salvano tutti gli indici.

## Confronto con AutoMIND e l'ibrido

44 viste simulate (22 circuiti, osservazione nativa e MEA60),14 reali UTSA/i23252,
Demo2 e due controlli null:61 viste. Stessi ID e stesse finestre U/N del job ibrido.
Tutte sono prove di sviluppo gia osservate, non validazione indipendente.

Il job calcola il rate AutoMIND originale e ne verifica le formule e, sulle
simulazioni, la riproduzione della cache. Il rate originale filtrato puo avere
valori negativi: non viene rifiutato o tagliato a zero.
Per ogni variante si salvano i principali nativi e, a parte, le quattro feature
ufficiali sul rate AutoMIND, dopo ancoraggio locale con pad50ms. Indici ancorati,
duplicati/scarti e mancata misurabilita restano espliciti. Queste feature NON
sono automaticamente compatibili con il posterior originale.

Non ricalcola le surrogate v4.2. I risultati v4.2 delle simulazioni sono riportati
dalla cache; il confronto completo con v4.2/ibrido sui reali usera l'archivio del
fix separato. Questo job non dipende dalla sua fine e non ne modifica gli output.

Non introduce anche il gate adattivo locale95%: occorrerebbe un esperimento
distinto con calibrazione dei falsi positivi, altrimenti confonderemmo piu modifiche.
Un risultato con piu eventi non significa automaticamente migliore rilevazione.

## Avvio e output

Caricare confronto_paper_burst_v1.zip in /scratch1/fmanisi/automind_sara_test:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n confronto_paper_burst_v1.zip && bash confronto_paper_burst_v1/avvia.sh
```

Risorse8CPU48GB, limite6h, deadline interna330min. Possono essere in coda entrambi
i job; non c'e dipendenza fra i due. Non cancellare i raw o il run verifica_v42
originale: sono ingressi comuni. Non vengono modificati.

A fine job scaricare report_confronto_paper_burst.tar.gz. FIGURE/APRI_QUI.html
contiene tracce intere e finestre. RESULTS.json conserva primari, picchi interni,
feature e provenienza; WINDOW_COUNTS.json mantiene anche annotazioni e ambiguita.
I test SciPy sono obbligatori sul cluster prima dell'analisi; localmente il runtime
scientifico completo non e disponibile. Fallimenti producono log/status/archivio
parziale; in caso di kill brusco l'archivio puo non essere finalizzato.

## Fonti primarie

- Trujillo/Gao et al.2019: https://doi.org/10.1016/j.stem.2019.08.002
- Metodi p.e5: https://www.axionbiosystems.com/sites/default/files/muotri_cellstemcell_2019.pdf
- Script letto16/10/2026: https://github.com/voytekresearch/OscillatoryOrganoids/blob/master/scripts/corticoid_analysis.m
- Gaussiane: https://www.mathworks.com/help/signal/ref/gausswin.html
- Picchi: https://www.mathworks.com/help/signal/ref/findpeaks.html

Il75% viene dallo specifico script,80% dal testo; non e stata identificata la
revisione esatta usata per ogni figura pubblicata. Non attribuire agli autori
il calo80%/riarmo200ms del nostro ibrido: questo confronto non lo usa.
