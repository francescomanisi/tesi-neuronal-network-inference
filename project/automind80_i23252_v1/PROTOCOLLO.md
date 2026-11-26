# AutoMIND 0.8, confronto su i23252

Stessi sei input e diciotto finestre del job145153, verificati tramite hash dei
metadata/SPK e risultati salvati. V4/v4.1 non vengono ricalcolate o modificate.

Il modulo numerico spikes_summary.py degli autori e incluso byte per byte dal
checkout gia usato per i controlli Demo 2. Si evita l'importazione circolare del
pacchetto senza riscrivere l'algoritmo. Parametri del file MK1 originale su HPC:
5065886_MK1_params_dict_analysis_updated.pickle, SHA256 vincolato alla verifica
precedente. Ratio richiesto 0.8; nessuna esplorazione di altre soglie.

Rate autore: conversione campioni/secondi come nel precedente controllo UTSA;
bin iniziale 200 microsecondi, smoothing 5 ms, downsampling a 1 ms, media sui canali.
Il riferimento ad "exc" e la convenzione dell'adattatore MEA, non una classificazione
biologica dei neuroni registrati. La prominenza e valutata rispetto a 0.8 del massimo
da 20 s alla fine della registrazione, distanza minima 0.5 s, wlen 20 s, rel_height 0.95.
La soglia e globale secondo le opzioni dell'autore: non si ricalcola in ogni zoom.

Marcatori AutoMIND verdi, v4 blu, v4.1 rossi, sulle medesime finestre. Zoom con raster
spike; panoramiche complete con occupazione canali in bin 100 ms. I massimi sono
misurati su segnali diversi (rate contro occupancy smussata), possono differire in tempo.

Conteggi: picchi dentro la finestra e intervalli che la intersecano riportati separatamente.
Larghezze diverse non equiparate. N07/N17 eventi al bordo, N11 incerta, N13 segmentazione
ambigua; nessuna revisione dei riferimenti per far coincidere il risultato. Conteggi
senza tempi manuali non danno precisione/recall. Nessun training o posterior.

Output: report, confronto numerico, 18 pannelli + 6 panoramiche, rate/eventi, hash,
codice e log in report_automind80_i23252_da_condividere.tar.gz. Limite Slurm 3 ore,
16 GB, 2 CPU. Test reali SciPy/Brian2 obbligatori su HPC; skip locale dichiarato.
