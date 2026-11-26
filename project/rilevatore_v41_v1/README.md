# v4.1 pilota: correzione attivita e refrattario per episodio

Nuova versione, v4 congelato. Non imporre un refrattario fisso di2-3s: unisce
burst UTSA realmente ravvicinati. V4.1 fonde supporti a meta prominenza sovrapposti
solo se l'inviluppo tra i massimi non scende sotto80% del picco minore. Un calo
maggiore o supporti disgiunti riarmano. Riarmo anche se l'occupazione grezza
scende sotto60% del minore picco per almeno0.2s: lo smoothing puo' nascondere
brevi pause genuine (caso T09, revisione dichiarata). Un solo marcatore, massimo inviluppo del
gruppo; significativita e massimo P del gruppo. Il gruppo puo' contenere massimi
che singolarmente erano sotto soglia: scelta dichiarata, nullo ricalibrato identico.

Per evitare artefatti in silenzio: z(picco)>0, almeno2canali attivi nel supporto
locale +/-0.3s e rumore minimo1canale (regolarizzazione sulla risoluzione del
conteggio, non soglia biologica). Stessa regola per100surrogate di calibrazione e
20di controllo, con semi originali. Tasso nullo non garantisce zero falsi reali.

Sviluppo dichiarato: prima bozza reset50% univa due eventi U15; aumentato a80%
per preservare la separazione annotata. Tutte W/D/V/T/U e Demo2 sono ora casi
di sviluppo/regressione, non verifiche indipendenti e non accuratezza universale.

Job su:8registrazioni UTSA dal job144936, riferimento reale Demo2dal145110,
2simulazioni a plateau gia salvate dai casi001/008 del job145105. Nessuna nuova
simulazione, inferenza, statistiche posterior o training. Input immutabili/hash.
UTSA: counts_uint8 min(counts,255) conserva counts>0: v4usa esclusivamente quello.
Output PNG/SVG con v4/v4.1 e occupazione dei canali a100ms; non e raster raw.
Demo2/simulazioni mostrano rate originale e occupazione, matching sulle annotazioni
gia ricevute. Restano casi deboli/fusioni/mancati da valutare. Source/provenance nei JSON.

Localmente NumPy/test regressione. Test ufficialeSciPy/Brian2 gia verificato job
145105/145110, ripetuto qui come preflight con librerieHPC. Rendering sul cluster.
Un job ulow2CPU12GB3h limite,non durata prevista. Archivio anche su errore salvo
OOM/SIGKILL. No cancellazioni/sovrascritture di dati sorgente o configurazioni.
