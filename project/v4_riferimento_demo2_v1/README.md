# v4 sul riferimento degli autori Demo 2

Un job senza simulazioni, training o modifiche v4. Usa i primi 250 s del riferimento
reale del benchmark; se disponibile solo la copia PPC, usa 200.1 s e lo dichiara.
Canali MEA originali, non sottocampioni di neuroni simulati.
Spike in secondi, rate e rilevatore AutoMIND originali; opzioni originali verificate
con hash del progetto. I sorgenti riusati sono congelati in FROZEN_SOURCES.json.

Output: traccia completa, finestre consecutive da 25s con rate+raster+occupazione,
PNG/SVG senza marcatori e con marcatori, gallery APRI_QUI.html, ANNOTAZIONI.csv,
picchi/eventi e provenienza. Il confronto AutoMIND non e una ground truth.
Per verificare tutti i burst e falsi positivi occorre annotare tutte le finestre
prima di aprire i confronti. Picchi ai bordi assegnati una volta; intervalli possono
comparire in due pannelli. Nullo surrogate non e una misura di falsi reali.

Job ulow 2 CPU 12GB limite 1h (non durata prevista). Archivio anche se fallisce,
salvo terminazioni non intercettabili. Localmente solo test NumPy; il test ufficiale
SciPy/Brian2 e il rendering sono eseguiti nel job HPC.
