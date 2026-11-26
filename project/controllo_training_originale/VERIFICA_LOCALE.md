# Verifica locale

54 test: 53 superati, 1 HDF5 saltato per assenza di h5py sul PC. La suite viene
rieseguita nel job. Verificati i criteri congiunti, l'assenza di compensazione
tra errori, esclusione di durata/censura/parametri invalidi/sottopicchi negativi,
determinismo rispetto alla suddivisione in blocchi e gestione di blocchi vuoti.

Eseguito anche un controllo di esecuzione su 10000 righe reali lette da training.zip,
in due blocchi, con un target sintetico di test: questo non e un risultato di fit
e non ha coinvolto le righe heldout. Confermati i nomi e tipi delle colonne reali.
Calcolati SHA256 completi delle due copie scaricate e riportati in ARCHIVES.json.

Il codice di riferimento e gli import sono riutilizzati dalla v3 gia eseguita
correttamente sull'HPC. Il nuovo confronto a 200.1 s usa la funzione ufficiale
compute_summary_features, disabilitando solo output indipendenti non necessari.
I moduli HPC non sono installati localmente; l'intero job scientifico non e stato
eseguito sul PC. Il launcher verifica gli import prima di sottomettere il job.

Il pacchetto non usa l'inventario generale precedente e non e soggetto al vecchio
limite di 4 GiB per CSV. Non e necessario estrarre training.zip. I vecchi moduli
audit_training/collect_training sono presenti come dipendenze riutilizzate e per
i test: il solo driver previsto e check_original.py tramite avvia_originale.sh.
