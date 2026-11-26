# Revisione finale Astra — 25 settembre 2026

Implementazione Flash e un ciclo di correzioni, seguiti da integrazione Astra.
Accettato per PRIMA ESECUZIONE SPERIMENTALE HPC, non runtime scientifico verificato.

Correzioni integrate da Astra: adapter sbi0.22 con singola chiamata train e hook
get_dataloaders per split di gruppo dichiarati; standardizzatori interni costruiti
sui soli train_indices, best validation weights ripristinati. Eliminati blocchi
resume incompatibili col contatore cumulativo e con force_first_round_loss.
Corrette distanze nearest-neighbour leave-one-out (esclusa tutta la diagonale),
coppie theta/x nel selftest, durata effettiva e ritorno scalare di fill_params_dict
nel PPC, esclusione early stop e conteggi dei fallimenti morfologici.

Fonti API esaminate:
https://raw.githubusercontent.com/sbi-dev/sbi/v0.22.0/sbi/inference/base.py
https://raw.githubusercontent.com/sbi-dev/sbi/v0.22.0/sbi/inference/snpe/snpe_base.py
Copie AutoMIND gia congelate nel benchmark locale (FROZEN_SOURCES.json).

Verifica finale locale: 48 test, 46 passati e 2 skip sbi/torch; exit 0.
Il selftest nel job copre training sintetico28D, posterior4D/6D, salvataggio,
ricaricamento, score e CSV. Non e stato eseguito localmente.
PPC e ricomputo target richiedono AutoMIND HPC: implementati, non eseguiti.
La sintassi shell non e stata verificata da bash, assente in questo ambiente.
Nessun input originale modificato, nessun accesso o job HPC avviato.

Limiti: singolo seed di addestramento per variante e singolo seed per candidato
PPC, descrittori morfologici aggregati, configurazioni training non certificate,
selezione QC esplicita, performance e memoria HPC non misurate. Il confronto resta
esplorativo; un risultato negativo non prova impossibilita del modello.
