# Compatibilita v4 / AutoMIND, pilota v1

Un job di rianalisi: 12 simulazioni salvate, due osservazioni ciascuna.
Nessuna nuova simulazione, inferenza o correlazione dei parametri in questo stadio.

Selezione deterministica stratificata per run, senza leggere risultati o feature.
Ricerca solo in nsf_ricostruzione, round_mirato, verifica_multiseed,
round_locale_0018 e posterior_4plus3 sotto automind_sara_test.
Ogni simulation_raw.pickle deve essere il tuple (params, spikes, altro) e durare
200.1 s senza early stop. Gli input sono in sola lettura; hash salvati.

1. Native: popolazioni e rate delle opzioni ufficiali del riferimento Demo 2.
2. 60_exc_neurons: 60 neuroni eccitatori casuali senza sostituzione, seme fisso.
   E una misura diagnostica, NON un osservatore MEA multiunita validato.

Entro ciascuna osservazione confrontiamo AutoMIND, v4 operativo (larghezze
a meta prominenza dell'inviluppo), v4 ibrido (selezione v4 e misura larghezza
e offset sulla traccia ufficiale al rel_height delle opzioni). Il ponte ibrido
aggancia al massimo di rate piu vicino entro 0.3 s; agganci assenti e duplicati
sono riportati. NON si assume che le feature siano equivalenti.
CV con SD di popolazione ddof=0 come AutoMIND; zero/non finito non inventato.

Il job produce PNG/SVG per ogni osservazione, scatter delle 4 feature, CSV,
JSON per eventi/scarti e rapporto completo o parziale. I fallimenti restano visibili.
6h e limite Slurm, NON tempo stimato. Worker in sequenza, 15 min per simulazione.
Deadline morbida 5h. 2 CPU, 24GB. SIGKILL/OOM possono impedire il tar finale.

Le funzioni numeriche ufficiali sono copie integrali dei sorgenti del checkout
AutoMIND documentato 43dceb5c4ca8cdada7a6d9014ebdf7697a599c53.
Un test HPC confronta rate, picchi e 4 feature contro compute_summary_features
originale su spike sintetici, senza simulazione. Manifest include le copie congelate.
I test che richiedono scipy/brian2 non sono eseguibili sul runtime locale ridotto.

Fonti: https://github.com/mackelab/automind
https://github.com/mackelab/automind/blob/main/notebooks/demo-2_automind_inference_from_spikes.ipynb

Questo pilota non certifica compatibilita generale con il posterior: non copre
il milione di simulazioni, il supporto dei target UTSA o errori biologici di misura.
Servira decidere se continuare con una verifica piu ampia o ricalcolo del training.
