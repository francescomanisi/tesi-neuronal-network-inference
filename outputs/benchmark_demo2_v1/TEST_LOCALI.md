# Verifiche locali del pacchetto

Data di preparazione: 18 settembre 2026.

Sono passati **24 test locali** su validazione delle feature, calcolo della distanza,
persistenza dei risultati, wrapper del simulatore e costruzione del report.
Il codice dei test e in `test_benchmark_demo2.py`; l'output e in `test_locali_output.txt`.

I casi controllati comprendono:

- feature positive e finite, ordine delle colonne, distanza nota;
- tabella vuota, schema errato, piu righe, valori non numerici, NaN e infinito;
- CV zero e altri valori che rendono non definito il ranking in log10;
- serializzazione JSON senza NaN/Infinity non standard e pickle a piena precisione;
- rifiuto dell'esecuzione completa fuori SLURM e di un secondo avvio nella stessa directory;
- simulatore che cattura un errore e restituisce dizionari vuoti;
- popolazione registrata senza spike, distinta da un ritorno vuoto del simulatore;
- arresto anticipato, eccezione non intercettata, formato inatteso del risultato;
- report senza modelli validi, senza falso 'migliore'; run parziale riconoscibile;
- esclusione degli early stop dalla classifica delle simulazioni complete;
- selezione del candidato migliore per distanza e non per ID;
- archivio leggero che esclude pickle e cache;
- rilevazione di una modifica a un file protetto dal manifest.

Verificati inoltre sintassi Python, opzione `--help`, sintassi dei due script Bash
con GNU bash 5.2.37 e integrita dello ZIP/manifest.

## Limite delle verifiche

Il runtime locale disponibile contiene NumPy e pandas, ma non AutoMIND, Brian 2,
PyTorch, SciPy e matplotlib. I test del wrapper sostituiscono il simulatore con
risposte controllate: non simulano una rete e non verificano il posterior reale.
La resa grafica con matplotlib e le API numeriche reali saranno verificate dal job
sull'HPC. Non e stato eseguito un test scientifico completo in questa sessione.

Il notebook e i sorgenti ufficiali sono stati letti per confrontare le API, i seed,
le impostazioni e il ranking. La revisione effettiva installata sull'HPC sara
registrata dal job; eventuali differenze rimangono una possibilita da diagnosticare.

Queste verifiche rendono il pacchetto pronto per il primo run controllato. Non
dimostrano che le simulazioni riprodurranno il riferimento o i dati UTSA.
