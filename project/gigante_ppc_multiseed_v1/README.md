# Gigante SBI: controllo multipunto e multiseed

Questo pacchetto riusa il posterior già addestrato sul run da 1.024 circuiti. Non allena una rete, non modifica il C, il rilevatore, il prior o lo scaler. È una verifica sintetica: non contiene dati biologici di Sara/iPSC.

## Domanda scientifica

Quando una nuova simulazione differisce dal bersaglio, quanto dipende dal rumore del simulatore a parametri fissati? Quanto dalla dispersione dei parametri ricavati dal posterior? Il controllo usa tre gruppi:

* **Parametri veri (oracle):** conosciamo il circuito che ha generato il bersaglio; cambiamo solo il seme.
* **Posterior:** estraiamo più circuiti dal posterior condizionato sul bersaglio e ripetiamo ciascuno con più semi.
* **Prior:** estraiamo circuiti senza usare il bersaglio, con le stesse ripetizioni, per capire se l'inferenza aggiunge informazione.

Il controllo dei parametri veri non garantisce che ogni replica abbia stessi eventi e CV: misura precisamente questa variabilità. Non significa che il posterior debba ricostruire gli istanti esatti dei burst.

## Budget fissato prima dei risultati

Primi **16 ID del test**, senza scelta per somiglianza o presenza di burst, più il punto motivante a parametri esatti, riportato separatamente. Per ciascuno:

* una osservazione riprodotta dal seme originale;
* **16** nuovi semi ai parametri veri;
* **8 circuiti posterior × 4 semi**;
* **8 circuiti prior × 4 semi**.

Totale **1.377 simulazioni**: 17 osservazioni + 1.360 repliche. Calibrazione marginale su tutti i **148 test** con 512 campioni del posterior per caso; questa parte non aggiunge simulazioni C. Nessun circuito viene aggiunto al training.

Le configurazioni restano quelle del run: modello esteso con SFA e drive sovralineare -x, prior locale 4D, miscela osservata 0.8 E + 0.2 I, bin2ms, smoothing10ms, burn20s, osservazione200s. Estrattore operativo originale, non v4.3 o HMM. Non è un audit numerico multipunto né una validazione MEA.

## HPC: avvio sul run esistente

Caricare lo ZIP nella cartella `/scratch1/fmanisi/automind_sara_test`, poi:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n gigante_ppc_multiseed_v1.zip
bash gigante_ppc_multiseed_v1/avvia_controllo.sh /scratch1/fmanisi/automind_sara_test/gigante_sbi_v1/runs/20261022T111022Z_ringing4_n1024
```

Usa la `.venv` esistente in `gigante_sbi_v1`: non installa pacchetti. Se l'ambiente è altrove, prima impostare:

```bash
export GIGANTE_PYTHON=/percorso/assoluto/della/.venv/bin/python
```

Il comando crea un run separato in `gigante_ppc_multiseed_v1/runs/`, congela codice, pesi, dataset e opzioni **prima** di `sbatch`. Non scrive nel run originale. Richiede8CPU,16GB, limite4ore; il limite non è una previsione di durata. Non inviare anche il training: non serve per questo controllo.

A fine job scaricare `report_gigante_ppc_multiseed.tar.gz` dal percorso stampato. L'archivio viene creato anche se il job fallisce: leggere `STATUS.txt`, `failure.json` e log. `stderr` può contenere test riusciti, non necessariamente errori.

## Ripresa

```bash
export GIGANTE_PYTHON=/scratch1/fmanisi/automind_sara_test/gigante_sbi_v1/.venv/bin/python
bash gigante_ppc_multiseed_v1/riprendi_controllo.sh /percorso/assoluto/del/run_di_controllo
```

Riuso delle righe complete con la stessa identità di dati, codice, opzioni, parametri e semi. Un lock del sistema operativo impedisce doppie esecuzioni sullo stesso run e si libera in caso di arresto. Le figure vengono rigenerate; codice o input modificati richiedono un nuovo run. Una simulazione fallita non viene classificata come silenzio.

## Output da leggere

* `APRI_QUI.html`: confronto fra bersagli e collegamenti a tutti i casi.
* `targets/*/APRI_QUI.html`: distribuzioni, tutte le prime estrazioni posterior in ordine, tracce complete delle prime repliche, dettaglio dei semi e CV disponibili.
* `replications.csv`: ogni circuito e seme, quattro parametri e18caratteristiche, inclusi gli indicatori `has_ibi/has_cv/has_shape`.
* `plan.json`: elenco delle osservazioni e di tutte le repliche pianificate, parametri e semi congelati prima delle nuove simulazioni.
* `summary.json`, `calibration.json`, `experiment_manifest.json`, `progress.json`: risultati quantitativi, stato e tempi.
* `rows/*.json`: risultati atomici per la ripresa.

Tutte le repliche mantengono le statistiche; per limitare il report vengono conservate le tracce complete delle osservazioni e delle prime due repliche/circuiti per gruppo. Per gli altri episodi è salvato uno zoom della forma a risoluzione originale. Non si selezionano i migliori risultati. Le forme rappresentano l'episodio centrale per durata: con un numero pari si usa quello centrale superiore. Non si deformano asse temporale né ampiezza.

## Come interpretare i numeri

La distanza è RMS delle18statistiche trasformate `log1p`, con scaler salvato nel training. Non è una percentuale di accuratezza né una distanza specifica della forma. I conteggi restano validi anche senza burst; IBI, CV e morfologia mancanti sono presentati come **non disponibili**, non come zero. Il CV di un ritmo regolare può invece essere davvero zero.

La varianza entro circuito misura la dispersione fra semi. La dispersione dei parametri viene stimata esplorativamente dalla varianza fra medie dei circuiti, meno la varianza entro/R; componenti negative sono mantenute come stime non risolte. Per CV/forma si usano solo gruppi interamente disponibili: è un'analisi condizionale, non del posterior completo. Otto circuiti e quattro semi restano un campione piccolo.

L'aggregato usa solo i16test; il punto motivante è separato. Il bootstrap è fra bersagli, non fra semi trattati come circuiti indipendenti. Un miglioramento non identifica automaticamente tutti i parametri e non dimostra ancora compatibilità con MEA.

## Esecuzione locale e controlli

Richiede lo stesso runtime scientifico del training e un compilatore C. Nessuna dipendenza nuova. Per una prova breve reale: congelare con `--targets 2 --draws 2 --repeats 2 --oracle 4 --calibration-cases 8 --calibration-draws 64`, poi eseguire il codice congelato. Per il protocollo completo omettere questi override:

```bash
python freeze.py --source-run /run/originale/completo --out /cartella/di/questo/pacchetto/runs/controllo_locale
python runs/controllo_locale/code/experiment.py --inputs runs/controllo_locale/inputs --out runs/controllo_locale --workers 4
```

Verifica:

```bash
python verify_package.py
python -m unittest discover -s tests -v
```

L'engine in `engine/` è una copia byte per byte dei30file verificati del programma precedente. La compilazione avviene nella sua cartella `bin`, non nell'ambiente AutoMIND o nel run precedente.
