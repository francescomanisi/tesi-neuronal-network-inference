# Protocollo e scelte del benchmark

## Evidenze gia disponibili

Il riferimento `LFP_Sp_161223.mat`, 64 serie, 250 s, 12500 Hz, 349705 spike,
ha riprodotto sull'HPC le quattro feature e il vettore standardizzato del notebook.
Le tolleranze assolute del confronto con i numeri arrotondati sono 1e-4 e 2e-4.
Questo risultato riguarda il percorso fino all'ingresso del posterior.

Sul CGP il passaggio TXT→NPZ conserva 173369 spike; la durata reale e 1800 s.
Correggere il vecchio valore 2700 s non ha cambiato le quattro feature nel controllo
eseguito. La soglia originale ha rilevato cinque picchi iniziali. Questi fatti
non validano l'estrazione grezzo→spike o l'applicabilita del posterior a UTSA.

## Fonte consultata per questa preparazione

Notebook ufficiale, revisione fissata:
https://github.com/mackelab/automind/blob/43dceb5c4ca8cdada7a6d9014ebdf7697a599c53/notebooks/demo-2_automind_inference_from_spikes.ipynb

Sono state lette le celle sorgente attraverso il browser. La revisione e del
repository di riferimento, non e ancora il commit verificato dell'installazione HPC.
Il job acquisisce quest'ultimo e il sorgente realmente importato.

Consultati alla stessa revisione anche:

- `automind/sim/runners.py`: gestione di early stop e di eccezioni del simulatore.
- `automind/sim/b2_models.py`: impostazione dei seed NumPy e Brian per candidato.
- `automind/sim/b2_interface.py`: configurazione della cache Cython.
- `automind/utils/data_utils.py`: caricamento dei file, aggiunta delle unita e raccolta degli spike.
- `automind/utils/analysis_utils.py`: analisi del target e delle simulazioni.

## Passaggi mantenuti dal notebook

| Passaggio | Protocollo |
|---|---|
| Caricamento | Posterior, parametri analisi e CSV espliciti, prefisso 5065886 |
| Target | convert_spike_array_to_dict e compute_spike_burst_features |
| Preprocessing | preproc_dataframe con drop_nans=False, replace_infs=True; poi x_standardizing_func |
| Campionamento | seed 20241121; 20 candidati; oversample_factor=200; MAP e media disattivati |
| Argomenti | posterior=posterior, prior=posterior, come nella cella 16 |
| RNG dopo inferenza | Chiamata prior.sample per i limiti e grafico dei parametri, poi scelta dei seed |
| Seed simulazioni | 20 valori senza rimpiazzo da range(2000), ordinati |
| Parametri simulati | analysis_window=[0.1,None], fill_params_dict con posterior.as_dict |
| Durata e meccanismi | Valori caricati dal dizionario, senza override scientifici |
| Simulatore | runners.run_simulator |
| Feature simulate | compute_summary_features, in ordine di ID candidato |
| Distanza principale | sum(abs(log10(feature_simulate)-target_trasformato)) |

L'ordine delle feature e fisso: intervallo medio, CV dell'intervallo, larghezza
media, tempo medio di offset. Il job controlla l'identita di questo contratto.

La riga `analysis_window=[0.1,None]` e presente anche nella cella 20 ufficiale:
non e da attribuire automaticamente a un errore dello script storico dell'utente.
Il notebook usa `prior=posterior` per ricavare i limiti: anche questa scelta e ufficiale.

L'oversampling seleziona candidati in regioni ad alta densita stimata. I 20 risultati
non vanno trattati come campioni posteriori indipendenti non selezionati per stimare
intervalli di incertezza. Nel notebook gli autori riportano sette modelli su venti
con burst in quell'esecuzione e descrivono una resa qualitativa parziale; non e
richiesta l'identita numerica dei candidati tra versioni/hardware diversi.

## Adattamenti dichiarati

1. Esecuzione non interattiva, directory nuova per run, copie del codice e log per candidato.
2. Copia esplicita nel tensore PyTorch float32 per eliminare l'alias ad array non scrivibili.
3. Seed fissato anche per l'analisi iniziale del target, come nel controllo gia riuscito;
   il seed e reimpostato prima del campionamento come nel notebook.
4. Conversione dei soli parametri numerici a float64 con errore esplicito per dati non validi,
   conservando il ritorno originale della funzione di campionamento nel pickle.
5. Processi spawn con al massimo le CPU assegnate, cache Brian per candidato e thread
   delle librerie numeriche limitati a uno. I modelli ufficiali inizializzano da soli
   NumPy e Brian usando il seed del candidato; start_scope evita residui fra task.
6. Ogni ritorno del simulatore e salvato su disco. La versione consultata intercetta
   eccezioni e puo ritornare `(params, {}, {})`: il wrapper rileva questo caso.
7. Analisi in ordine di candidato. Stato RNG NumPy conservato prima del Pool e ripristinato
   prima delle analisi; diagnostiche e grafici aggiuntivi conservano e ripristinano RNG.
8. Feature non positive/non finite non ricevono un rango valido. Il ranking dei valori
   finiti conserva la formula della demo; una seconda lista esclude gli early stop.
9. Grafici per tutti i candidati analizzabili, con scale y dei rate condivise e zona
   non simulata evidenziata quando il run si ferma prima di 200 s. Il sottocampionamento
   dei raster resta quello della demo ed e indicato nella figura.
10. Le distanze L1/L2 standardizzate sono diagnostiche, non sostituiscono la metrica
    originale. Nessuna delle distanze produce automaticamente un giudizio di buon fit.

## Durata di analisi e durata effettiva

Nel sorgente ufficiale consultato `compute_summary_features` usa 200.1 s se nel
dizionario degli spike non e presente `t_end`. `collect_spikes` non inserisce quel
campo. Questo e rilevante soprattutto per gli early stop: un tratto privo di eventi
nell'analisi puo corrispondere a tempo non simulato. Il benchmark mantiene la chiamata
ufficiale per rendere la replica confrontabile, registra durata richiesta, durata
restituita e asse temporale del rate, ed esclude gli early stop dalla lista delle
simulazioni complete valutabili. Non aggiunge silenziosamente `t_end` alle simulazioni.

L'assenza di burst, una tabella senza statistiche e un errore di simulazione hanno
significati diversi. Con troppo pochi eventi il CV puo essere nullo o non finito;
una distanza in log10 non e definita e il caso viene documentato.

## Accessi verificati in questa sessione

- File Windows del prompt e della cartella allegata: leggibili. La cartella estratta
  contiene un livello aggiuntivo `handoff_automind/handoff_automind/`.
- Python locale di lavoro: NumPy e pandas disponibili; AutoMIND, Brian 2, PyTorch,
  SciPy e matplotlib non disponibili in quel runtime.
- Browser: sorgenti pubblici GitHub consultabili.
- OpenSSH presente, ma il tentativo non interattivo con controllo rigoroso della
  chiave host verso Aries e fallito prima dell'autenticazione con
  `connect to host aries.hpc.unimo.it port 22: Permission denied`.
- Anche il download HTTPS dal terminale e stato bloccato a livello socket.
  L'accesso di rete era stato autorizzato nello strumento, ma il comando ha continuato
  a fallire; i sorgenti sono stati letti dal browser disponibile.

Questi errori non dimostrano che le credenziali utente siano sbagliate. Non e stato
possibile eseguire comandi HPC da questa sessione. Il trasferimento tramite la
connessione MobaXterm dell'utente e quindi il prossimo passaggio operativo.

## Domande che l'esperimento deve risolvere

| Ipotesi | Evidenza attuale | Verifica discriminante |
|---|---|---|
| Errore nell'analisi del riferimento | Le quattro feature coincidono | Controllo di ingresso nel job; sorgente e ambiente archiviati |
| Problema di campionamento/passaggio parametri | Non ancora verificato | Campioni originali, parametri con unita, seed e input al simulatore salvati |
| Errori del simulatore scambiati per cattivi fit | Possibili ritorni vuoti senza eccezione esterna | Log e stato di ciascun candidato |
| Resa parziale prevista dalla demo | Documentata qualitativamente dagli autori | Distribuzione degli esiti di tutti i 20 candidati |
| Problema specifico del preprocessing UTSA | Grezzo→spike non verificato | Audit SpiQ successivo; non risolto da questo benchmark |
| Trasferimento del posterior non adeguato al CGP | Rilevazione molto selettiva e ampiezze variabili | Dopo benchmark: baseline abbinata, controllo eventi e dominio delle feature |

Il primo risultato da discutere dopo il run sara un confronto delle quattro feature
e degli esiti, non una valutazione estetica dei soli dieci grafici migliori.
