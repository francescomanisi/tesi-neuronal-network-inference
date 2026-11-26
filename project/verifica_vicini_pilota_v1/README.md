# Verifica mirata dei due circuiti vicini al dato reale

Il pilota ha prodotto due esempi di training piu vicini ai dati CGP e Bic dei
campioni del posterior. Questo controllo chiede se tali esempi sono riproducibili.
Non avvia alcun addestramento o campionamento dal posterior.

## Cosa esegue

1. Legge il run scientifico originale `20261017T005543Z_US3Wht`.
2. Recupera CGP `riga_0199961` dal suo raw nuovo e Bic `riga_0925196` dal raw
   originale B indicato nell'identita del task. Non sceglie una cartella latest.
3. Verifica hash, theta fisica e semi sullo staging NSF originale. Rimisura i due
   raw con copie identiche del worker, detector v4.2 e backend MK1 del pilota.
4. Richiede le stesse ancore (39 e 71) e le stesse quattro statistiche entro
   rtol1e-8 / atol1e-10. Se un controllo fallisce, le repliche non partono.
5. Simula tre nuove coppie di semi per ciascuno dei due circuiti: sei simulazioni
   di200.1s, al massimo tre in parallelo. I28parametri restano invariati.
6. Confronta ogni esito con il target reale e riporta mediana e range tra semi,
   conteggi, frequenza, IBI, CV, larghezza e offset. Mantiene tutti gli otto task.

Semi `random_seed,batch_seed`: `202610171,202610271`; `202610172,202610272`;
`202610173,202610273`, fissati nel protocollo prima dell'esecuzione, condivisi
fra i due circuiti. Restano fissi i semi del detector, delle misure e della vista
proxy a60canali. Le finestre reali sono quelle originali800.4--1000.5s.

I nomi CGP/Bic restano etichette provvisorie; nessun confronto con baseline
viene aggiunto. I due circuiti sono scelti a posteriori: tre repliche non stimano
intervalli di confidenza biologici, non validano l'accuratezza dei singoli burst
e non permettono di attribuire parametri ai farmaci. La distanza riportata e
euclidea delle quattro differenze log10 divise per le deviazioni del training
originario; serve a descrivere la vicinanza, senza nuova soglia di successo.

## Avvio HPC

Caricare lo ZIP in `/scratch1/fmanisi/automind_sara_test`, poi da quella cartella:

```bash
unzip -n verifica_vicini_pilota_v1.zip -d verifica_vicini_pilota_v1 && bash verifica_vicini_pilota_v1/avvia_verifica_vicini.sh
```

Il launcher crea una nuova cartella sotto `verifica_vicini_pilota/`, copia il
codice e invia un solo job `vicini_v42`, partizioneulow,3CPU,24GB, limite4h.
Non modifica i run precedenti. Le verifiche scientifiche girano sul nodoSlurm.
Non sono richiesti nuovi pacchetti o installazioni nell'ambiente AutoMIND.
Il limite di4h non e una stima: il circuito CGP originale richiese circa4minuti;
questo controllo e atteso in circa20--60minuti, esclusa coda, con variabilita dovuta
a compilazione e dinamica delle nuove repliche. Il timeout e1h per task.

## Cosa restituire

Scaricare il percorso stampato dal launcher:
`.../verifica_vicini_pilota/<run>/report_verifica_vicini_pilota.tar.gz`.
Contiene `APRI_QUI.html`, `RAPPORTO.md`, `RISULTATI.csv`, `summary.json`,
`original_reproduction.json`, metadati e log di tutti i task, tracce NPZ, figure
e snapshot del codice. I pickle raw grandi restano sulloHPC, con hash e percorsi
registrati nel report. Non cancellare ancora i run originali.

La dicitura storica del worker congelato "run B originale" non identifica la
provenienza di CGP: usare `raw_provenance.json` e `protocol_resolved.json`.

## Controlli e limiti tecnici

Il pacchetto verifica SHA256 e terminatoriLF prima della sottomissione e sul nodo.
Lock atomico per run, gruppi di processi, timeout, stop suUSR1/TERM, scadenza
software e archivio anche su errore ordinario o arresto cooperativo. Un secondo
coordinatore sul medesimo run esce75 senza toccarlo. Nessun riavvio automatico.
Un kill9, un guasto del nodo o lo spazio disco esaurito possono impedire la
finalizzazione; i file gia scritti restano sulloHPC. Per una ripresa si analizza
prima il report, senza rilanciare indiscriminatamente.

I test locali usano fixture e simulatore sostituito, comprendono Quantity,
mutazioni native, identita, gate, timeout e archivio. Non sono simulazioni
scientifiche. La rianalisi originale e la verifica del sorgente installato
avvengono sulloHPC prima delle sei nuove simulazioni.
