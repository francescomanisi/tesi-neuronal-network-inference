# Ibrido v4.2 / AutoMIND, versione sperimentale 1

Domanda: l'unione delle proposte recupera gli eventi persi sulle simulazioni senza
fondere gli eventi reali distinti? Un calo relativo dell'80% separa picchi e sottopicchi?
Questa prova non identifica automaticamente la verita biologica e non avvia training.

## Due ottanta per cento diversi

Trujillo, Gao et al. (2019), *Complex Oscillatory Waves Emerging from Cortical
Organoids Model Early Human Brain Network Development*, STAR Methods, p. e5,
"Network event analysis", richiedono attivita >80% del massimo della registrazione,
almeno 1 spike/s e almeno 1 s da altri eventi. Non richiedono un calo dell'80%.
Fonte primaria: https://www.axionbiosystems.com/sites/default/files/muotri_cellstemcell_2019.pdf
DOI: https://doi.org/10.1016/j.stem.2019.08.002

Nel codice AutoMIND vendorizzato il rapporto 0.8 entra nella soglia di prominenza
rispetto al massimo nella finestra definita da burst_max_window. Per ogni ingresso
si salvano i parametri effettivi. Il paper del 2019 e il codice non sono formulazioni
perfettamente identiche; la presenza di 80% non prova una definizione universale.

## Metodo nuovo, fissato prima dell'esecuzione

1. Eseguire v4.2 e AutoMIND ufficiale, senza cambiare le loro funzioni.
2. Ancorare le proposte v4.2 al rate con l'ancoraggio v2 gia verificato.
   Unire gli indici distinti ai picchi ufficiali. Ogni proposta richiede almeno
   due canali/unita attivi nell'intervallo +/-150 ms. Questo filtro minimo
   NON prova la sincronizzazione sopra un fondo tonico.
3. Mediare il rate in bin da 100 ms e applicare una Gaussiana con sigma 50 ms.
   Fondo locale = percentile 20 su finestra centrata di 60 s, bordi nearest.
4. Fra due proposte consecutive: B = min(fondi ai due picchi), P = min(altezze
   dei due picchi nell'inviluppo). Riarmare se l'inviluppo resta <= B+0.2*(P-B)
   per almeno 200 ms, esclusi i bin dei picchi. Se P<=B, non riarmare.
   Esempio B=10, P=110: servono almeno 200 ms sotto 30; non serve tornare a zero.
5. In assenza di riarmo unire le proposte, conservando il picco con prominenza
   ufficiale maggiore; parita risolta scegliendo il primo. I confronti sono fra
   proposte originali adiacenti, quindi il raggruppamento e transitivo.
6. Ripetere il solo raggruppamento con calo 60% e 90% come sensibilita dichiarata.
   Non scegliere automaticamente il risultato piu vicino alle annotazioni.
7. Calcolare le quattro feature con le formule ufficiali sugli indici selezionati.
   I supporti di raggruppamento e le larghezze al 95% della prominenza sono cose
   diverse. Epoche incomplete e feature non disponibili restano dichiarate.

Non si modifica la v4.2, non si impone un refrattario di 1.5 s, non si assume che
AutoMIND abbia sempre ragione. Il ramo ufficiale recupera proposte: cambiare solo
il raggruppamento degli eventi gia accettati dalla v4.2 non risolverebbe B293.
L'ibrido puo aggiungere falsi positivi: non eredita il limite delle surrogate v4.2.

## Ingressi e confronti

- Tutti i task nei 24 esempi del precedente audit, entrambe le viste native/MEA60;
  inclusi esplicitamente B293, S115, S239, B033. Selezione di sviluppo gia osservata.
- Otto registrazioni UTSA e sei i23252 intere; conteggi nelle 16 finestre U e 18 N.
  Annotazioni originali e regioni incerte rimangono nel report, senza promuoverle
  a ground truth indipendente. Conteggi per picco interno [inizio,fine), non per
  sovrapposizione del supporto: non confrontare direttamente vecchie colonne support.
- Riferimento sperimentale Demo 2, primi 250 s, input verificati tramite gli hash
  della provenance originale del job 145110.
- Due controlli artificiali di 120 s: canali Poisson tonici indipendenti; un solo
  canale con burst sopra altri quasi silenti. Sono diagnostiche, non validazione
  generale del tasso di falsi positivi.

Ogni metodo usa lo stesso rate entro un ingresso. Si conservano le precedenti
convenzioni di preprocessing: source_rates per simulazioni e Demo2; backend MK1
per reali. Le differenze sono registrate, non nascoste. Le simulazioni MEA60
raggruppano piu neuroni per canale, non sono una replica fisica della MEA.

Controlli: ricostruzione numerica delle funzioni ufficiali; riproduzione cache
ufficiale/v4.2 sulle simulazioni; checksum delle fonti congelate; test su valli
profonde/superficiali, fondo tonico, picchi asimmetrici, falsi riarmi e duplicati.
Sul PC mancano SciPy e Brian2: i test numerici completi sono obbligatori sull'HPC
prima di elaborare i dati. Un fallimento genera log e archivio, non risultati validi.

## Avvio

Caricare ibrido_v42_automind_v1.zip in /scratch1/fmanisi/automind_sara_test e usare:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n ibrido_v42_automind_v1.zip && bash ibrido_v42_automind_v1/avvia.sh
```

Richiesta: 8 CPU, 48 GB, limite 6 h, deadline interna 330 min, timeout per task
40 min. Questa e la risorsa massima, non una stima della durata. Input in sola
lettura, output in una directory nuova, niente risimulazione di circuiti.

Il comando stampa job ID e cartella. A fine job scaricare:
report_ibrido_v42_automind.tar.gz

Aprire FIGURE/APRI_QUI.html. REPORT.md confronta i conteggi; RESULTS.json contiene
feature, controlli, tutti i motivi di fusione e provenienza; WINDOW_COUNTS.json
conserva annotazioni e conteggi per finestra; FAILURES.json elenca errori/timeout.
In caso di interruzione brusca/OOM l'archivio non e garantito; i risultati per-task
gia scritti rimangono. Non usare il posterior originale con le nuove feature
prima di verificarne la compatibilita o riaddestrarlo coerentemente.
