# Esplorazione dei regimi Gigante

Screening predittivo del solo generatore C: nessun nuovo training, nessun uso del
posterior fuori dal prior su cui è stato addestrato. Lo scopo è cercare regimi
con frequenza, fondo relativo e durata più vicini alle due registrazioni già
usate nel pilota. I range sono scelte diagnostiche di progetto, non del professore
e non range fisiologici dimostrati.

L'engine, l'estensione ringing, N_E=16000/N_I=4000, le connessioni, il binning e
lo smoothing rimangono quelli del pilota. Si ampliano w_exc, w_inh, tau_STD,
g_SFA e si esplorano nu_ext, tau_SFA, u_STD, tau_E prima fissati. Nessuna
facilitazione. SETTINGS.json contiene valori assoluti, unità nel codice engine,
provenienza e score; SCREEN_PLAN.json contiene tutti i parametri e semi fissati
prima delle nuove simulazioni. Tempo interno ms, nu_ext kHz, rate in uscita Hz.

323 screening: tre controlli, 64 variazioni di un solo parametro, 128 Sobol 4D
e 128 Sobol 8D. Selezione di tre candidati per reale, unione più controlli,
quattro nuovi semi ciascuno (massimo 36). Controllo di dt su tre configurazioni
al massimo, tre semi per dt alternativo 0,025/0,1 ms (massimo 18). Budget 377 C.
I selezionati e le repliche sono congelati prima della conferma; nessuna riscelta
su semi favorevoli. Quattro semi confermano solo la variabilità del simulatore,
non generalizzazione sperimentale su altre colture o registrazioni.

Il punteggio primario usa numero di eventi, IBI, CV, durata, salita, decadimento
e rapporto fondo/altezza, con pesi e floor dichiarati nel protocollo. Non include
l'altezza assoluta né i massimi secondari; non è una percentuale di accuratezza.
Le altezze dei reali sono già normalizzate nel pilota con gain fissati, non adattati
ai candidati. Questa procedura non valida l'ampiezza biologica o il campionamento
MEA. Il rilevatore è quello di rate del training, non v4.3 e non certifica sincronia.
La diagnostica min_peak_hz=0 è separata e non determina il ranking.

## Esecuzione riproducibile

Servono Python con numpy/scipy/matplotlib e un compilatore C oppure ziglang,
già disponibili nell'ambiente Gigante. Non installare pacchetti dentro AutoMIND.

```bash
python -m unittest discover -s . -p test_exploration.py -v
python explore.py freeze --out /percorso/nuovo/run
python /percorso/nuovo/run/code/explore.py run --out /percorso/nuovo/run --workers 4
```

La compilazione avviene nella copia del run, senza modificare l'engine originale.
Per riprendere, ripetere soltanto il terzo comando: cache e hash sono controllati.
Il lock impedisce due esecuzioni contemporanee nello stesso run. Le eccezioni C
sono errori tecnici distinti, conservati e riportati; non vengono convertiti in
assenza di episodi. Un run con errori non è dichiarato complete.

Aprire APRI_QUI.html nella directory del run. Contiene mappe di tutti i regimi,
variazioni individuali, tabelle e tutte le quattro repliche di ogni candidato
selezionato e dei controlli. SCREEN_ALL.csv conserva anche tonici, assenze di
feature e diagnostica del rilevatore. NUMERICAL.json conserva il controllo dt:
tre semi non costituiscono una certificazione di convergenza.

La ricerca è esplorativa, non esaustiva. Il confronto con dati reali già usati
nella selezione non produce un test biologico indipendente. Prima di costruire
un nuovo posterior servono un prior esplicito, una nuova validazione sintetica
e una decisione sul modello osservativo MEA.

Riferimenti: https://doi.org/10.1371/journal.pcbi.1004547 ;
https://arxiv.org/abs/1804.06788 . Le estensioni ringing/SFA/sovralineare sono
quelle della versione fornita dall'utente; non sono tutte attribuibili al paper 2015.
