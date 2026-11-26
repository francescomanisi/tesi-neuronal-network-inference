# Analisi scientifica dei materiali forniti

## Esito della verifica delle versioni

Il primo allegato C e il primo documentation.pdf non contengono `-x`. La versione del Dropbox indicato successivamente contiene `-x lambda,knee` e `-q kappa`; il diff completo è stato letto prima di usarla. `examples/ringing_rare.txt` contiene i 37 valori a precisione completa, e `rare_16046_f6_best.json` i valori della ricerca. Il file C viene copiato senza cambiare le equazioni. Non si può attribuire la figura al solo modello pubblicato nel 2015: il PDF stesso dichiara necessaria l'estensione sovralineare per quel punto.

I materiali Dropbox includono inoltre un database e scansioni precedenti, ma non sono coppie nuove per la nostra SBI e non sono stati convertiti automaticamente in un training set: occorre verificare prior, seed, finestre, osservazioni e selezione prima di qualsiasi riuso. I numeri riportati dagli script altrui restano risultati riferiti, non nostre verifiche indipendenti.

## Equazioni e unità

Tutte le rate interne sono in kHz, tempi in ms. I rate latenti E/I seguono tau_a dnu_a/dt=-nu_a+Phi(mu_a,sigma_a²). Phi è la funzione di trasferimento stazionaria LIF per ingresso gaussiano bianco (integrale di Siegert/Ricciardi), non il modello AdEx. Il massimo latente è 1/tau_ref, cioè 500 Hz per 2 ms. L'output finito può superare temporaneamente 500 Hz perché è un conteggio Poisson/Ndt, non direttamente il rate latente.

I rate finiti sono k_a/(N_a dt), k_a~Poisson(N_a nu_a dt); filtrati con tau_syn, alimentano le correnti e il feedback. Le correnti hanno media proporzionale ai pesi J e varianza proporzionale a J²+sJ², con r e r² sulle vie eccitatorie. STD: dr/dt=(1-r)/tau_STD-u_STD*r*nu_E_filtrata. SFA: dc/dt=(-c+nu_E_finita)/tau_SFA, e -g_SFA*c nella corrente E. Il rumore è già endogeno alla simulazione: aggiungere un altro conteggio Poisson non è una conversione innocua.

L'estensione della figura applica f(e)=e+lambda*K*[log(1+exp(e/K-1))]² alla sola media del drive eccitatorio in entrambe le popolazioni, prima di sommare inibizione e SFA. La varianza non cambia. È un'estensione fenomenologica: non una corrente NMDA con dinamica, potenziale di inversione o blocco del magnesio. Inoltre f(0)=lambda*K*log(1+exp(-1))²>0 per lambda>0: la frase della documentazione «identity below the knee» va intesa come approssimazione, e non è esatta nemmeno a drive zero. Il codice fornito è mantenuto; questa osservazione entra tra i limiti e non viene corretta di nascosto.

L'opzione q controlla r_I=1-kappa*(1-r) sulle sinapsi E→I; kappa=1 ripristina il modello base. Facilitazione aggiunge quattro variabili di utilizzo U, con fattori u/U; è estensione assente dal paper. Tutte queste facilitazioni sono spente nel punto della figura.

## Parametri liberi, fissi e di esecuzione

Seed, durata e dt sono controlli di esecuzione, non meccanismi biologici da inferire. Dimensioni E/I impostano il rumore a connettività per neurone mantenuta fissa: il valore di default 16000/4000 differisce dal riferimento 160/40 del paper. N non è il numero di elettrodi. K_E/K_I=40/10 sono fissati.

Moltiplicatori w e singoli J non vanno liberati insieme senza affrontare ridondanza e identificabilità. Parametri di membrana, soglie, pesi di riferimento e varianze sono fissati nel primo esperimento. I prior delle configurazioni sono scelte esplorative esplicite, non range fisiologici dimostrati. Un posterior ristretto è sempre condizionato a questi valori fissi e alle ipotesi di osservazione.

## Differenze rispetto ad AutoMIND

Si possono riusare il principio SBI, i controlli del training e l'idea PPC. Non sono riutilizzabili automaticamente checkpoint, scaler, CSV, parametri AdEx o estrattore che richiede spike per neurone. Nessun raster è disponibile dal mean-field. V4.3 può aiutare ad annotare la registrazione sperimentale, ma il criterio di coinvolgimento simultaneo dei canali non può essere applicato onestamente alle sole due rate simulate.

La procedura iniziale usa un rilevatore di episodi del rate, identico sulle osservazioni simulate e PPC. Non certifica network synchrony. Per MEA serve una decisione esplicita sul modello di osservazione: numero di canali, campionamento, contributi E/I e guadagno. Confrontare la forma normalizzata è utile ma toglie informazione sull'ampiezza; confrontare rate per neurone e per canale come se fossero equivalenti non è giustificato.

## Validazione richiesta prima delle conclusioni

1. Conservazione dei conteggi nell'adattatore: stride nativo campiona un passo ogni k, non integra i passi mancanti. La figura originale usa stride 10 e quindi osservazioni diverse dall'aggregazione della nostra pipeline; non aspettarsi uguaglianza dei massimi campionati.
2. Euler: alpha_eff=alpha+(omega²-alpha²)dt/2+O(dt²). Il segno di alpha² nel PDF è errato; il rischio vicino a Hopf rimane. Il solo test dt<=tau non prova stabilità dell'intero sistema. La documentazione attribuisce Euler al paper, ma l'articolo specifica il passo, non l'integratore.
3. Verificare dt 0.1/0.05/0.025 ms, esatta vs interpolata, rumore vs deterministico, più seed e sensibilità a burn-in. Con rumore non confrontare le tracce punto a punto quando il dt cambia: cambiano la sequenza di estrazioni e le traiettorie.
4. Inferenza su osservazioni sintetiche indipendenti con theta noto: split per circuito, SBC, copertura, contrazione rispetto al prior, PPC e baseline prior. Una copertura buona senza informatività non basta. Non identificabilità non significa necessariamente rete neurale difettosa.
5. Il ringing del punto è circa 4 Hz, non gamma né ripples. I massimi e le frazioni spettrali sono descrittori dipendenti da smoothing, finestra, profilo e soglie; un picco medio allineato può derivare dalla selezione di fluttuazioni. Non proporre il profilo medio come unica prova di oscillazioni.

## Piano aggiornato dopo il Dropbox

Sono disponibili due esperimenti: paper4 (STD senza estensioni) e ringing4 (punto esteso, inferenza locale di w_exc, w_inh, tau_STD e g_SFA). Il secondo consente di verificare subito il regime interessante senza pretendere di stimare 17 variabili da poche migliaia di simulazioni. L'ampliamento dello spazio e un modello di osservazione MEA sono sviluppi da decidere sui risultati numerici e sintetici, non implementazioni da lanciare alla cieca.

Fonti primarie consultate: https://doi.org/10.1371/journal.pcbi.1004547 ; https://zuko.readthedocs.io/stable/api/zuko.flows.spline.html ; https://sbi.readthedocs.io/en/latest/how_to_guide/16_sbc.html . Materiali utente: PDF e sorgenti allegati/Dropbox.
