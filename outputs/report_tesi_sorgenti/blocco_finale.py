
# ------------------------------------------------------------------ 5.7 pilota 4+3
h2("5.7 Pilota: posterior a 4 feature contro 4 + 3 feature di forma")
p("Per verificare se dare al posterior feature morfologiche esplicite bastasse a migliorare la "
  "forma, è stato addestrato un pilota (job 144388) con due bracci: x4, condizionato sulle quattro "
  "statistiche temporali, e x7, condizionato sulle stesse più tre feature di forma (salita 10–90%, "
  "decadimento 90–10%, frazione di area tardiva). Le feature di forma si possono calcolare solo "
  "dove le tracce sono state salvate: il dataset è quindi formato dalle righe del training "
  "risimulate nel round mirato, <b>945 righe</b> accettate. Poiché quelle righe erano state "
  "scelte con probabilità diverse (sovra-campionando quelle con sottopicchi), sono pesate per "
  "l'inverso della probabilità di inclusione: l'informazione effettiva equivale a circa "
  "<b>178 righe</b> (ESS) per il training. Per ciascun braccio: tre semi di addestramento, otto "
  "circuiti per modello, due semi di simulazione per circuito (48 simulazioni).")
table([["Grandezza", "Riferimento", "x4", "x7"],
       ["simulazioni analizzate", "—", "28/48", "30/48"],
       ["tempi compatibili (T &lt; 1)", "—", "0", "0"],
       ["errore temporale T (mediana)", "—", "4,2", "4,6"],
       ["decadimento 90–10", "0,78 s", "0,03 s", "0,06 s"],
       ["frazione di area tardiva", "0,44", "0,37", "0,00"],
       ["rapporto medio/picco", "0,48", "0,98", "0,95"],
       ["sottopicchi", "1,86", "0", "0"],
       ["CV dell'intervallo", "0,20", "0,014", "0,010"],
       ["RMSE del profilo", "—", "0,33", "0,32"]],
      "Pilota 4 contro 4+3 (fonte: <i>ppc_summary.json</i>, job 144388).",
      widths=[5.6, 3, 3, 3])
fig(T / "p4p3_out" / "20261005T172313Z_jYQWdu" / "figure" / "confronto_profili.png",
    "Pilota 4 contro 4+3: profilo normalizzato mediano delle simulazioni che passano il controllo "
    "di qualità (blu) contro il riferimento (nero). Entrambi i bracci producono plateau o blocchi; "
    "chiedere esplicitamente un decadimento lento non lo produce.", max_h_cm=7)
fig(T / "p4p3_out" / "20261005T172313Z_jYQWdu" / "figure" / "supporto_target.png",
    "Distribuzione (pesata) delle sette feature nel dataset del pilota, con il valore del "
    "riferimento (linea nera). Il decadimento del riferimento (0,78 s) e il suo CV (0,20) stanno "
    "nella coda estrema dei dati: il posterior deve estrapolare dove non ha quasi esempi.",
    max_h_cm=10)
p("<b>Lettura.</b> Le feature di forma aggiunte non cambiano la forma simulata: il braccio x7 "
  "produce decadimenti di 0,06 s quando gli si chiede 0,78 s, e i burst restano plateau (rapporto "
  "medio/picco 0,95, zero sottopicchi). Il motivo è visibile nella seconda figura: il valore "
  "richiesto è quasi assente dai dati di addestramento, e un posterior può restituire solo "
  "parametri che nei dati producono valori simili. In entrambi i bracci, inoltre, i tempi sono "
  "molto peggiori di quelli ottenuti con il posterior ufficiale; il paragrafo 6.3 spiega perché.")

# ------------------------------------------------------------------ 5.8 adattamento
h2("5.8 Verifica dell'adattamento: dose-risposta attorno a 0018")
p("Il round locale suggeriva una sola direzione favorevole a forma e tempi insieme: un aumento "
  "dell'adattamento <i>b</i>. La verifica (job 144488) l'ha provata con passi grandi e "
  "dichiarati prima del run, su 7 semi appaiati per configurazione: <i>b</i> +5, +10, +20, +40 e "
  "+60% della larghezza del prior; <i>tau_w</i> +10 e +25%; due combinazioni <i>b</i> + "
  "<i>tau_w</i>; <i>v_reset</i> e <i>Ipop.Q_gi</i> +10 e +20%; infine <i>a</i> a 12,5 e 15 nS, cioè "
  "<b>oltre il limite del prior</b> (in 0018 <i>a</i> vale già 10, il massimo). In tutto 112 "
  "simulazioni, più una replica su 7 semi nuovi delle due configurazioni selezionate per forma e "
  "del centro (21 simulazioni). Il centro, simulato con gli stessi semi della validazione del "
  "round locale, ha dato valori identici seme per seme: la pipeline è deterministica.")
table([["Configurazione", "T", "S", "Duty", "Decad.", "Intervallo", "Riverb."],
       ["centro 0018", "2,49", "2,62", "0,146", "0,93 s", "21,7 s", "2"],
       ["b +5% / +10%", "2,50 / 2,76", "2,61 / 2,35", "0,131 / 0,122", "0,56 / 0,93", "~19", "1"],
       ["b +20%", "3,94", "2,41", "0,100", "0,68", "21,0", "1"],
       ["b +40%", "4,66", "3,50", "0,079", "0,40", "18,9", "0"],
       ["b +60%", "6,22", "3,78", "0,064", "0,32", "21,4", "0"],
       ["tau_w +10% / +25%", "2,97 / 1,70", "2,41 / 3,11", "0,126 / 0,099", "0,79 / 1,22",
        "23,6 / 29,3", "1 / 2"],
       ["b + tau_w (2 comb.)", "4,5–4,8", "3,2–3,6", "0,05–0,09", "0,4–0,5", "~29", "0"],
       ["a 12,5 / 15 (fuori prior)", "2,70 / 3,59", "2,41 / 2,56", "0,15", "0,96 / 0,90",
        "20–25", "1–2"],
       ["v_reset +10% / +20%", "2,24 / 2,84", "3,12 / 3,04", "0,15", "0,73 / 1,08", "20–22",
        "0–2"],
       ["Ipop.Q_gi +20%", "2,10", "5,34", "0,036", "0,04", "40,6", "1"],
       ["riferimento", "—", "—", "0,068", "0,78 s", "25,4 s", "3"]],
      "Verifica dell'adattamento: mediane sui 7 semi della fase A (fonte: "
      "<i>per_task_screening.csv</i>, job 144488). Nessuna simulazione su 133 è compatibile nei "
      "tempi o vicina nella forma.", widths=[4.1, 1.9, 1.9, 2.1, 1.9, 2.1, 1.4])
fig(FIG / "R5_dose_risposta.png",
    "<i>Sintesi</i> (da <i>per_task_screening.csv</i>). Curve dose-risposta per famiglia di "
    "parametri: mediana sui 7 semi e banda interquartile. Aumentare <i>b</i> porta il fondo al "
    "valore del riferimento (terzo pannello) ma accorcia il decadimento e peggiora forma e tempi; "
    "<i>tau_w</i> migliora i tempi ma allunga troppo il burst; <i>a</i> oltre il prior non sposta "
    "quasi nulla.")
p("<b>Lettura.</b> L'adattamento è una manopola che <b>sposta</b> il problema invece di "
  "risolverlo: aumentando <i>b</i> la rete torna silenziosa tra i burst (duty 0,064 contro 0,068 "
  "del riferimento) ma i burst diventano brevi e piatti, perdono le riverberazioni e i tempi "
  "peggiorano. L'indizio del round locale (<i>b</i> +2,5% migliore su tre semi) non si conferma: "
  "con 7 semi <i>b</i> +5% è identico al centro. Allargare il prior su <i>a</i> non aiuta. Nessuna "
  "direzione provata, comprese combinazioni e valori fuori dal prior, si avvicina alla regione in "
  "cui tempi, forma e fondo sono insieme compatibili.")

# ------------------------------------------------------------------ 5.9 tensione
h2("5.9 Tempi e forma su tutte le simulazioni salvate")
p("Per valutare in modo indipendente dalla soglia se tempi e forma si possono ottenere "
  "separatamente ma non insieme, sono state riunite tutte le simulazioni con tracce salvate e "
  "valutabili su entrambi gli assi: 1.771 (round mirato 1.445, multi-seme 30, round locale 175, "
  "adattamento 121; il replay del centro non è contato due volte). Per il round mirato l'errore "
  "temporale T è stato ricalcolato con la formula congelata del contratto, verificata contro i "
  "valori salvati negli altri run (258 simulazioni, differenza massima 1e-15).")
fig(FIG / "R4_tensione_tempi_forma.png",
    "<i>Sintesi.</i> Sinistra: frazione di simulazioni con T sotto soglia, con S sotto soglia e con "
    "entrambi, al variare di una soglia comune; la linea tratteggiata è la frazione attesa per "
    "entrambi se T e S fossero indipendenti. Destra: tutte le simulazioni nel piano forma/tempi. "
    "Il campione non è un campione del prior: le frequenze sono descrittive.")
table([["Soglia", "solo tempi", "solo forma", "entrambi", "attesi se indipendenti"],
       ["1,0", "0,3% (5)", "0", "0", "0"],
       ["1,5", "2,6%", "0,2%", "0", "0,005%"],
       ["2,0", "7,5%", "1,5%", "0", "0,11%"],
       ["2,5", "11,6%", "9,1%", "2,6%", "1,1%"],
       ["3,0", "16,5%", "18,9%", "7,2%", "3,1%"]],
      "Frazione di simulazioni che soddisfano tempi, forma o entrambi (n = 1.771).",
      widths=[2.2, 3, 3, 3, 4])
p("<b>Lettura onesta.</b> Il risultato principale è che <b>la forma del riferimento non si "
  "raggiunge da sola</b>: nessuna simulazione ha S &lt; 1 e la migliore ha 1,30, mentre i tempi "
  "sono raggiungibili, anche se raramente (5 simulazioni con T &lt; 1). La regione congiunta è "
  "vuota fino a una soglia di 2. Va però detto che, sull'insieme delle simulazioni, tempi e forma "
  "<b>non sono anticorrelati</b>: la correlazione di rango è leggermente positiva (+0,20) e a "
  "soglie larghe le simulazioni buone su entrambi sono più di quelle attese dal caso, perché le "
  "configurazioni con burst ben formati tendono a essere migliori su entrambi gli assi. Il "
  "conflitto emerge solo all'estremo, sul fronte dei compromessi (§5.3–5.5 e 5.8), dove "
  "avvicinarsi alla forma richiede attività persistente o burst troppo lunghi. La tesi corretta "
  "non è quindi «tempi e forma si escludono sempre», ma «la forma del riferimento è fuori dalla "
  "portata del modello nelle regioni esplorate, e i parametri che la avvicinano peggiorano tempi "
  "o fondo».")

# ------------------------------------------------------------------ 6 scelte discusse
h1("6. Scelte discusse e domande ricorrenti")
p("Questo capitolo raccoglie le alternative considerate durante il lavoro e il motivo per cui sono "
  "state seguite o scartate. Serve a rispondere in anticipo a domande prevedibili in sede di "
  "discussione.")
h2("6.1 Cosa sono a, b e tau_w")
p("Sono i parametri dell'<b>adattamento</b> dei neuroni AdEx. Ogni neurone ha una corrente di "
  "adattamento <i>w</i> che si oppone allo sparo e decade a zero con costante di tempo "
  "<i>tau_w</i>. <b><i>b</i></b> (pA) è l'adattamento innescato dagli spike: a ogni spike <i>w</i> "
  "aumenta di <i>b</i>, quindi un <i>b</i> grande esaurisce rapidamente il burst e allunga il "
  "silenzio successivo. <b><i>a</i></b> (nS) è l'adattamento sotto soglia: lega <i>w</i> al "
  "potenziale di membrana anche in assenza di spike. Insieme decidono come finisce un burst e "
  "quanto dura la quiete: per questo erano i candidati naturali per spiegare la forma.")
h2("6.2 Che cosa significa estendere il prior su un parametro")
p("Il prior è l'intervallo di valori considerati plausibili per ciascun parametro (per <i>a</i>: "
  "da −10 a +10 nS). Il milione di simulazioni di training è stato generato solo dentro questi "
  "intervalli, quindi il posterior non può proporre valori esterni. Estendere il prior significa "
  "allargare l'intervallo, simulare nuovi dati nella parte aggiunta e riaddestrare. Prima di "
  "affrontare questo costo, la verifica §5.8 ha simulato a mano valori di <i>a</i> fuori dal "
  "prior: non hanno migliorato né forma né tempi, quindi un'estensione su <i>a</i> non è "
  "giustificata.")
h2("6.3 Perché il posterior a 4 feature del pilota è peggiore di quello ufficiale")
p("Il braccio x4 del pilota usa le stesse quattro statistiche del posterior ufficiale, eppure i "
  "suoi circuiti hanno un errore temporale mediano di circa 4 contro circa 2 del miglior "
  "compromesso, e il 40% non produce burst analizzabili. La causa sono i <b>dati</b>, non le "
  "feature né l'architettura. (1) <i>Quantità</i>: il posterior ufficiale è addestrato su un "
  "milione di simulazioni (102.526 dopo il nostro controllo di qualità); il pilota su 945 righe, "
  "equivalenti a circa 178 dopo la pesatura. Con così pochi esempi una rete non impara come 28 "
  "parametri determinano i tempi. (2) <i>Composizione</i>: quelle righe vengono dal round mirato, "
  "che aveva sovra-campionato le simulazioni con sottopicchi, in gran parte attività persistente: "
  "un angolo atipico dello spazio dei parametri. Un posterior paragonabile all'ufficiale "
  "richiederebbe decine di migliaia di simulazioni nuove con le feature di forma calcolate durante "
  "il job, cioè settimane di calcolo.")
h2("6.4 Perché non è stato addestrato un posterior solo sulle feature morfologiche")
p("Un posterior condizionato solo sulla forma, senza le statistiche temporali, non è mai stato "
  "addestrato. L'idea alla base è corretta: se tempi e forma fossero ottenibili separatamente ma "
  "non insieme, avremmo una prova diretta di tensione tra le statistiche, un modo riconosciuto di "
  "diagnosticare un modello inadeguato. È stata scartata per tre motivi. (1) <i>Il risultato è già "
  "noto senza addestrarlo</i>: ordinando 1.467 simulazioni solo per forma, senza alcun vincolo sui "
  "tempi, la migliore ha S = 1,30; su 1.771 simulazioni nessuna scende sotto 1 (§5.9). Un "
  "posterior addestrato sugli stessi dati non può superare il dato migliore che contiene. (2) "
  "<i>Gli stessi limiti del pilota</i>: le feature di forma esistono solo per le circa 1.000 righe "
  "con tracce salvate, e il pilota ha mostrato che con questi numeri il posterior è troppo grezzo "
  "(§5.7, §6.3). (3) <i>Metodo</i>: addestrarlo per dimostrare una conclusione già scelta "
  "(«singolarmente funzionano») esporrebbe al rischio di forzare il risultato; e i dati indicano "
  "già che per la forma quella conclusione sarebbe falsa. L'analisi di §5.9 risponde alla stessa "
  "domanda in modo diretto e senza nuovi addestramenti.")
h2("6.5 Perché non cambiare lo stimatore neurale")
p("Sostituire il neural spline flow con un altro stimatore (un altro flusso, un modello a "
  "diffusione, flow matching) non risolverebbe il problema. Lo stimatore impara la relazione tra "
  "dati simulati e parametri, e può restituire solo circuiti che il simulatore sa produrre. Il "
  "difetto di forma compare anche <i>senza</i> posterior (campioni dal prior, 2000 simulazioni "
  "mirate, sensibilità locale, dose-risposta), e lo stesso stimatore riproduce bene i tempi. Il "
  "limite è nel <b>simulatore</b>, cioè nella rete AdEx con i suoi 28 parametri "
  "(<i>model misspecification</i>).")
h2("6.6 Perché non lo spettro di potenza, e perché non i sottopicchi")
p("Lo spettro è stato valutato senza addestrare nulla (§4.4): il riferimento è fuori dal supporto "
  "del training sotto i 10 Hz e dominato dal rumore di conteggio sopra i 20 Hz, e gli autori lo "
  "disattivano per gli organoidi. I sottopicchi sono già una feature ufficiale, ma il 98,3% delle "
  "righe di training ne ha zero: condizionare su di essi chiede al posterior un regime che i dati "
  "quasi non contengono, e dove compaiono sono associati ad attività persistente (§5.4).")
h2("6.7 Perché non riaddestrare tutto da capo")
p("Un nuovo training credibile richiede decine di migliaia di simulazioni con le feature di "
  "forma calcolate durante il job, più cicli di posterior sequenziale: settimane di calcolo e di "
  "verifica. Soprattutto, i risultati di §5.3–5.9 indicano che il limite è il simulatore: un "
  "posterior migliore sulla stessa rete restituirebbe gli stessi compromessi. Il tempo residuo è "
  "speso meglio documentando in modo rigoroso il risultato e proponendo l'estensione del modello "
  "come lavoro futuro.")

# ------------------------------------------------------------------ 7 discussione
h1("7. Discussione")
h2("7.1 Che cosa abbiamo stabilito")
table([["Ipotesi", "Verifica", "Esito"],
       ["Preprocessing o rilevatore diversi", "riferimento ricalcolato; binning armonizzato",
        "esclusa (scarti ≤ 1e-4; altezza +1,1%)"],
       ["Misura MEA a 64 canali", "simulazioni ri-osservate a 64 canali multi-unità",
        "esclusa (distanza recuperata 0–3%)"],
       ["Il posterior non esplora abbastanza", "100 dal posterior, 200 dal prior, ricerca locale; "
        "583 simulazioni", "nessun caso congiunto"],
       ["Le feature non descrivono la forma", "posterior a 6 feature; NSF6; pilota 4+3",
        "confermata, ma aggiungere feature non basta (cap. 4, §5.7)"],
       ["Regione rara del prior", "2000 risimulazioni mirate; 10 semi su 3 vettori",
        "forma simile solo con attività persistente"],
       ["Una piccola modifica attorno a 0018 basta", "OAT ±2,5% su 28 parametri",
        "esclusa (0/28 congiunti; effetti ≈ rumore tra semi)"],
       ["L'adattamento risolve il conflitto", "dose-risposta su b, tau_w, a (anche fuori prior)",
        "esclusa: sposta il problema (fondo giusto, forma e tempi peggiori)"],
       ["Tempi e forma ottenibili separatamente", "1.771 simulazioni salvate",
        "tempi sì (raramente); forma no (S minimo 1,30)"],
       ["Lo stimatore è il collo di bottiglia", "difetto presente anche senza posterior",
        "esclusa: il limite è il simulatore"]],
      "Riepilogo delle ipotesi e delle verifiche.", widths=[4.4, 6.0, 5.6])
h2("7.2 Interpretazione")
p("I risultati convergono su un quadro coerente. Le quattro statistiche temporali vincolano "
  "<i>quando</i> avvengono i burst ma non <i>come</i> sono fatti al loro interno, e il dataset di "
  "training non contiene quasi esempi con la struttura del riferimento; un posterior addestrato su "
  "questi dati non può preferire burst riverberanti con coda lenta. Cercando direttamente nelle "
  "simulazioni, senza posterior, la forma del riferimento non viene raggiunta in nessuna delle "
  "regioni esplorate. Dove la struttura interna compare, è legata a un regime diverso: attività "
  "persistente, intervalli più brevi o burst troppo lunghi. La dose-risposta mostra perché: nella "
  "rete AdEx gli stessi meccanismi, in particolare l'adattamento, controllano insieme la durata "
  "del burst, la sua forma e il silenzio tra i burst, e non si possono regolare separatamente. Un "
  "meccanismo aggiuntivo che agisca sulla dinamica <i>dentro</i> il burst senza cambiare il "
  "silenzio tra i burst, come la depressione sinaptica a breve termine (modello di "
  "Tsodyks–Markram) o sinapsi lente di tipo NMDA, è il candidato naturale per riprodurre un picco "
  "seguito da decadimento lento e riprese.")
h2("7.3 Limiti")
bullets([
    "Un solo riferimento sperimentale, con pochi burst (7 epoche accettate): le misure di forma del "
    "riferimento hanno incertezza non trascurabile.",
    "Le soglie (T &lt; 1, S &lt; 1) e la distanza di forma sono strumenti esplorativi, non criteri "
    "di equivalenza biologica validati; per questo §5.9 riporta curve al variare della soglia.",
    "I campioni dei round mirati sono sbilanciati verso le righe con sottopicchi e le esplorazioni "
    "locali sono attorno a pochi centri: le frequenze osservate non sono frequenze nel prior, e un "
    "risultato negativo nel campione non prova l'impossibilità per il modello.",
    "La ricetta di addestramento del posterior ufficiale non è nota in ogni dettaglio: i posterior "
    "riaddestrati sono ricostruzioni documentate, non repliche esatte.",
    "La riproducibilità parziale delle righe di training senza sottopicchi (137/500 esatte) resta "
    "da chiarire con gli autori.",
])

# ------------------------------------------------------------------ 8 prossimi passi
h1_inline("8. Conclusione e lavoro futuro")
p("Con la rete AdEx e il prior di AutoMIND, la pipeline di inferenza riproduce i tempi dei burst "
  "dell'organoide ma non la loro morfologia. Il lavoro ha escluso in modo sistematico le "
  "spiegazioni banali (preprocessing, misura MEA, ricerca insufficiente, stimatore) e mostra che "
  "il limite è nel simulatore: i parametri che avvicinano la forma peggiorano tempi o attività "
  "di fondo, anche estendendo il prior sull'adattamento. Lavoro futuro:")
bullets([
    "<b>Estendere il modello</b> con un meccanismo che separi la dinamica interna del burst dal "
    "silenzio tra i burst (depressione sinaptica a breve termine, sinapsi NMDA), con 2–3 parametri "
    "nuovi nel prior.",
    "<b>Nuovo training sequenziale</b> (TSNPE) su quel modello, con le feature di forma calcolate "
    "durante le simulazioni.",
    "<b>Risposte degli autori</b> su PSD disattivata, feature di forma consigliate, ricetta di "
    "addestramento e riproducibilità dei batch di training.",
    "<b>Altri riferimenti sperimentali</b>, per capire se la morfologia della Demo 2 è tipica o "
    "un caso particolare.",
])

# ------------------------------------------------------------------ appendice A
h1("Appendice A – Cronologia dei job")
table([["Data", "Esperimento", "Simulazioni", "Esito principale"],
       ["18/09", "Controlli preliminari, benchmark Demo 2 (job 142465)", "20",
        "7/20 valutabili; tempi sì, forma no"],
       ["20–21/09", "Diagnostica morfologica (job 142656)", "0 (rianalisi)",
        "plateau in tutti i casi; RMSE 0,31–0,39"],
       ["21/09", "Ricerca ampliata nel posterior", "118", "altezza sì, forma no"],
       ["21/09", "Pilota dal prior (job 142703)", "221", "8% valutabili; nessuna coda"],
       ["21/09", "Rianalisi con QC delle epoche", "0 (rianalisi)", "criterio di QC stabile"],
       ["21/09", "Ricerca mirata locale", "224", "occupancy sì, coda no"],
       ["22/09", "Valutazione congiunta finale", "583 (archivio)", "0 compatibili"],
       ["22/09", "Controllo del training", "—", "QC: 102.526 / 1.000.000 righe"],
       ["25–29/09", "Posterior MAF 4 vs 6 feature + PPC pilota (job 143823)", "40",
        "plateau in entrambi i bracci"],
       ["30/09–01/10", "NSF6 ricostruita + PPC armonizzato (job 143944)", "120",
        "esito misto: forma un po' meglio, tempi peggio"],
       ["01/10", "Verifica dello spettro", "0 (dati)", "riferimento fuori supporto; 98,3% senza sottopicchi"],
       ["02/10", "Esplorazione morfologia", "40 + rianalisi PPC",
        "misura esclusa; vicini rari plausibili"],
       ["02–03/10", "Round mirato (job 144191)", "2000", "0 compatibili congiunti"],
       ["03/10", "Audit 1B delle tracce", "0 (rianalisi)", "forma legata ad attività persistente"],
       ["03/10", "Verifica multi-seme (job 144242)", "33", "compromessi sistematici"],
       ["04/10", "Round locale 0018 (job 144293)", "187",
        "0 congiunti; effetti ≈ rumore tra semi"],
       ["05/10", "Pilota posterior 4 vs 4+3 (job 144388)", "96",
        "0 tempi compatibili; forma invariata"],
       ["06/10", "Verifica adattamento (job 144488)", "133",
        "0 congiunti; b sposta il fondo, non la forma"],
       ["08/10", "Analisi tempi/forma su tutte le simulazioni", "0 (1.771 rianalizzate)",
        "forma mai raggiunta; regione congiunta vuota"]],
      "Cronologia sintetica.", widths=[2.2, 6.3, 3.0, 4.5])
p("Le domande inviate agli autori di AutoMIND sono raccolte in "
  "<i>outputs/AutoMIND_questions_for_authors.pdf</i>.", BULLET)

# ------------------------------------------------------------------ appendice B
h1("Appendice B – Registro delle prove a confronto")
p("Ogni riga è una prova: la domanda, che cosa si è fatto, il risultato e la decisione che ne è "
  "seguita. È la sintesi da usare per ricostruire il ragionamento.", SMALL)
table([["Domanda", "Prova", "Risultato", "Decisione"],
       ["La pipeline riproduce la Demo 2?", "20 candidati dal posterior ufficiale",
        "tempi sì, forma no", "studiare la forma"],
       ["È colpa del preprocessing o della scala?", "profili armonizzati; altezze",
        "no: plateau anche ad altezza giusta", "cercare circuiti migliori"],
       ["Il posterior esplora poco?", "100 posterior + 200 prior + ricerca locale",
        "forma sempre lontana", "criterio congiunto formale"],
       ["Esiste un circuito compatibile tra quelli simulati?", "583 simulazioni, limiti empirici",
        "0 compatibili", "controllare il training"],
       ["Feature di forma nel posterior aiutano?", "MAF 4 vs 6; NSF6 con ricetta autori",
        "esito misto; tempi peggiori", "controllare i dati"],
       ["Lo spettro è un buon condizionamento?", "supporto nel training, senza training",
        "riferimento fuori supporto", "scartato"],
       ["È la misura MEA?", "simulazioni come 64 canali", "no (0–3%)", "esplorare righe rare"],
       ["Le righe rare hanno la forma giusta?", "2000 risimulazioni + audit tracce",
        "solo con attività persistente", "verifica multi-seme"],
       ["I compromessi dipendono dal seme?", "3 vettori × 10 semi", "no, sistematici",
        "sensibilità locale"],
       ["Un piccolo passo attorno a 0018 basta?", "OAT ±2,5% × 28 parametri",
        "effetti ≈ rumore; indizio su b", "dose-risposta"],
       ["Più feature nel posterior con i dati salvati?", "pilota 4 vs 4+3 (945 righe)",
        "forma invariata, tempi peggiori", "non addestrare su pochi dati"],
       ["L'adattamento (anche fuori prior) risolve?", "dose-risposta b, tau_w, a",
        "sposta fondo, peggiora forma", "il limite è il simulatore"],
       ["Tempi e forma si ottengono separatamente?", "1.771 simulazioni, curve a soglia",
        "tempi sì, forma no", "concludere e scrivere"],
       ["Posterior solo morfologico?", "non eseguito (§6.4)", "risposta già nei dati",
        "scartato"],
       ["Cambiare stimatore neurale?", "non eseguito (§6.5)", "difetto presente senza posterior",
        "scartato"]],
      "Registro delle prove.", widths=[4.4, 4.3, 3.8, 3.5])
