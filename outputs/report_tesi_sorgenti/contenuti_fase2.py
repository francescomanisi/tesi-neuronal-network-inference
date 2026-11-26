"""Capitolo 4: posterior a 6 feature, PPC, ricostruzione NSF, spettro."""


def fase2(story, p, h2, bullets, fig, table, O, T, FIG):
    p("Il passo naturale dopo la Fase 1 era dare al posterior informazione sulla forma. Il "
      "training ufficiale contiene, oltre alle quattro statistiche temporali, due descrittori "
      "morfologici aggregati: <i>burst_mean_fr_mean</i> (rapporto tra rate medio e picco del "
      "burst, basso per un picco netto e alto per un plateau) e <i>burst_numsubpeaks_mean</i> "
      "(numero medio di sottopicchi). L'idea è stata addestrare un posterior condizionato su "
      "tutte e sei le feature e controllare in simulazione se la forma migliora.")
    h2("4.1 Dataset e primo posterior a 6 feature")
    p("Il controllo di qualità sul training (simulazioni complete a 200,1 s, almeno tre burst, "
      "feature finite e nel dominio) ha tenuto <b>102.526 righe su 1.000.000</b>, suddivise "
      "70/15/15 per hash dei parametri (71.581 / 15.443 / 15.502); le normalizzazioni sono "
      "stimate solo sul training. Il riferimento ricalcolato sui primi 200,1 s vale: intervallo "
      "25,42 s, CV 0,197, larghezza 1,552 s, offset 1,457 s, rapporto medio/picco 0,481, "
      "sottopicchi 1,857. Un primo confronto tra un flusso MAF a 4 feature e uno a 6 feature "
      "riaddestrati da noi ha dato al secondo una log-densità di test leggermente migliore "
      "(Δ log q = +0,30), un indice che però non dice nulla sulla forma simulata.")
    p("Lo sviluppo ha anche insegnato una regola di metodo: la prima versione del job si era "
      "bloccata nel selftest (rejection sampling con accettazione 0%) ma segnalava exit 0. Da "
      "allora ogni pacchetto salva il modello prima dei diagnostici e riporta exit code reali, "
      "con 129–131 test locali prima dell'invio.")
    h2("4.2 Primo PPC morfologico")
    p("Venti circuiti per ramo, simulati con lo stesso seme, mostrano profili mediani a plateau "
      "in entrambi i casi (10/20 profili confrontabili per ramo). Il ramo a 6 feature avvicina il "
      "rapporto medio/picco al riferimento in alcuni circuiti, ma i sottopicchi restano quasi "
      "sempre zero. Soprattutto, il confronto aveva un difetto di disegno: il controllo a 4 feature "
      "era un modello nostro, non il posterior degli autori. Si è deciso quindi di usare come "
      "controllo il checkpoint ufficiale invariato e di ricostruire il posterior a 6 feature con "
      "la ricetta degli autori.")
    fig(O / "ppc_review_143823" / "confronto_profili.png",
        "PPC pilota (job 143823): profili normalizzati allineati al picco per il ramo a 4 feature "
        "(blu) e a 6 feature (rosso) contro il riferimento (nero). Entrambi i rami producono "
        "plateau. Figura motivazionale: i due posterior non condividono una ricetta identica.",
        max_h_cm=8.5)
    h2("4.3 Allineamento alla ricetta degli autori e ricostruzione NSF")
    p("Una scansione in sola lettura del cluster e degli archivi degli autori non ha trovato la "
      "configurazione di addestramento, ma ha permesso di leggere l'architettura dal checkpoint: "
      "una <b>neural spline flow</b> (non una MAF) con 5 trasformazioni di accoppiamento "
      "rational-quadratic alternate a strati LU, 50 unità nascoste, un embedding 4→100→25, 10 bin "
      "(dedotto dal numero di pesi) e log10 più standardizzazione sulle feature. Sono stati "
      "verificati gli hash di posterior, prior e dizionario di analisi.")
    p("Su questa base è stata addestrata una NSF a 6 ingressi (184.815 parametri; batch 256, "
      "lr 5e-4, patience 30), dichiarando quali scelte sono osservate, dedotte o nostre. Il PPC "
      "armonizzato confronta il controllo ufficiale e la NSF6 su 20 circuiti × 3 semi accoppiati "
      "× 2 rami = 120 simulazioni. Il primo lancio si era fermato per una PCA con 100 componenti "
      "su sole 64 serie (corretta disattivandola), il secondo ha prodotto profili vuoti per un "
      "errore di asse nei grafici (profili su −1..+3 s disegnati su −1..+1 s), poi recuperati "
      "senza nuove simulazioni.")
    table([["Stato", "Controllo ufficiale", "NSF6"],
           ["analizzate", "34", "37"],
           ["burst insufficienti", "23", "21"],
           ["arresto anticipato", "3", "0"],
           ["fuori dominio", "0", "2"],
           ["profili con confronto di forma", "33", "23"]],
          "Esiti delle 120 simulazioni del PPC armonizzato dopo il recupero "
          "(fonte: <i>RAPPORTO_RECUPERO.md</i>).", widths=[6, 4, 4])
    table([["Misura (mediana)", "Controllo ufficiale", "NSF6", "Riferimento / note"],
           ["errore intervallo medio", "0,548", "3,95", "NSF6 molto peggiore"],
           ["errore larghezza", "0,489", "4,65", "NSF6 molto peggiore"],
           ["errore rapporto medio/picco", "4,57", "0,969", "NSF6 migliore"],
           ["errore sottopicchi", "1,86", "1,86", "0 sottopicchi in entrambi"],
           ["RMSE profilo", "0,343", "0,324", "—"],
           ["occupancy80", "0,886", "0,11", "rif. 0,114"]],
          "Confronto tempi/forma nel PPC armonizzato: errori di screening normalizzati e misure "
          "di forma.", widths=[5, 3.2, 2.4, 4.4])
    fig(T / "recupero_out" / "recupero_v1" / "figures" / "confronto_profili.png",
        "PPC armonizzato: profilo normalizzato del burst per il controllo ufficiale (blu) e la "
        "NSF6 ricostruita (rosso), mediana e banda interquartile, contro il riferimento (nero). "
        "Il controllo resta a plateau fino a circa 1,4 s; la NSF6 produce un picco breve con "
        "oscillazioni, ma senza la coda del riferimento.", max_h_cm=8.5)
    fig(T / "recupero_out" / "recupero_v1" / "figures" / "candidati" /
        "controllo_ufficiale_c004_s0.png",
        "Esempio di circuito del controllo ufficiale: tracce, zoom attorno ai burst, profilo "
        "normalizzato e tabella delle feature. Il plateau a circa 300 contrasta con il picco "
        "seguito da riverberazioni del riferimento.")
    p("L'esito è <b>misto</b>: la NSF6 elimina il plateau (occupancy vicina al riferimento) e "
      "avvicina il rapporto medio/picco, ma perde nettamente sulle statistiche temporali e non "
      "produce sottopicchi né coda. Il confronto, inoltre, non isola l'effetto delle due feature, "
      "perché il controllo è addestrato con una ricetta che non conosciamo del tutto.")
    h2("4.4 Lo spettro come condizionamento")
    p("Il training contiene anche lo spettro di potenza del rate (colonne <i>psd_*</i>), che gli "
      "autori però disattivano per gli organoidi. Prima di spendere ore di training è stata "
      "fatta una verifica senza simulazioni, con criteri fissati prima: il riferimento è "
      "<b>fuori</b> dal supporto del training nella banda 0,5–10 Hz (kNN al 99,3° percentile) e "
      "al margine fino a 50 Hz; sopra circa 20 Hz lo spettro del riferimento è dominato dal "
      "rumore di conteggio. La stessa verifica ha mostrato il dato chiave sulle feature di forma: "
      "il rapporto medio/picco del riferimento è al 2,3° percentile del training e il "
      "<b>98,3% delle righe del training ha zero sottopicchi</b>. Conclusione: non procedere con "
      "lo spettro e guardare direttamente le simulazioni rare con struttura interna (Fase 3).")
    fig(T / "spettro_out" / "verifica_spettro_v1" / "figure" / "feature_di_burst_supporto.png",
        "Posizione del riferimento (punto) rispetto alla distribuzione del training (barra "
        "q5–q95, tacca della mediana) per le feature di burst. Il rapporto medio/picco del "
        "riferimento è sotto il 5° percentile e i sottopicchi sono al 99° percentile: la forma "
        "del riferimento è rarissima nei dati su cui il posterior impara.")
    fig(T / "spettro_out" / "verifica_spettro_v1" / "figure" /
        "spettro_riferimento_vs_training.png",
        "Spettro di potenza del riferimento rispetto alle bande del training e alle mediane dei "
        "due rami del PPC. A destra lo spettro normalizzato su 0,5–50 Hz: il controllo ufficiale "
        "(blu) segue il training, mentre la mediana della NSF6 (rosso) resta piatta e lontana "
        "dal riferimento sotto i 10 Hz.", max_h_cm=8.5)
