"""Report di lavoro in stile tesi: AutoMIND Demo 2, morfologia dei burst."""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from contenuti_fase2 import fase2

HERE = Path(__file__).parent
FIG = HERE / "fig"
OUT_DIR = Path(r"C:\Users\franc\Documents\Codex\2026-09-18\ti\outputs")
OUT = OUT_DIR / "Report_tesi_AutoMIND_morfologia_burst.pdf"
O = OUT_DIR
T = Path(r"C:\Users\franc\AppData\Local\Temp\claude")

import matplotlib
from reportlab.lib.fonts import addMapping
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for _name, _file in [("Serif", "DejaVuSerif.ttf"), ("Serif-Bold", "DejaVuSerif-Bold.ttf"),
                     ("Serif-Italic", "DejaVuSerif-Italic.ttf"),
                     ("Serif-BoldItalic", "DejaVuSerif-BoldItalic.ttf")]:
    pdfmetrics.registerFont(TTFont(_name, str(_ttf / _file)))
addMapping("Serif", 0, 0, "Serif")
addMapping("Serif", 1, 0, "Serif-Bold")
addMapping("Serif", 0, 1, "Serif-Italic")
addMapping("Serif", 1, 1, "Serif-BoldItalic")

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Serif", fontSize=10.3,
                      leading=15, alignment=TA_JUSTIFY, spaceAfter=6)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Serif-Bold", fontSize=17,
                    spaceBefore=6, spaceAfter=10)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Serif-Bold", fontSize=13,
                    spaceBefore=10, spaceAfter=5)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=9.3, leading=12, textColor="#333333",
                     alignment=TA_JUSTIFY, spaceBefore=3, spaceAfter=12)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=9.5, leading=12.5)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=9, leading=11, alignment=0,
                      spaceAfter=0)
TITLE = ParagraphStyle("title", parent=H1, fontSize=22, leading=28, alignment=TA_CENTER)
SUB = ParagraphStyle("sub", parent=BODY, fontSize=12.5, alignment=TA_CENTER)

story = []
fig_counter = [0]
tab_counter = [0]


def p(text, style=BODY):
    story.append(Paragraph(text, style))


def h1(text):
    story.append(PageBreak())
    story.append(Paragraph(text, H1))


def h1_inline(text):
    story.append(Spacer(1, 14))
    story.append(Paragraph(text, H1))


def h2(text):
    story.append(Paragraph(text, H2))


BULLET = ParagraphStyle("bullet", parent=BODY, alignment=0, leftIndent=12, bulletIndent=0)


def bullets(items):
    for item in items:
        story.append(Paragraph(item, BULLET, bulletText="•"))


def fig(path, caption, width_cm=16.0, max_h_cm=11.5):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    w, h = ImageReader(str(path)).getSize()
    width = width_cm * cm
    height = width * h / w
    if height > max_h_cm * cm:
        height = max_h_cm * cm
        width = height * w / h
    fig_counter[0] += 1
    story.append(KeepTogether([
        Image(str(path), width=width, height=height),
        Paragraph("<b>Figura %d.</b> %s" % (fig_counter[0], caption), CAP)]))
    return fig_counter[0]


def table(rows, caption, widths=None, header=True):
    data = [[Paragraph(str(c), CELL) for c in row] for row in rows]
    t = Table(data, colWidths=[w * cm for w in widths] if widths else None, repeatRows=1)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ecf3")))
    t.setStyle(TableStyle(style))
    tab_counter[0] += 1
    story.append(KeepTogether([
        Paragraph("<b>Tabella %d.</b> %s" % (tab_counter[0], caption), CAP), t,
        Spacer(1, 10)]))


# ------------------------------------------------------------------ frontespizio
story += [Spacer(1, 5 * cm),
          Paragraph("Morfologia dei burst e inferenza simulation-based in AutoMIND", TITLE),
          Spacer(1, 0.6 * cm),
          Paragraph("Demo 2: perché il posterior riproduce i tempi ma non la forma, "
                    "e che cosa ne abbiamo imparato", SUB),
          Spacer(1, 1.5 * cm),
          Paragraph("Report di lavoro per la tesi magistrale<br/>"
                    "Università di Modena e Reggio Emilia<br/>"
                    "periodo coperto: 18 settembre – 8 ottobre 2026", SUB),
          Spacer(1, 3 * cm),
          Paragraph("Documento di lavoro: i numeri provengono dai rapporti dei job HPC e dalle "
                    "revisioni verificate archiviate nel progetto. Le figure senza indicazione "
                    "di origine sono state prodotte dai pacchetti di analisi; quelle marcate "
                    "«sintesi» sono ricostruite in questo report dai dati già salvati, senza "
                    "nuove simulazioni.", SMALL)]

# ------------------------------------------------------------------ sommario
h1("Sommario")
p("AutoMIND fornisce un posterior neurale (neural spline flow, libreria <i>sbi</i>) che, a "
  "partire da quattro statistiche temporali dei burst (intervallo medio, sua variabilità, "
  "larghezza, offset), restituisce i 28 parametri di una rete di neuroni AdEx simulata con "
  "Brian2. Sulla registrazione MEA di organoide della Demo 2 i circuiti campionati riproducono "
  "bene i <b>tempi</b> dei burst, ma non la loro <b>forma</b>: il riferimento ha un picco netto, "
  "una spalla, riverberazioni a circa 2 Hz e una coda lenta; le simulazioni producono quasi "
  "sempre burst a plateau con caduta brusca.")
p("Il lavoro descritto qui è un'indagine sistematica di questa discrepanza, svolta in tre fasi. "
  "<b>Fase 1</b> (18–22 settembre): ricerca senza riaddestramento, nel posterior ufficiale, nel "
  "prior e localmente attorno ai circuiti migliori, con un criterio di compatibilità congiunta "
  "tempi-forma; su 583 simulazioni archiviate nessuna risulta compatibile. <b>Fase 2</b> "
  "(25 settembre – 1 ottobre): un posterior condizionato anche su due feature di forma, la sua "
  "verifica predittiva (PPC), l'allineamento alla ricetta degli autori e il controllo dello "
  "spettro come possibile condizionamento. <b>Fase 3</b> (2–8 ottobre): diagnosi delle cause: la "
  "misura MEA non spiega lo scarto; nel training il 98,3% delle simulazioni non ha sottopicchi; "
  "in 2000 risimulazioni mirate nessuna configurazione è vicina insieme nei tempi e nella forma, "
  "e la forma più simile compare solo con attività persistente tra i burst. Una verifica con "
  "dieci semi conferma che questi compromessi sono sistematici e non dovuti al seme.")
p("Le ultime prove (4–8 ottobre) hanno verificato l'ipotesi più promettente, l'adattamento "
  "(<i>b</i>, <i>tau_w</i>). Una sensibilità locale (187 simulazioni) mostra effetti del 2,5% "
  "dello stesso ordine del rumore tra semi. Una curva dose-risposta sull'adattamento (133 "
  "simulazioni, anche oltre il limite del prior) mostra che <i>b</i> riporta l'attività di fondo "
  "al valore del riferimento ma accorcia e appiattisce i burst: sposta il problema invece di "
  "risolverlo. Un posterior pilota con feature di forma esplicite, addestrato sulle sole "
  "simulazioni con tracce salvate, non cambia la forma e peggiora i tempi per scarsità di dati. "
  "Su tutte le 1.771 simulazioni valutabili i tempi del riferimento si raggiungono raramente, la "
  "forma mai.")
p("La conclusione è che il limite è nel <b>simulatore</b>, non nello stimatore né nelle feature: "
  "nella rete AdEx gli stessi meccanismi controllano durata, forma e silenzio dei burst. Come "
  "lavoro futuro si propone un meccanismo aggiuntivo, come la depressione sinaptica a breve "
  "termine. Il capitolo 6 discute le alternative scartate, tra cui un posterior solo "
  "morfologico; l'appendice B riassume tutte le prove a confronto.")

# ------------------------------------------------------------------ 1 introduzione
h1("1. Problema e obiettivo")
p("La simulation-based inference (SBI) stima la distribuzione dei parametri di un simulatore "
  "compatibili con un'osservazione quando la verosimiglianza non è calcolabile. In AutoMIND il "
  "simulatore è una rete di neuroni eccitatori e inibitori AdEx; ogni simulazione dura 200,1 s e "
  "dal rate di popolazione si estraggono i burst e le loro statistiche di sintesi. Un flusso "
  "normalizzante addestrato su un milione di simulazioni approssima p(θ | x); dato il vettore "
  "x₀ della registrazione si campionano circuiti e li si risimula per controllare che "
  "riproducano davvero l'osservazione (posterior predictive check, PPC).")
fig(FIG / "S1_pipeline_sbi.png",
    "<i>Sintesi.</i> Pipeline di inferenza usata in tutto il lavoro. Il confronto finale usa le "
    "stesse funzioni di analisi sul riferimento e sulle simulazioni: tempi tramite le quattro "
    "statistiche ufficiali, forma tramite il profilo del burst allineato al picco.",
    width_cm=14.5)
p("La domanda della tesi è quindi: <b>il modello, con questo prior, può produrre burst con la "
  "morfologia del riferimento? Se sì, perché il posterior non li trova; se no, che cosa manca?</b> "
  "Le risposte possibili sono di tre tipi, che il lavoro ha cercato di separare: un problema di "
  "<i>misura</i> (64 canali MEA contro l'intera rete simulata), un problema di <i>informazione</i> "
  "(le feature di condizionamento non descrivono la forma) o un limite del <i>modello/prior</i> "
  "(la forma non esiste, o è rarissima, nello spazio dei parametri).")
fig(O / "handoff_automind" / "figures" / "target_riferimento.png",
    "Rate di popolazione della registrazione di riferimento della Demo 2 (64 canali, 250 s) con i "
    "nove picchi rilevati dal rilevatore AutoMIND. Dopo ogni picco sono visibili sottopicchi e "
    "una coda lenta.")

# ------------------------------------------------------------------ 2 metodi
h1("2. Metodi e flusso di lavoro")
h2("2.1 Misure")
bullets([
    "<b>Statistiche temporali ufficiali</b>: <i>burst_interval_mean</i>, <i>burst_interval_cv</i>, "
    "<i>burst_width_mean</i>, <i>burst_offset_time_mean</i>, calcolate con "
    "<i>compute_summary_features</i> di AutoMIND. Il riferimento ricalcolato coincide con il "
    "notebook entro 1e-4 (IBI 24,39 s; CV 0,201; larghezza 1,524 s; offset 1,421 s).",
    "<b>Profilo del burst</b>: epoche da −1 a +3 s allineate al picco, baseline da −1 a −0,5 s, "
    "controllo di qualità sull'ampiezza rispetto alla baseline; profilo mediano grezzo e "
    "normalizzato al picco. Da qui l'<b>RMSE di forma</b> e misure dedicate: occupancy80 (quota "
    "del primo secondo sopra l'80% del picco), frazione di area tardiva (1–3 s), decadimento "
    "90–10%, salita 10–90%, riverberazioni (massimi tra 0,6 e 2,5 s).",
    "<b>Errore temporale T</b>: massimo degli errori normalizzati delle quattro statistiche "
    "(scale fissate prima dei run). <b>Distanza di forma S</b>: distanza a pesi uguali sulle "
    "feature morfologiche. Soglie descrittive dichiarate prima: T &lt; 1 e S &lt; 1.",
    "<b>Background</b>: <i>duty fraction</i> (quota di traccia attiva) e livello mediano tra i "
    "burst rispetto al picco; il riferimento ha duty 0,068 e gap nullo.",
])
h2("2.2 Principi di protocollo")
p("Ogni esperimento è stato preparato come pacchetto con un protocollo scritto <i>prima</i> "
  "dell'esecuzione: domanda, campione, semi, metriche e soglie. Le regole adottate dopo i primi "
  "errori sono: nessuna esclusione silenziosa (ogni task pianificato resta nel denominatore con il "
  "suo stato), selezione congelata prima della verifica su semi nuovi, sorgenti scientifiche "
  "riusate byte per byte e verificate con SHA256, fallimento «chiuso» quando un input non torna, "
  "e distinzione esplicita tra esiti scientifici e fallimenti tecnici (timeout, arresti, tracce "
  "mancanti).")
fig(FIG / "S2_ciclo_hpc.png",
    "<i>Sintesi.</i> Ciclo di lavoro. Il pacchetto è testato in locale, caricato sull'HPC e "
    "lanciato con una sola riga; il job riesegue i test prima di simulare, così un errore di "
    "codice si ferma prima di consumare ore di calcolo (è successo, ad esempio, al primo lancio "
    "del round locale). L'archivio prodotto viene poi rivisto ricontrollando i numeri.")

# ------------------------------------------------------------------ 3 fase 1
h1("3. Fase 1 – Ricerca senza riaddestramento")
h2("3.1 Benchmark della Demo 2")
p("Il primo passo è stato riprodurre la Demo 2 così come pubblicata: 20 candidati dal posterior "
  "ufficiale (selezione ad alta densità, oversampling ×200), ciascuno simulato per 200,1 s e "
  "ordinato con la distanza L1 sui log delle quattro feature. Solo 7 candidati su 20 sono "
  "risultati valutabili (11 senza burst rilevati, 2 arrestati in anticipo), in linea con quanto "
  "riportato dagli autori. Il migliore, il candidato 1 (distanza 0,142), scarta del 12% "
  "sull'intervallo medio e di meno del 5% su larghezza e offset: <b>i tempi sono riprodotti</b>. "
  "La forma no: i picchi simulati arrivano a circa 200 contro circa 550 del riferimento e il burst "
  "è un rettangolo.")
fig(O / "analisi_benchmark_demo2_20260920" / "report_hpc" / "figures" / "candidate_001.png",
    "Benchmark Demo 2 (job 142465): raster e rate del miglior candidato sulle quattro statistiche "
    "temporali (sinistra) a confronto con il riferimento (destra), stessa scala. I tempi tornano, "
    "l'altezza e la forma dei burst no.")
h2("3.2 Diagnostica morfologica")
p("Sui 7 circuiti valutabili, senza nuove simulazioni, il profilo mediano allineato al picco è "
  "stato calcolato con lo stesso binning (1 ms) e smoothing (5 ms) per riferimento e modelli. "
  "L'armonizzazione sposta l'altezza del riferimento di appena l'1,1%, quindi il preprocessing non "
  "è la causa. Le altezze simulate vanno da −64% a −2% del riferimento, ma l'RMSE di forma resta "
  "tra 0,31 e 0,39 in tutti i casi: anche il candidato 3, alto quanto il riferimento, è un "
  "plateau.")
table([["Circuito", "Altezza mediana", "Scarto altezza", "RMSE forma"],
       ["Riferimento", "558,3", "—", "—"],
       ["Cand. 1", "202,2", "−63,8%", "0,347"],
       ["Cand. 3", "545,9", "−2,2%", "0,344"],
       ["Cand. 13", "352,3", "−36,9%", "0,311"],
       ["Cand. 17", "500,0", "−10,4%", "0,357"]],
      "Diagnostica morfologica del benchmark (estratto; fonte: "
      "<i>analisi_morfologia_20260921</i>).", widths=[4, 3.5, 3.5, 3])
fig(O / "analisi_morfologia_20260921" / "report_morfologia" / "figures" /
    "candidate_001_harmonized.png",
    "Profilo mediano dei burst allineato al picco: riferimento (nero, fascia dei quartili) e "
    "candidato 1 (blu); a sinistra rate assoluto, a destra normalizzato. Il simulato è un plateau "
    "che cade a circa 1,5 s; il riferimento ha picco netto, riverberazioni e coda.")
fig(O / "analisi_morfologia_20260921" / "report_morfologia" / "figures" /
    "candidate_003_harmonized.png",
    "Candidato 3: a parità di altezza (−2,2%) il profilo resta a plateau. Il problema non è la "
    "scala ma la dinamica interna del burst.", max_h_cm=9)
h2("3.3 Posterior più largo, prior e ricerca locale")
p("Tre ricerche successive hanno allargato lo spazio esplorato, sempre con selezione congelata e "
  "verifica su semi nuovi. (i) <b>100 circuiti dal posterior</b> (50 ordinari, 50 ad alta densità; "
  "118 simulazioni): l'altezza si può avvicinare (hd_018, scarto quasi nullo) ma lo score di forma "
  "resta sopra 3, cioè RMSE &gt; 0,3. (ii) <b>200 circuiti dal prior</b> (221 simulazioni): solo "
  "16 valutabili (8%), con 132 arresti anticipati; il migliore per forma, prior_108, ha RMSE 0,263 "
  "ma un burst breve senza coda e tempi molto lontani. Questa ricerca ha anche mostrato un difetto "
  "della metrica: regimi tonici come prior_045, con burst appena sopra una baseline alta, producono "
  "RMSE enormi dopo la normalizzazione; da qui un controllo di qualità sulle epoche. (iii) "
  "<b>Ricerca locale</b> attorno a tre circuiti promettenti (224 simulazioni): l'occupancy del "
  "riferimento viene agganciata (0,106 contro 0,114), ma la frazione di area tardiva resta zero.")
fig(O / "analisi_rianalisi_20260921" / "report_rianalisi" / "figures" / "prior_045.png",
    "Caso patologico per la normalizzazione (prior_045): attività tonica con brevi interruzioni; i "
    "burst superano di poco la baseline, quindi il profilo normalizzato esplode. Ha motivato il "
    "controllo di qualità delle epoche (ampiezza ≥ 5% del picco e ≥ 5 MAD).", max_h_cm=8)
fig(O / "analisi_mirata_20260921" / "report_mirata" / "figures" /
    "local_prior_187_042_seed930001.png",
    "Miglior risultato della ricerca locale (local_prior_187_042, seme di verifica): la fase "
    "iniziale del burst è simile al riferimento, ma dopo circa 0,15 s l'attività si spegne e la "
    "coda manca.", max_h_cm=8)
h2("3.4 Valutazione congiunta e decisione")
p("Le 583 simulazioni archiviate sono state rianalizzate con un criterio congiunto senza "
  "compensazioni: tempi entro un fattore 1,25 e |ΔCV| ≤ 0,10, e forma entro limiti empirici "
  "costruiti dai 7 burst del riferimento (livelli normalizzati in 8 finestre, salita, occupancy, "
  "area cumulata, t50/t90). <b>Nessuna simulazione è risultata compatibile</b> (230 non "
  "compatibili, 181 inconclusive, 172 censurate), e il risultato non cambia con limiti più stretti "
  "o più larghi. Il controllo leave-one-out sul riferimento ne accetta 4 burst su 7, quindi il "
  "criterio non è irragionevolmente severo. La decisione registrata è stata di fermare la ricerca "
  "e controllare il dataset di training.")
fig(O / "analisi_finale_20260922" / "report_finale" / "figures" / "benchmark__001.png",
    "Valutazione congiunta finale per il candidato 1: burst accettati, profilo mediano, livelli "
    "normalizzati nelle 8 finestre temporali (blu) contro i limiti empirici del riferimento (nero) "
    "e area cumulata. Il caso è classificato <i>not_jointly_compatible</i>.")
p("<b>Limite di questa fase.</b> L'analisi è retrospettiva sulle simulazioni disponibili e il "
  "riferimento ha pochi burst; il risultato negativo non dimostra che il modello non possa "
  "produrre quella forma, ma indica che non la si trova cercando vicino ai tempi giusti.")

# ------------------------------------------------------------------ 4 fase 2
h1("4. Fase 2 – Condizionare anche sulla forma")
fase2(story, p, h2, bullets, fig, table, O, T, FIG)

# ------------------------------------------------------------------ 5 fase 3
h1("5. Fase 3 – Diagnosi delle cause")
h2("5.1 La misura MEA spiega la differenza?")
p("La registrazione è un MEA a 64 elettrodi, ciascuno multi-unità; il rate simulato è invece "
  "calcolato su tutta la rete. Per verificare se questa differenza spieghi la forma, le simulazioni "
  "del PPC sono state ri-osservate come tutti i neuroni, come 64 neuroni casuali e come 64 canali "
  "multi-unità con rate calibrato su quello del riferimento (22,1 spike/s per canale). La distanza "
  "recuperata è tra lo 0 e il 3% per ogni metrica, e lo 0% per sottopicchi e forma: <b>la misura "
  "non spiega lo scarto</b>.")
fig(T / "espl_out" / "esplorazione_morfologia_v1_20261002T102048Z" / "figure" / "misura_ppc.png",
    "Simulazioni del PPC osservate come tutti i neuroni (grigio), 64 neuroni (blu) e 64 canali "
    "multi-unità calibrati (rosa); la linea nera è il riferimento. Le distribuzioni non si "
    "avvicinano al riferimento in nessuna metrica.")
h2("5.2 Righe rare del training")
p("Nel training accettato dal controllo di qualità (102.526 righe) solo 1.723 simulazioni (1,7%) "
  "hanno almeno un sottopicco. Quaranta di queste, le più vicine al riferimento, sono state "
  "risimulate dai loro parametri e semi: 37 riproducono esattamente le feature salvate e tutte "
  "mantengono i sottopicchi. Il loro profilo si avvicina al riferimento (RMSE mediano 0,29, minimo "
  "0,19, contro 0,34 del PPC ufficiale), ma il decadimento resta molto più rapido "
  "(decadimento 90–10% mediano 0,19 s contro 0,78 s). L'ipotesi «regione rara del prior» è quindi "
  "plausibile e merita un'esplorazione mirata.")
h2("5.3 Round mirato su 2000 simulazioni")
p("Il round mirato ha risimulato 1000 righe del training con sottopicchi, 500 senza e 500 "
  "perturbazioni gaussiane attorno a sei vicini (σ = 0,05 e 0,10 nello spazio unitario del prior), "
  "salvando le tracce e calcolando 15 nuove feature di forma. Esiti: 1747 analizzate, 98 con burst "
  "insufficienti, 135 arresti anticipati (tutti perturbazioni), 20 fuori dominio. Sui 1445 task "
  "valutabili su entrambi gli assi: <b>3 compatibili nei tempi, 0 vicini sulla forma, 0 compatibili "
  "congiunti</b>; la distanza di forma minima è 1,30 contro una soglia di 1.")
fig(FIG / "R3_round_mirato_forma.png",
    "<i>Sintesi.</i> Distribuzione della distanza di forma S nel round mirato; le linee rosse sono "
    "i cinque punti del fronte di Pareto tempi/forma (riquadro). Nessun task scende sotto la soglia "
    "S = 1 e il fronte mostra il compromesso: chi si avvicina nella forma si allontana nei tempi.")
fig(O / "round_mirato_review_20261003" / "figure" / "top20" / "tr_row0490095.png",
    "Il primo task per forma (tr_row0490095): il profilo iniziale assomiglia al riferimento, ma la "
    "traccia completa mostra attività persistente e oscillatoria (intervallo 9,8 s contro 25,4 s; "
    "durata del burst 4,1 s contro 1,6 s). La vicinanza di forma non implica un buon accordo "
    "globale.")
p("Un albero di classificazione descrittivo (plateau / riverberazione / altro) ha accuratezza "
  "bilanciata modesta (0,49), ma indica come parametri più informativi quelli di adattamento della "
  "popolazione eccitatoria, <i>Epop.b</i> e <i>Epop.tau_w</i>, seguiti dall'input di Poisson "
  "inibitorio. È un indizio, non un'identificazione causale.")
p("<b>Riproducibilità.</b> Risimulando 1500 righe del training con i semi salvati, 1056 "
  "riproducono le sei feature entro 1e-6 relativo; la quota però è molto diversa tra righe con "
  "sottopicchi (919/1000) e senza (137/500), con scostamenti concentrati in <i>interval_cv</i> e "
  "<i>offset_time</i>. La causa non è ancora chiarita ed è una delle domande poste agli autori.")
h2("5.4 Attività fra i burst e fronte dei compromessi")
p("Rileggendo le tracce salvate senza nuove simulazioni (audit 1B) è emerso il dato forse più "
  "importante: le righe del training «con sottopicchi» sono per lo più <b>attività persistente</b> "
  "e non burst separati. La loro duty fraction mediana è 0,56 contro 0,068 del riferimento, e il "
  "livello tra i burst è il 37% del picco contro zero.")
fig(FIG / "R2_background_gruppi.png",
    "<i>Sintesi.</i> Duty fraction mediana per gruppo del round mirato (fonte: "
    "<i>background_summary.json</i>). I sottopicchi del training si accompagnano a un'attività "
    "di fondo circa otto volte quella del riferimento; le perturbazioni restano vicine al "
    "riferimento ma, come mostrato sopra, non ne raggiungono la forma.", max_h_cm=8)
fig(O / "audit1b_review_20261003" / "galleria_rappresentanti.png",
    "Profili ricalcolati dei rappresentanti del fronte di Pareto e della classifica di forma, a "
    "confronto con il riferimento (nero). Colori: blu training con sottopicchi, grigio senza, rosso "
    "e arancio perturbazioni σ = 0,05 e 0,10. Nessun profilo unisce decadimento lento e "
    "riverberazioni.")
h2("5.5 Verifica con dieci semi")
p("Tre vettori di parametri lungo il fronte sono stati risimulati con dieci nuove coppie di semi "
  "ciascuno, più un replay con i semi originali (33 task, tutti analizzati). Il replay restituisce "
  "tracce identiche (differenza massima 0), quindi la variabilità osservata è dovuta solo ai semi.")
table([["Vettore", "T med.", "S med.", "T&lt;1", "S&lt;1", "Entr.", "Duty", "Riv."],
       ["controllo temporale 887497", "1,374", "4,131", "0/10", "0/10", "0/10", "0,060", "0"],
       ["candidato 0018", "2,062", "2,486", "1/10", "0/10", "0/10", "0,149", "1"],
       ["candidato 0013", "4,011", "1,986", "0/10", "0/10", "0/10", "0,584", "3"],
       ["riferimento", "—", "—", "—", "—", "—", "0,068", "3"]],
      "Mediane sui dieci semi nuovi (fonte: <i>REPORT_MULTISEED.md</i>). Il riferimento è una sola "
      "registrazione, non un undicesimo seme.", widths=[4.6, 1.6, 1.6, 1.4, 1.4, 1.4, 1.4, 1.2])
fig(FIG / "R1_multiseed_tradeoff.png",
    "<i>Sintesi.</i> A sinistra: errore temporale T contro distanza di forma S per ciascun seme "
    "(cerchi), mediana (stella) e seme originale (rombo). La regione congiunta T &lt; 1, S &lt; 1 "
    "resta vuota. Il controllo 887497 aveva T = 0,32 con il seme originale ma mediana 1,37 sui semi "
    "nuovi: il buon accordo temporale era fortunato. A destra: duty fraction per seme; 0013 "
    "ottiene la forma migliore con un'attività di fondo circa nove volte quella del riferimento.")
fig(O / "multiseed_review_20261004" / "esempio_pert_c06_s010_0018.png",
    "Candidato 0018, seme rappresentativo della distanza mediana: compare struttura interna e i "
    "periodi fra i burst restano quieti, ma la salita è anticipata, il burst finisce presto e la coda "
    "manca. È il compromesso più equilibrato ed è stato scelto come centro del round locale.")
fig(O / "multiseed_review_20261004" / "galleria_seed_pert_c06_s010_0018.png",
    "Il candidato 0018 sui dieci semi nuovi (profili normalizzati contro il riferimento, in nero): "
    "il difetto morfologico (salita anticipata, fine tra 1,0 e 1,3 s) è sistematico e non dipende "
    "dal seme.")
fig(O / "multiseed_review_20261004" / "esempio_pert_c05_s005_0013.png",
    "Candidato 0013: la forma iniziale è più vicina al riferimento, ma l'attività fuori dai burst è "
    "molto alta (duty circa 0,60 contro 0,068) e i tempi peggiorano.")
h2("5.6 Round locale attorno a 0018")
p("Per capire se una piccola modifica identificabile dei parametri migliori la forma mantenendo "
  "tempi e background, il round locale cambia un parametro alla volta di ±2,5% dell'ampiezza del "
  "prior per ciascuna delle 28 dimensioni attorno a 0018 (52 varianti più il centro; 4 varianti "
  "omesse perché 0018 sta già sul limite del prior). Lo screening usa tre coppie di semi comuni "
  "(159 simulazioni); una regola dichiarata in anticipo seleziona fino a tre varianti dal fronte di "
  "Pareto su cinque assi (tempi T, forma S, area tardiva L, livello tra i burst G, duty D), poi "
  "confrontate con il centro su sette coppie di semi nuove (28 simulazioni). Il round non addestra "
  "un posterior.")
p("<b>Esecuzione</b> (job 144293, 2 h 30 min): 187 task su 187 avviati, nessun timeout né errore "
  "di preparazione. L'esito è «parziale» per un solo task di validazione con feature fuori dominio. "
  "19 delle 52 varianti non sono risultate idonee alla selezione, quasi sempre perché un seme "
  "produceva meno di tre burst accettati: attorno a 0018 la rete è vicina al limite tra regime a "
  "burst e regime quasi silente, e piccoli cambi di parametro bastano a perdere eventi.")
fig(FIG / "L1_sensibilita_oat.png",
    "<i>Sintesi</i> (da <i>per_task_screening.csv</i>). Effetto di ciascuna variante su forma S "
    "(sinistra) e tempi T (destra), come mediana delle differenze appaiate con il centro sui 3 semi "
    "di screening; valori negativi = miglioramento. La banda grigia è metà dell'intervallo "
    "interquartile del centro sui 7 semi di validazione, cioè la variabilità dovuta solo al seme. "
    "Contornati i tre selezionati per la validazione. Nota: la figura del job "
    "(<i>sensibilita_oat.png</i>) non ha legenda; lì il rosso è T e il blu è S.",
    max_h_cm=15)
p("<b>Lettura dello screening.</b> La maggior parte degli effetti sulla forma cade dentro la "
  "variabilità tra semi: con un passo del 2,5% il paesaggio attorno a 0018 è quasi piatto rispetto "
  "al rumore. Solo 16 varianti su 52 escono dalla banda, e metà di queste peggiorano la forma. Tra "
  "quelle che migliorano sia la forma sia i tempi spiccano <b>Epop.b +</b> (ΔS −0,57, ΔT −0,74), "
  "<b>Epop.v_reset +</b> (−0,57 / −0,40) e <b>Ipop.Q_gi +</b> (−0,61 / −0,33). Aumentare "
  "l'adattamento <i>b</i> è proprio la direzione suggerita dal classificatore del round mirato "
  "(§5.3); anche <i>tau_w +</i> migliora la forma (−0,55) ma peggiora i tempi (+1,13). Sono "
  "stime su tre semi, quindi indizi da verificare, non effetti dimostrati.")
p("<b>Selezione e validazione.</b> La regola a cinque assi ha scelto <i>Ipop.Q_ge −</i>, "
  "<i>Epop.tau_gi −</i> ed <i>Epop.b −</i>: varianti che in screening miglioravano soprattutto "
  "tempi, area tardiva o duty, con effetto sulla forma quasi nullo. Le varianti migliori per la "
  "forma, come <i>Epop.b +</i>, erano sul fronte ma in posizione più bassa (decima), perché "
  "penalizzate sugli assi L e D.")
table([["Configurazione", "S mediana", "T mediana", "Duty", "Decad. 90–10", "Intervallo",
        "Congiunti"],
       ["centro 0018", "2,62", "2,49", "0,146", "0,93 s", "21,7 s", "0/7"],
       ["Ipop.Q_ge −", "2,54", "3,41", "0,146", "1,00 s", "20,0 s", "0/7"],
       ["Epop.tau_gi −", "3,15", "2,64", "0,127", "1,35 s", "38,8 s", "0/7"],
       ["Epop.b −", "2,67", "2,35", "0,155", "0,95 s", "20,0 s", "0/7"],
       ["riferimento", "—", "—", "0,068", "0,78 s", "25,4 s", "—"]],
      "Validazione su 7 semi nuovi (fonte: <i>REPORT_ROUND_LOCALE0018.md</i>, §5). Nessuna "
      "configurazione è compatibile nei tempi, nella forma o in entrambi su alcun seme.",
      widths=[3.4, 1.9, 1.9, 1.5, 2.3, 2.1, 1.9])
fig(FIG / "L2_validazione_locale.png",
    "<i>Sintesi</i> (da <i>per_task_validation.csv</i>). Validazione: singoli semi (cerchi), "
    "mediana sui 7 semi (barra) e mediana dello screening (rombo). Il guadagno sui tempi di "
    "<i>Ipop.Q_ge −</i> visto in screening (T 1,48 contro 2,63 del centro) non si ripete sui semi "
    "nuovi (3,41 contro 2,49): con tre semi la selezione premia anche la fortuna. Gli unici effetti "
    "riproducibili sono sul fondo: <i>Epop.tau_gi −</i> abbassa la duty fraction su 7 semi su 7 e "
    "<i>Epop.b −</i> la alza su 7 su 7, ma entrambi di circa 0,01–0,02, lontano dallo 0,068 del "
    "riferimento.")
p("<b>Che cosa ne ricaviamo.</b> (1) Il centro 0018 sui sette semi nuovi conferma i valori della "
  "verifica multi-seme (S 2,62 contro 2,49; T 2,49 contro 2,06): il compromesso è stabile. (2) "
  "Nessuna perturbazione locale del 2,5% porta tempi e forma nella regione congiunta: il risultato "
  "è <b>negativo per questa regione e questo passo</b>. (3) Il rumore tra semi è dello stesso "
  "ordine degli effetti cercati, quindi tre semi di screening non bastano a selezionare in modo "
  "affidabile: gli effetti piccoli vanno stimati con più semi o con passi più grandi. (4) Il fondo "
  "(duty) è la grandezza meno rumorosa e risponde in modo coerente all'inibizione "
  "(<i>tau_gi</i>) e all'adattamento (<i>b</i>). (5) La regola di selezione a cinque assi ha "
  "diluito l'obiettivo morfologico: in un prossimo round conviene ordinare prima sulla forma, con "
  "tempi e fondo come vincoli. (6) La direzione «più adattamento» (<i>b +</i>, eventualmente con "
  "<i>tau_w</i>) è la candidata naturale per una verifica dedicata con 7–10 semi e passi più "
  "ampi: è stata eseguita ed è descritta in §5.8.")
p("<b>Limiti.</b> Analisi one-at-a-time: non stima interazioni tra parametri e non esplora oltre "
  "il ±2,5%. Con 7 coppie appaiate non si dichiara significatività. Il task fuori dominio e i semi "
  "con burst insufficienti restano nei denominatori. Anche altre figure del job (validazione "
  "appaiata e trade-off di selezione) usano un solo colore per tutte le curve o linee che "
  "uniscono categorie: nel report sono sostituite dalle due figure di sintesi qui sopra.", SMALL)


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



def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Serif", 8.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    if doc.page > 1:
        canvas.drawString(2.2 * cm, 1.2 * cm, "AutoMIND Demo 2 – morfologia dei burst")
        canvas.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, str(doc.page))
    canvas.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.4 * cm, rightMargin=2.4 * cm,
                  topMargin=2.2 * cm, bottomMargin=2 * cm,
                  title="Morfologia dei burst in AutoMIND – report di lavoro").build(
    story, onFirstPage=footer, onLaterPages=footer)
print(OUT, "figure:", fig_counter[0], "tabelle:", tab_counter[0])
