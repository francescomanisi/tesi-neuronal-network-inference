"""Italian scientific note and HTML gallery, generated from measured results."""
from __future__ import annotations

from pathlib import Path
import html
import json


METHOD_LABELS = {
    "poisson_baseline": "Poisson, calibrazione solo Poisson",
    "poisson_broad": "Poisson, calibrazione allargata",
    "variance_hac": "Media-varianza con HAC",
}


def _fmt(value, digits=3):
    if value is None:
        return "n/d"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(row):
    return f"{100.0 * row['proportion']:.1f}% ({row['flags']}/{row['n']})"


def _wilson(row):
    return (
        f"[{100.0 * row['wilson95'][0]:.1f}%, "
        f"{100.0 * row['wilson95'][1]:.1f}%]"
    )


def _table(headers, rows):
    head = "".join(f"<th>{html.escape(str(item))}</th>" for item in headers)
    body = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(str(item))}</td>" for item in row)
        + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    lines.extend("| " + " | ".join(str(item) for item in row) + " |" for row in rows)
    return "\n".join(lines)


def scientific_note(results):
    config = results["config"]
    calibration = results["calibration"]
    null_rows = results["tests"]["null"]
    positive_rows = results["tests"]["positive"]
    known = results["known_cases"]
    subtraction = results["subtraction"]
    real = results["real"]
    methods = list(METHOD_LABELS)

    null_table = []
    for method in methods:
        for row in null_rows:
            if row["method"] == method:
                null_table.append(
                    [
                        METHOD_LABELS[method],
                        row["family"],
                        _pct(row),
                        _wilson(row),
                    ]
                )
    positive_table = []
    for method in methods:
        for row in positive_rows:
            if row["method"] == method:
                positive_table.append(
                    [
                        METHOD_LABELS[method],
                        row["family"],
                        _pct(row),
                        _wilson(row),
                        f"{row['known_pass']}/{row['known_total']}",
                    ]
                )
    def find(kind, method, family):
        source = null_rows if kind == "null" else positive_rows
        return next(
            row
            for row in source
            if row["method"] == method and row["family"] == family
        )

    strong_base = find("positive", "poisson_baseline", "strong_packet")
    strong_broad = find("positive", "poisson_broad", "strong_packet")
    strong_hac = find("positive", "variance_hac", "strong_packet")
    nb_base = find("null", "poisson_baseline", "nb_high")
    nb_broad = find("null", "poisson_broad", "nb_high")
    nb_hac = find("null", "variance_hac", "nb_high")
    cox_base = find("null", "poisson_baseline", "cox_high")
    cox_broad = find("null", "poisson_broad", "cox_high")
    cox_hac = find("null", "variance_hac", "cox_high")
    tri_hac = find("positive", "variance_hac", "triangular")
    weak = results["denoise"]["scenarios"]["weak_triangle"]["metrics"]
    strong = results["denoise"]["scenarios"]["strong_triangle"]["metrics"]
    findings = (
        "La calibrazione allargata è molto conservativa: la soglia comune è "
        f"{calibration['poisson_broad']['cutoff']:.2f}. Sulle famiglie nulle "
        f"negative-binomial ad alta media il Poisson di base segnala "
        f"{_pct(nb_base)}, l'allargato {_pct(nb_broad)}, l'HAC {_pct(nb_hac)}; "
        f"sul Cox stazionario i valori sono {_pct(cox_base)}, "
        f"{_pct(cox_broad)} e {_pct(cox_hac)}. Il costo in potenza è visibile "
        "nella probabilità che una registrazione contenga almeno un intervallo "
        f"sopra soglia per i pacchetti forti da 0.5 s: {_pct(strong_base)} con "
        f"il Poisson congelato, {_pct(strong_broad)} con l'allargato e "
        f"{_pct(strong_hac)} con l'HAC. L'HAC recupera {_pct(tri_hac)} delle "
        "registrazioni triangolari, un segnale "
        "più lento e distribuito; non è quindi una sostituzione automatica del "
        "test Poisson per le raffiche molto brevi. Le acceptances delle singole "
        "finestre iniettate sono riportate separatamente."
    )
    denoise_findings = (
        "Sul triangolo debole la media mobile riduce l'RMSE ma attenua il picco "
        f"a {_fmt(weak['moving_average']['peak_ratio']['mean'])}, con eccesso "
        f"integrato {_fmt(weak['moving_average']['integrated_excess_ratio']['mean'])}; "
        "Anscombe-Haar lascia un picco "
        f"{_fmt(weak['anscombe_haar']['peak_ratio']['mean'])} e un eccesso "
        f"{_fmt(weak['anscombe_haar']['integrated_excess_ratio']['mean'])}, con "
        f"bias {_fmt(weak['anscombe_haar']['bias']['mean'])} conteggi/bin. Sul "
        "triangolo forte la media mobile conserva "
        f"{_fmt(strong['moving_average']['peak_ratio']['mean'])} del picco; "
        "Anscombe-Haar ne conserva "
        f"{_fmt(strong['anscombe_haar']['peak_ratio']['mean'])}. Il guadagno in "
        "RMSE non è quindi un guadagno automatico in ampiezza o durata."
    )
    calibration_table = []
    for method in methods:
        for row in calibration[method]["families"]:
            calibration_table.append(
                [
                    METHOD_LABELS[method],
                    row["family"],
                    row["n"],
                    _fmt(row["cutoff"]),
                    row["rank_one_based"],
                ]
            )
        calibration_table.append(
            [
                METHOD_LABELS[method],
                "soglia comune (massimo)",
                calibration[method]["n"],
                _fmt(calibration[method]["cutoff"]),
                "-",
            ]
        )
    known_table = []
    for row in known:
        known_table.append(
            [
                row["case"],
                _fmt(row["max_poisson"], 2),
                "sì" if row["poisson_baseline_flag"] else "no",
                "sì" if row["poisson_broad_flag"] else "no",
                _fmt(row["max_variance"], 2),
                "sì" if row["variance_flag"] else "no",
                row["known_windows"],
            ]
        )
    real_table = []
    for row in real:
        real_table.append(
            [
                row["target"],
                row["n_spikes"],
                _fmt(row["max_poisson"], 2),
                "sì" if row["poisson_baseline_flag"] else "no",
                "sì" if row["poisson_broad_flag"] else "no",
                _fmt(row["max_variance"], 2),
                "sì" if row["variance_flag"] else "no",
                f"{row['best_poisson']['start_s']:.1f}–{row['best_poisson']['end_s']:.1f} s",
            ]
        )

    text = f"""# Rumore di Poisson, varianza e burst: studio di fattibilità

Data: 20 ottobre 2026. Codice: `studio_rumore_burst_v1`. Configurazione congelata
prima dell'esecuzione; nessun dato reale è stato usato per addestrare o calibrare
le soglie.

## Risposta breve

La rimozione letterale di un processo di Poisson indipendente non è un denoiser.
Per `C` e `P` indipendenti con la stessa media, `Var(C-P)=Var(C)+Var(P)`: la
varianza raddoppia. Sottrarre soltanto la media attesa, `C-E[P]`, centra la traccia
ma lascia la stessa varianza di `C`. Un clipping a zero dei residui negativi
introduce inoltre una distorsione positiva. I numeri di questo run:

| quantità | valore |
|---|---:|
| media per bin | {_fmt(subtraction['mean_per_bin'])} |
| varianza grezza | {_fmt(subtraction['raw_variance'])} |
| varianza centrata | {_fmt(subtraction['mean_centered_variance'])} |
| varianza di C-P indipendente | {_fmt(subtraction['independent_subtraction_variance'])} |
| varianza teorica di C-P | {_fmt(subtraction['expected_independent_subtraction_variance'])} |
| media di max(C-P,0) | {_fmt(subtraction['mean_clipped_difference'])} |

La strada numericamente sensata è stimare una media locale e chiedere se la sua
salita è compatibile con la variabilità del fondo. Il denoiser è un esperimento
separato di ricostruzione dell'intensità: il suo output è un numero reale, non un
conteggio di Poisson.

## Modello e scansione

I tempi di spike sono aggregati in bin da {config['dt_s']} s. Per una finestra di
`m` bin e un fianco di `B={int(round(config['flank_s']/config['dt_s']))}` bin:

```text
D(c,b;m,B) = 2[c log(c/e_c) + b log(b/e_b)]
e_c = (c+b)m/(m+B),   e_b = (c+b)B/(m+B)
S_P = min(D(c,l;m,B), D(c,r;m,B)),  zero se c/m <= l/B o c/m <= r/B
```

dove `c` è il conteggio della finestra e `l`,`r` quelli dei fianchi sinistro e
destro. La statistica finale è il massimo di `S_P` su tutte le posizioni e su
tutte le durate {config['widths_s']} s. Un guard fisso di {config['guard_s']} s
separa finestra e fianchi. Un intervallo è testabile solo se sono disponibili
5 s di fianco e {config['guard_s']} s di guard da entrambi i lati: servono
quindi 5.2 s più la larghezza candidata. I bordi corrispondenti restano
censurati.

La soglia è il quantile empirico del massimo per registrazione completa, non un
p-value di una finestra scelta dopo aver visto il picco. Il livello nominale è
`alpha={config['alpha']}` per una registrazione di 120 s. Le calibrazioni usano
{config['calibration_replicates']} replicati per famiglia; i test usano
{config['test_replicates']} semi disgiunti.

### Contrasto media-varianza

Per ogni finestra si stima la varianza dei conteggi attorno alla propria media.
La varianza della media contiene un termine HAC di Bartlett, con banda massima
di {config['variance']['hac_bandwidth_s']} s e limitata ai dati disponibili:

```text
Var(mean) = [gamma_0 + 2 sum_k (1-k/(L+1)) gamma_k] / m
Var(mean) >= max(var_campionaria, media)/m
z = (mean_finestra - mean_fianco) / sqrt(V_finestra + V_fianco)
S_V = min(z_sinistra, z_destra)
```

Per una finestra di un solo bin non esiste una varianza interna: si usa la
varianza dei bin nei due fianchi, con pavimento poissoniano. Questa è una
regolarizzazione empirica, non una garanzia MFT o HSMUCE. La covarianza fra
finestra e fianchi non è automaticamente inclusa; le famiglie correlate lo
mettono alla prova.

Nei dati reali il fondo comprende spike spontanei e variabilità biologica oltre
alla fluttuazione di conteggio. La parola "rumore di Poisson" descrive la
variabilità stocastica dei conteggi, non un processo indipendente da sottrarre
alla registrazione.

## Calibrazione

Metodo 1 usa la stessa statistica Poisson del precedente studio, ma con il nuovo
guard di {config['guard_s']} s e nuovi semi di calibrazione (399 per famiglia);
non riproduce il vecchio q=15.72 con guard 0. Metodi 2 e 3: la stessa famiglia allargata comprende
Poisson a media 0.6 e 18 conteggi/bin, negative-binomial a media costante,
Cox stazionario correlato, deriva lineare e cambio permanente. La soglia comune
è il massimo dei quantili 95% per famiglia.

{_markdown_table(['metodo','famiglia','n','soglia','rango 1-based'], calibration_table)}

## Risultati su famiglie nulle

La colonna è la probabilità che una registrazione di 120 s abbia almeno una
finestra sopra soglia. Gli intervalli sono Wilson al 95%.

{_markdown_table(['metodo','famiglia','qualsiasi flag','IC Wilson 95%'], null_table)}

Il livello `adversarial_correlated_variance` è fuori dalla famiglia di
calibrazione per costruzione: serve a mostrare la rottura, non a stimare una
nuova soglia dopo aver visto il risultato.

La coda dominante della calibrazione allargata è il Cox stazionario con
`sigma={config['nuisance_spec']['cox_high']['sigma']}` e
`tau={config['nuisance_spec']['cox_high']['tau_s']} s`: il suo quantile 95% è
la ragione principale della soglia alta. Non è una soglia "universale"; è il
prezzo esplicito di includere escursioni correlate lente nella famiglia nulla.

## Risultati su eventi noti

La colonna "registrazioni con qualsiasi flag" non è sensibilità per singolo
evento. La colonna "finestre note passanti" è l'acceptance delle finestre
iniettate, non precisione/recall né conteggio di burst segmentati.

{_markdown_table(['metodo','famiglia','registrazioni con qualsiasi flag','IC Wilson 95%','finestre note passanti'], positive_table)}

{findings}

## Casi diagnostici

{_markdown_table(['caso','max Poisson','flag base','flag allargata','max z HAC','flag HAC','finestre note'], known_table)}

## Dati reali esplorativi

Sono i primi 120 s delle due finestre spike locali, conteggiati direttamente.
Il conteggio `spike` nella tabella si riferisce all'intera finestra NPZ da
200.1 s; l'analisi formale usa i primi 120 s.
Nessuna verità latente e nessuna nuova annotazione indipendente sono disponibili:
le curve sono evidenza esplorativa, non accuratezza.

{_markdown_table(['target','spike NPZ','max Poisson','flag base','flag allargata','max z HAC','flag HAC','miglior intervallo'], real_table)}

## Denoising

La trasformata di Anscombe `y=2 sqrt(K+3/8)` è approssimata; l'inversa usa una
tabella monotonica di `E[2 sqrt(K+3/8)|lambda]` fino a lambda=1000 e un ramo
asintotico con correzione di continuità oltre l'estremo. La Haar ha due livelli:
la soglia fissa {config['denoise']['haar_threshold']} è applicata SOLO ai
coefficienti di dettaglio, mentre l'approssimazione/DC resta invariata.
Quattro cicli di media e clipping finale a zero. La media mobile usa una
finestra fissa di {config['denoise']['moving_average_s']} s.
Un test esplicito verifica che una costante trasformata non venga ridotta
dalla soglia dell'approssimazione; la piccola differenza residua fra la
trasformata di stabilizzazione e la sua inversa di media non viene chiamata
inversa non distorta dell'intero stimatore filtrato.

Le metriche sono calcolate su verità latente sintetica: RMSE e bias in
conteggi/bin, rapporto del picco, rapporto dell'eccesso integrato, frazione
negativa e RMSE al bordo. Durata e anticipo del fronte sono riportati solo per
eventi triangolari isolati, con soglia al 50% dell'eccesso, entro ±3 s dal
supporto della verità; si considera il componente che contiene il picco, e
componenti multipli danno `n/d`. Il passo `dt` è quello configurato. Un forte
smoothing può attenuare un burst debole: i casi falliti sono conservati.

{denoise_findings}

## HPC A11

Il replay non è stato eseguito localmente. Il pacchetto HPC usa il file grezzo
con path e SHA-256 congelati, richiede il manifest delle soglie
`HPC_THRESHOLDS.json`, analizza il crop [80,200) s (120 s) e mantiene il target
[160,180) s in una vista con tempi assoluti. La fixture
`figures/hpc_crop_synthetic_fixture.png` è esplicitamente sintetica e serve solo
a verificare il mapping del crop; non è un'osservazione A11. Il job Slurm
conserva log e archivio anche in caso di fallimento.

## Limiti e decisioni aperte

1. La soglia è calibrata su 120 s; applicarla a registrazioni più lunghe
   cambierebbe il livello di errore.
2. Le famiglie Cox e la negative-binomial sono benchmark generativi con
   definizioni esplicite, non classificazioni biologiche.
3. Le gobbe lente e l'attività persistente restano regimi ambigui.
4. Il test su finestre iniettate non sostituisce una segmentazione con matching
   uno-a-uno.
5. A11 grezzo non è disponibile localmente. I plateau "A11-like" sono toy. Il
   replay HPC è pendente e deve verificare path, SHA-256, 200 unità eccitatorie
   native, durata 200.1 s, crop [80,200) s e target [160,180) s prima di
   produrre qualunque risultato.
6. Non è stato usato SciPy, matplotlib, rete, installazione di pacchetti,
   training o submission remota.

## Fonti primarie

- Frick, Munk, Sieling, *Multiscale Change-Point Inference*:
  https://arxiv.org/abs/1301.7212
- Pein, Sieling, Munk:
  https://arxiv.org/abs/1505.04898
- Messer et al.:
  https://arxiv.org/abs/1512.00319
- Makitalo, Foi, inversa di Anscombe:
  https://webpages.tuni.fi/foi/papers/LNLA2009-AnscombeInverse.pdf
- Makitalo, Foi, pubblicazione:
  https://researchportal.tuni.fi/en/publications/optimal-inversion-of-the-anscombe-transformation-in-low-count-poi/

Le fonti sono riferimenti metodologici; non validano questo prototipo sui dati
biologici.
"""
    return text


def html_gallery(results, figures):
    config = results["config"]
    calibration = results["calibration"]
    null_rows = results["tests"]["null"]
    positive_rows = results["tests"]["positive"]
    known = results["known_cases"]
    real = results["real"]
    denoise = results["denoise"]["scenarios"]

    calibration_rows = []
    for method, values in calibration.items():
        for row in values["families"]:
            calibration_rows.append(
                [
                    METHOD_LABELS[method],
                    row["family"],
                    row["n"],
                    _fmt(row["cutoff"]),
                ]
            )
    null_table_rows = [
        [METHOD_LABELS[row["method"]], row["family"], _pct(row), _wilson(row)]
        for row in null_rows
    ]
    positive_table_rows = [
        [
            METHOD_LABELS[row["method"]],
            row["family"],
            _pct(row),
            _wilson(row),
            f"{row['known_pass']}/{row['known_total']}",
        ]
        for row in positive_rows
    ]
    real_table_rows = [
        [
            row["target"],
            row["n_spikes"],
            _fmt(row["max_poisson"], 2),
            "sì" if row["poisson_baseline_flag"] else "no",
            "sì" if row["poisson_broad_flag"] else "no",
            _fmt(row["max_variance"], 2),
            "sì" if row["variance_flag"] else "no",
        ]
        for row in real
    ]
    known_table_rows = [
        [
            row["case"],
            _fmt(row["max_poisson"], 2),
            "sì" if row["poisson_baseline_flag"] else "no",
            "sì" if row["poisson_broad_flag"] else "no",
            _fmt(row["max_variance"], 2),
            "sì" if row["variance_flag"] else "no",
        ]
        for row in known
    ]
    denoise_rows = []
    for scenario, payload in denoise.items():
        for method in ("raw", "moving_average", "anscombe_haar"):
            metrics = payload["metrics"][method]
            denoise_rows.append(
                [
                    scenario,
                    method,
                    _fmt(metrics["rmse"]["mean"]),
                    _fmt(metrics["bias"]["mean"]),
                    _fmt(metrics["peak_ratio"]["mean"]),
                    _fmt(metrics["integrated_excess_ratio"]["mean"]),
                ]
            )
    def find_row(kind, method, family):
        source = null_rows if kind == "null" else positive_rows
        return next(
            row
            for row in source
            if row["method"] == method and row["family"] == family
        )

    strong_base = find_row("positive", "poisson_baseline", "strong_packet")
    strong_broad = find_row("positive", "poisson_broad", "strong_packet")
    strong_hac = find_row("positive", "variance_hac", "strong_packet")
    nb_base = find_row("null", "poisson_baseline", "nb_high")
    nb_hac = find_row("null", "variance_hac", "nb_high")
    cox_base = find_row("null", "poisson_baseline", "cox_high")
    cox_broad = find_row("null", "poisson_broad", "cox_high")
    cox_hac = find_row("null", "variance_hac", "cox_high")
    finding_html = (
        "Sintesi: la probabilità che una registrazione contenga almeno un "
        "intervallo sopra soglia per i pacchetti forti è "
        f"{_pct(strong_base)} dei casi; la calibrazione allargata scende a "
        f"{_pct(strong_broad)} e l'HAC a {_pct(strong_hac)}. Sul fondo "
        f"negative-binomial il Poisson di base segnala {_pct(nb_base)} e "
        f"l'HAC {_pct(nb_hac)}; sul Cox il Poisson allargato segnala "
        f"{_pct(cox_broad)} e l'HAC {_pct(cox_hac)}, mentre il Poisson di base "
        f"{_pct(cox_base)}. La soglia allargata è quindi molto conservativa e "
        "non va presentata come un guadagno di sensibilità. Le finestre note "
        "passanti sono riportate separatamente."
    )
    cards = []
    for target, filename, caption in figures["real"]:
        cards.append(
            f'<section><h2>{html.escape(target)}</h2>'
            f'<p>{html.escape(caption)}</p>'
            f'<img loading="lazy" src="{html.escape(filename)}" alt="{html.escape(target)}">'
            "</section>"
        )
    for title, filename, caption in figures["cases"]:
        cards.append(
            f"<section><h2>{html.escape(title)}</h2>"
            f"<p>{html.escape(caption)}</p>"
            f'<img loading="lazy" src="{html.escape(filename)}" alt="{html.escape(title)}">'
            "</section>"
        )
    denoise_cards = "".join(
        f"<section><h2>{html.escape(title)}</h2>"
        f"<p>{html.escape(caption)}</p>"
        f'<img loading="lazy" src="{html.escape(filename)}" alt="{html.escape(title)}">'
        "</section>"
        for title, filename, caption in figures["denoise"]
    )
    subtraction_card = (
        "<section><h2>Sottrazione e centratura</h2>"
        "<p>Controllo negativo numerico: la sottrazione indipendente aumenta la varianza; "
        "il clipping dei residui negativi introduce bias positivo.</p>"
        f'<img loading="lazy" src="{html.escape(figures["subtraction"])}" alt="sottrazione">'
        "</section>"
    )
    doc = f"""<!doctype html>
<html lang="it"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rumore di Poisson e burst: fattibilità</title>
<style>
body{{font:16px/1.55 system-ui,Segoe UI,sans-serif;background:#f3f6f8;color:#1f2b33;margin:0}}
main{{max-width:1320px;margin:auto;padding:24px}}
header,section{{background:white;border:1px solid #d7e0e5;border-radius:8px;padding:22px;margin:0 0 20px}}
h1{{font-size:30px;margin:0 0 10px}} h2{{font-size:21px;margin:0 0 8px}} h3{{font-size:17px}}
table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px}}
th,td{{border:1px solid #ccd7dd;padding:7px 9px;text-align:left;vertical-align:top}}
th{{background:#edf2f5}} img{{width:100%;height:auto;border:1px solid #d7e0e5;margin-top:10px}}
a{{color:#176f9b}} .note{{background:#fff4dc;border:1px solid #e7c77b;padding:12px;border-radius:6px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}} @media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body><main>
<header>
<h1>Rumore di Poisson e burst: cosa aiuta davvero</h1>
<p><strong>Studio locale esplorativo, non un rilevatore validato.</strong> La domanda è se la salita locale della media sia distinguibile dalla variabilità del fondo. I conteggi sono aggregati in bin da {config['dt_s']} s; ogni finestra deve superare sia il fianco sinistro sia quello destro.</p>
<p>La sottrazione di un Poisson indipendente <em>aumenta</em> la varianza. La centratura sulla media attesa toglie l'offset ma lascia la stessa varianza. La ricostruzione dell'intensità tramite Anscombe-Haar è un ramo separato, non un conteggio di Poisson.</p>
<p class="note">Soglie congelate prima del test: {config['calibration_replicates']} replicati di calibrazione per famiglia, {config['test_replicates']} replicati di test. Alpha nominale {config['alpha']} per registrazione completa di 120 s. I plateau A11-like sono toy, non un retest di A11.</p>
<p>{finding_html}</p>
<p><a href="NOTA_SCIENTIFICA.md">Nota scientifica completa</a> · <a href="RESULTS.json">Risultati JSON</a> · <a href="calibration.csv">Calibrazione CSV</a> · <a href="family_results.csv">Famiglie CSV</a> · <a href="SOURCE_MANIFEST.json">Manifesto sorgenti</a></p>
</header>
<section><h2>Calibrazione</h2>
{_table(['metodo','famiglia','n','soglia'], calibration_rows)}
<p>La soglia comune è il massimo dei quantili 95% per famiglia; è quindi conservativa per le famiglie con coda più corta.</p></section>
<section><h2>Nulle e casi difficili</h2>
{_table(['metodo','famiglia','qualsiasi flag','IC Wilson 95%'], null_table_rows)}
<p>Il caso <code>adversarial_correlated_variance</code> è fuori famiglia: misura una rottura attesa, non una nuova calibrazione.</p></section>
<section><h2>Eventi noti</h2>
{_table(['metodo','famiglia','registrazioni con qualsiasi flag','IC Wilson 95%','finestre note passanti'], positive_table_rows)}
<p>La prima colonna riguarda registrazioni complete, non singoli eventi. Il conteggio delle finestre note non è precisione/recall e non è una segmentazione one-to-one.</p></section>
<section><h2>Dati reali: solo evidenza esplorativa</h2>
<p>Il conteggio spike si riferisce all'intera finestra NPZ da 200.1 s; l'analisi formale usa i primi 120 s.</p>
{_table(['target','spike NPZ','max Poisson','flag base','flag allargata','max z HAC','flag HAC'], real_table_rows)}
<p>Nessuna verità latente o nuova etichetta indipendente è disponibile sui dati reali; non viene riportata accuratezza o CV.</p></section>
<section><h2>Casi diagnostici</h2>
{_table(['caso','max Poisson','flag base','flag allargata','max z HAC','flag HAC'], known_table_rows)}</section>
<section><h2>Denoising: RMSE e distorsione</h2>
{_table(['scenario','metodo','RMSE','bias','picco','eccesso integrato'], denoise_rows)}
</section>
<section><h2>Galleria dei dati reali</h2>
<p>I pannelli mostrano conteggi, media mobile, Anscombe-Haar, deviance Poisson e z HAC. La linea verticale verde è la finestra di punteggio massimo, non un evento segmentato.</p>
</section>
{''.join(cards)}
<section><h2>Denoising: esempi e fallimenti</h2><p>Ogni figura mostra un replicato e le metriche aggregate dei 100 replicati.</p></section>
{denoise_cards}
{subtraction_card}
<section><h2>HPC pendente</h2>
<p>Il replay A11 reale è nel pacchetto HPC. Usa il crop analitico [80,200) s e il target [160,180) s, verifica il file grezzo, il suo SHA-256, le 200 unità eccitatorie native e richiede i cutoff in <code>HPC_THRESHOLDS.json</code>. Se il file manca o cambia, il job si ferma; non sostituisce mai i toy.</p>
<p>La figura seguente è una fixture sintetica per verificare il mapping dei tempi, non un risultato A11.</p>
<img loading="lazy" src="{html.escape(figures['hpc'][1])}" alt="fixture sintetica crop HPC">
</section>
</main></body></html>"""
    return doc


def write_reports(out, results, figures):
    out = Path(out)
    (out / "NOTA_SCIENTIFICA.md").write_text(scientific_note(results), encoding="utf-8")
    (out / "APRI_QUI.html").write_text(html_gallery(results, figures), encoding="utf-8")
