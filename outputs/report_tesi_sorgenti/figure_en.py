"""Genera le versioni inglesi delle figure di sintesi (fig_en/) traducendo le etichette."""
from pathlib import Path

HERE = Path(__file__).parent

COMMON = [
    ('OUT = Path(__file__).parent / "fig"', 'OUT = Path(__file__).parent / "fig_en"'),
]

SCHEMI = [
    ('"Prior\\n28 parametri\\n(AdEx, Brian2)"', '"Prior\\n28 parameters\\n(AdEx, Brian2)"'),
    ('"Simulatore\\nrete 200,1 s\\n(semi random/batch)"', '"Simulator\\nnetwork 200.1 s\\n(random/batch seeds)"'),
    ('"Rate di popolazione\\nrilevazione burst"', '"Population rate\\nburst detection"'),
    ('"Feature di sintesi\\n4 temporali (+2 forma)"', '"Summary features\\n4 temporal (+2 shape)"'),
    ('"Training set\\n1.000.000 simulazioni\\n(QC: 102.526)"', '"Training set\\n1,000,000 simulations\\n(QC: 102,526)"'),
    ('"Stima neurale\\nNSF (sbi)\\np(θ | x)"', '"Neural estimator\\nNSF (sbi)\\np(θ | x)"'),
    ('"Campioni dal\\nposterior θ ~ p(θ|x₀)"', '"Posterior\\nsamples θ ~ p(θ|x₀)"'),
    ('"Riferimento x₀\\norganoide MEA\\n64 canali"', '"Reference x₀\\norganoid MEA\\n64 channels"'),
    ('"Risimulazione\\n(PPC, più semi)"', '"Re-simulation\\n(PPC, several seeds)"'),
    ('"Confronto con x₀\\ntempi: 4 statistiche  |  forma: profilo\\nallineato al picco, coda, riverberazioni"',
     '"Comparison with x₀\\ntiming: 4 statistics  |  shape: peak-aligned\\nprofile, tail, reverberations"'),
    ('"stesse metriche su riferimento e simulazioni"', '"same metrics on reference and simulations"'),
    ('"Pipeline di inferenza simulation-based (AutoMIND Demo 2)"', '"Simulation-based inference pipeline (AutoMIND Demo 2)"'),
    ('"Domanda\\nscientifica"', '"Scientific\\nquestion"'),
    ('"Pacchetto locale\\nprotocollo dichiarato\\n+ unittest + SHA256"', '"Local package\\ndeclared protocol\\n+ unit tests + SHA256"'),
    ('"ZIP → HPC\\n(MobaXterm)\\nlancio 1 riga"', '"ZIP → HPC\\n(MobaXterm)\\none-line launch"'),
    ('"Job Slurm\\npreflight test →\\nsimulazioni → analisi"', '"Slurm job\\npreflight tests →\\nsimulations → analysis"'),
    ('"Archivio tar.gz\\nreport, figure,\\nstato, manifest"', '"tar.gz archive\\nreport, figures,\\nstatus, manifest"'),
    ('"Revisione verificata\\nnumeri ricontrollati, limiti, errori di presentazione"',
     '"Verified review\\nnumbers re-checked, limits, presentation errors"'),
    ('"nuova domanda"', '"new question"'),
    ('"fallimento al preflight:\\nnessuna simulazione sprecata"', '"preflight failure:\\nno simulation wasted"'),
    ('"Ciclo di lavoro: preparazione locale, esecuzione HPC, revisione"', '"Work cycle: local preparation, HPC execution, review"'),
]

SINTESI = [
    ('"controllo temporale 887497"', '"timing control 887497"'),
    ('"candidato 0018"', '"candidate 0018"'),
    ('"candidato 0013"', '"candidate 0013"'),
    ('"%s (10 semi nuovi)"', '"%s (10 new seeds)"'),
    ('"regione\\ncongiunta\\n(vuota)"', '"joint\\nregion\\n(empty)"'),
    ('label="mediana dei 10 semi"', 'label="median of 10 seeds"'),
    ('label="seme originale (replay)"', 'label="original seed (replay)"'),
    ('"distanza di forma S (più basso = più simile)"', '"shape distance S (lower = more similar)"'),
    ('"errore temporale massimo T"', '"maximum timing error T"'),
    ('"Compromesso tempi / forma, a parametri fissi"', '"Timing / shape trade-off at fixed parameters"'),
    ('"riferimento 0,068"', '"reference 0.068"'),
    ('"duty fraction (attività fuori burst)"', '"duty fraction (activity outside bursts)"'),
    ('"Attività fuori dai burst"', '"Activity outside bursts"'),
    ('"training\\nsenza sottopicchi"', '"training\\nwithout sub-peaks"'),
    ('"training\\ncon sottopicchi"', '"training\\nwith sub-peaks"'),
    ('"perturbazioni\\nσ = 0,05"', '"perturbations\\nσ = 0.05"'),
    ('"perturbazioni\\nσ = 0,10"', '"perturbations\\nσ = 0.10"'),
    ('.replace(".", ",")', ''),
    ('label="riferimento sperimentale (0,068)"', 'label="experimental reference (0.068)"'),
    ('"duty fraction mediana"', '"median duty fraction"'),
    ('"Round mirato: le righe con sottopicchi sono in gran parte attività persistente"',
     '"Targeted round: rows with sub-peaks are mostly persistent activity"'),
    ('"soglia S = 1"', '"threshold S = 1"'),
    ('"distanza di forma S dal riferimento"', '"shape distance S from the reference"'),
    ('"numero di task"', '"number of tasks"'),
    ('"Round mirato: distanza di forma dei %d task valutabili (minimo %.2f)"',
     '"Targeted round: shape distance of the %d evaluable tasks (minimum %.2f)"'),
    ('.replace("1.30", "1,30")', ''),
    ('"fronte di Pareto (5 punti)"', '"Pareto front (5 points)"'),
]

LOCALE = [
    ('"centro 0018"', '"centre 0018"'),
    ('label="±½ IQR fra semi del centro (7 semi)"', 'label="±½ IQR across seeds of the centre (7 seeds)"'),
    ('"Δ distanza di forma S"', '"Δ shape distance S"'),
    ('"Δ errore temporale T"', '"Δ timing error T"'),
    ('"\\n(variante − centro, mediana sui 3 semi di screening)"',
     '"\\n(variant − centre, median over the 3 screening seeds)"'),
    ('"negativo = migliora" if idx == 0 else "negativo = migliora"', '"negative = improves"'),
    ('label="passo −2,5%"', 'label="step −2.5%"'),
    ('label="passo +2,5%"', 'label="step +2.5%"'),
    ('label="selezionato per la validazione"', 'label="selected for validation"'),
    ('"Round locale 0018: sensibilità one-at-a-time (159 simulazioni di screening)"',
     '"Local round 0018: one-at-a-time sensitivity (159 screening simulations)"'),
    ('"distanza di forma S"', '"shape distance S"'),
    ('"errore temporale T"', '"timing error T"'),
    ('label="mediana in screening (3 semi)"', 'label="screening median (3 seeds)"'),
    ('label="mediana in validazione (7 semi)"', 'label="validation median (7 seeds)"'),
    ('label="soglia / riferimento"', 'label="threshold / reference"'),
    ('"Round locale 0018: validazione su 7 semi nuovi (cerchi = singoli semi)"',
     '"Local round 0018: validation on 7 new seeds (circles = single seeds)"'),
]


def run(name, table):
    source = (HERE / name).read_text(encoding="utf-8")
    for old, new in COMMON + table:
        if old not in source:
            raise SystemExit("stringa non trovata in %s: %s" % (name, old))
        source = source.replace(old, new)
    (HERE / "fig_en").mkdir(exist_ok=True)
    namespace = {"__file__": str(HERE / name), "__name__": "__main__"}
    exec(compile(source, name + "[en]", "exec"), namespace)


run("schemi.py", SCHEMI)
run("sintesi.py", SINTESI)
run("locale_fig.py", LOCALE)
print("figure inglesi in", HERE / "fig_en")
