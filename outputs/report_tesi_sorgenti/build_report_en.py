"""Thesis-style work report (English): AutoMIND Demo 2, burst morphology."""
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

HERE = Path(__file__).parent
FIG = HERE / "fig_en"
O = Path(r"C:\Users\franc\Documents\Codex\2026-09-18\ti\outputs")
T = Path(r"C:\Users\franc\AppData\Local\Temp\claude")
OUT = O / "Thesis_report_AutoMIND_burst_morphology_EN.pdf"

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
                     spaceBefore=3, spaceAfter=12)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=9.5, leading=12.5)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=9, leading=11, alignment=0, spaceAfter=0)
BULLET = ParagraphStyle("bullet", parent=BODY, alignment=0, leftIndent=12, bulletIndent=0)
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
        Paragraph("<b>Figure %d.</b> %s" % (fig_counter[0], caption), CAP)]))


def table(rows, caption, widths=None):
    data = [[Paragraph(str(c), CELL) for c in row] for row in rows]
    t = Table(data, colWidths=[w * cm for w in widths] if widths else None, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ecf3"))]))
    tab_counter[0] += 1
    story.append(KeepTogether([
        Paragraph("<b>Table %d.</b> %s" % (tab_counter[0], caption), CAP), t, Spacer(1, 10)]))


SYN = "<i>Synthesis.</i> "

# ------------------------------------------------------------------ title page
story += [Spacer(1, 5 * cm),
          Paragraph("Burst morphology and simulation-based inference in AutoMIND", TITLE),
          Spacer(1, 0.6 * cm),
          Paragraph("Demo 2: why the posterior reproduces the timing but not the shape of "
                    "bursts, and what we learned", SUB),
          Spacer(1, 1.5 * cm),
          Paragraph("Work report for the Master's thesis<br/>"
                    "University of Modena and Reggio Emilia<br/>"
                    "period covered: 18 September – 4 October 2026", SUB),
          Spacer(1, 3 * cm),
          Paragraph("Working document. Numbers come from the HPC job reports and from the "
                    "verified reviews archived in the project. Figures without further notes "
                    "were produced by the analysis packages and keep their original Italian "
                    "labels; figures marked «Synthesis» were rebuilt for this report from data "
                    "already saved, without new simulations.", SMALL)]

# ------------------------------------------------------------------ summary
h1("Summary")
p("AutoMIND provides a neural posterior (neural spline flow, <i>sbi</i> library) that, from four "
  "temporal burst statistics (mean interval, its variability, width, offset), returns the 28 "
  "parameters of a network of AdEx neurons simulated with Brian2. On the Demo 2 organoid MEA "
  "recording, the sampled circuits reproduce the <b>timing</b> of the bursts well but not their "
  "<b>shape</b>: the reference has a sharp peak, a shoulder, reverberations at about 2 Hz and a "
  "slow tail, whereas the simulations almost always produce plateau bursts with an abrupt end.")
p("This report describes a systematic investigation of that discrepancy, carried out in three "
  "phases. <b>Phase 1</b> (18–22 September): search without retraining, in the official "
  "posterior, in the prior and locally around the best circuits, with a joint timing-shape "
  "compatibility criterion; none of 583 archived simulations is compatible. <b>Phase 2</b> "
  "(25 September – 1 October): a posterior also conditioned on two shape features, its "
  "posterior predictive check (PPC), alignment with the authors' recipe, and a check of the "
  "power spectrum as possible conditioning. <b>Phase 3</b> (2–4 October): diagnosis of the "
  "causes. The MEA measurement does not explain the gap; 98.3% of the training simulations have "
  "no sub-peaks; in 2000 targeted re-simulations no configuration is close in both timing and "
  "shape, and the most similar shape appears only with persistent activity between bursts. A "
  "ten-seed check confirms that these trade-offs are systematic and not due to the seed.")
p("The provisional conclusion is that, with the current prior and features, the timing and the "
  "morphology of the reference are in <b>conflict</b> in the explored regions, and that the "
  "adaptation parameters (<i>b</i>, <i>tau_w</i>) are the main candidates to explain it. A local "
  "one-at-a-time sensitivity analysis (187 simulations) around the best compromise found no "
  "2.5% perturbation that resolves the conflict: the effects on shape are of the same order as "
  "the seed-to-seed noise, and the only direction promising for both shape and timing is an "
  "increase in adaptation (<i>b</i>), to be verified with more seeds. Specific questions have "
  "been sent to the AutoMIND authors.")

# ------------------------------------------------------------------ 1
h1("1. Problem and aim")
p("Simulation-based inference (SBI) estimates the distribution of simulator parameters that "
  "are compatible with an observation when the likelihood cannot be computed. In AutoMIND the "
  "simulator is a network of excitatory and inhibitory AdEx neurons; each simulation lasts "
  "200.1 s, and bursts and their summary statistics are extracted from the population rate. A "
  "normalizing flow trained on one million simulations approximates p(θ | x); given the vector "
  "x₀ of the recording, circuits are sampled and re-simulated to check that they actually "
  "reproduce the observation (posterior predictive check, PPC).")
fig(FIG / "S1_pipeline_sbi.png",
    SYN + "Inference pipeline used throughout the work. The final comparison applies the same "
    "analysis functions to the reference and to the simulations: timing through the four "
    "official statistics, shape through the peak-aligned burst profile.", width_cm=14.5)
p("The thesis question is therefore: <b>can the model, with this prior, produce bursts with the "
  "morphology of the reference? If so, why does the posterior not find them; if not, what is "
  "missing?</b> There are three kinds of possible answers, which the work tried to separate: a "
  "<i>measurement</i> problem (64 MEA channels versus the whole simulated network), an "
  "<i>information</i> problem (the conditioning features do not describe the shape), or a limit "
  "of the <i>model/prior</i> (the shape does not exist, or is extremely rare, in parameter "
  "space).")
fig(O / "handoff_automind" / "figures" / "target_riferimento.png",
    "Population rate of the Demo 2 reference recording (64 channels, 250 s) with the nine peaks "
    "found by the AutoMIND detector. Sub-peaks and a slow tail follow every peak.")

# ------------------------------------------------------------------ 2
h1("2. Methods and workflow")
h2("2.1 Measures")
bullets([
    "<b>Official temporal statistics</b>: <i>burst_interval_mean</i>, <i>burst_interval_cv</i>, "
    "<i>burst_width_mean</i>, <i>burst_offset_time_mean</i>, computed with AutoMIND's "
    "<i>compute_summary_features</i>. The recomputed reference matches the notebook within 1e-4 "
    "(IBI 24.39 s; CV 0.201; width 1.524 s; offset 1.421 s).",
    "<b>Burst profile</b>: epochs from −1 to +3 s aligned to the peak, baseline from −1 to "
    "−0.5 s, quality control on the amplitude above baseline; raw and peak-normalized median "
    "profile. From it, the <b>shape RMSE</b> and dedicated measures: occupancy80 (fraction of "
    "the first second above 80% of the peak), late-area fraction (1–3 s), 90–10% decay, 10–90% "
    "rise, reverberations (maxima between 0.6 and 2.5 s).",
    "<b>Timing error T</b>: maximum of the normalized errors of the four statistics (scales "
    "fixed before the runs). <b>Shape distance S</b>: equal-weight distance over the "
    "morphological features. Descriptive thresholds declared in advance: T &lt; 1 and S &lt; 1.",
    "<b>Background</b>: <i>duty fraction</i> (fraction of the trace that is active) and median "
    "level between bursts relative to the peak; the reference has duty 0.068 and zero gap level.",
])
h2("2.2 Protocol principles")
p("Every experiment was prepared as a package with a protocol written <i>before</i> execution: "
  "question, sample, seeds, metrics and thresholds. The rules adopted after the first mistakes "
  "are: no silent exclusion (every planned task stays in the denominator with its state), "
  "selection frozen before checking on new seeds, scientific sources reused byte for byte and "
  "verified with SHA256, fail-closed behaviour when an input does not match, and an explicit "
  "distinction between scientific outcomes and technical failures (timeouts, early stops, "
  "missing traces).")
fig(FIG / "S2_ciclo_hpc.png",
    SYN + "Work cycle. The package is tested locally, uploaded to the HPC and launched with a "
    "single line; the job re-runs the tests before simulating, so a code error stops before "
    "consuming hours of compute (this happened, for instance, at the first launch of the local "
    "round). The resulting archive is then reviewed by re-checking the numbers.")

# ------------------------------------------------------------------ 3
h1("3. Phase 1 – Search without retraining")
h2("3.1 Demo 2 benchmark")
p("The first step was to reproduce Demo 2 as published: 20 candidates from the official "
  "posterior (high-density selection, ×200 oversampling), each simulated for 200.1 s and "
  "ranked by the L1 distance on the logs of the four features. Only 7 of 20 candidates were "
  "evaluable (11 with no detected bursts, 2 stopped early), in line with what the authors "
  "report. The best one, candidate 1 (distance 0.142), deviates by 12% on the mean interval "
  "and by less than 5% on width and offset: <b>the timing is reproduced</b>. The shape is not: "
  "simulated peaks reach about 200 versus about 550 in the reference, and the burst is a "
  "rectangle.")
fig(O / "analisi_benchmark_demo2_20260920" / "report_hpc" / "figures" / "candidate_001.png",
    "Demo 2 benchmark (job 142465): raster and rate of the best candidate on the four temporal "
    "statistics (left) compared with the reference (right), same scale. Timing matches; burst "
    "height and shape do not.")
h2("3.2 Morphological diagnostics")
p("For the 7 evaluable circuits, without new simulations, the peak-aligned median profile was "
  "computed with the same binning (1 ms) and smoothing (5 ms) for reference and models. "
  "Harmonization changes the reference height by only 1.1%, so preprocessing is not the cause. "
  "Simulated heights range from −64% to −2% of the reference, but the shape RMSE stays between "
  "0.31 and 0.39 in every case: even candidate 3, as tall as the reference, is a plateau.")
table([["Circuit", "Median height", "Height deviation", "Shape RMSE"],
       ["Reference", "558.3", "—", "—"],
       ["Cand. 1", "202.2", "−63.8%", "0.347"],
       ["Cand. 3", "545.9", "−2.2%", "0.344"],
       ["Cand. 13", "352.3", "−36.9%", "0.311"],
       ["Cand. 17", "500.0", "−10.4%", "0.357"]],
      "Morphological diagnostics of the benchmark (excerpt; source: "
      "<i>analisi_morfologia_20260921</i>).", widths=[4, 3.5, 3.5, 3])
fig(O / "analisi_morfologia_20260921" / "report_morfologia" / "figures" /
    "candidate_001_harmonized.png",
    "Peak-aligned median burst profile: reference (black, interquartile band) and candidate 1 "
    "(blue); absolute rate on the left, normalized on the right. The simulation is a plateau "
    "that drops at about 1.5 s; the reference has a sharp peak, reverberations and a tail.")
fig(O / "analisi_morfologia_20260921" / "report_morfologia" / "figures" /
    "candidate_003_harmonized.png",
    "Candidate 3: at equal height (−2.2%) the profile is still a plateau. The problem is not the "
    "scale but the internal dynamics of the burst.", max_h_cm=9)
h2("3.3 Wider posterior, prior and local search")
p("Three successive searches widened the explored space, always with frozen selection and "
  "checks on new seeds. (i) <b>100 circuits from the posterior</b> (50 ordinary, 50 "
  "high-density; 118 simulations): the height can be matched (hd_018, almost zero deviation) "
  "but the shape score stays above 3, i.e. RMSE &gt; 0.3. (ii) <b>200 circuits from the prior</b> "
  "(221 simulations): only 16 evaluable (8%), with 132 early stops; the best for shape, "
  "prior_108, has RMSE 0.263 but a short burst without a tail and very distant timing. This "
  "search also exposed a flaw of the metric: tonic regimes such as prior_045, with bursts barely "
  "above a high baseline, give huge RMSE values after normalization, which led to an epoch "
  "quality control. (iii) <b>Local search</b> around three promising circuits (224 "
  "simulations): the reference occupancy is matched (0.106 versus 0.114), but the late-area "
  "fraction stays at zero.")
fig(O / "analisi_rianalisi_20260921" / "report_rianalisi" / "figures" / "prior_045.png",
    "Pathological case for normalization (prior_045): tonic activity with short interruptions; "
    "bursts barely exceed the baseline, so the normalized profile blows up. It motivated the "
    "epoch quality control (amplitude ≥ 5% of the peak and ≥ 5 MAD).", max_h_cm=8)
fig(O / "analisi_mirata_20260921" / "report_mirata" / "figures" /
    "local_prior_187_042_seed930001.png",
    "Best result of the local search (local_prior_187_042, verification seed): the initial phase "
    "of the burst resembles the reference, but after about 0.15 s the activity dies out and the "
    "tail is missing.", max_h_cm=8)
h2("3.4 Joint evaluation and decision")
p("The 583 archived simulations were re-analysed with a joint, non-compensatory criterion: "
  "timing within a factor of 1.25 and |ΔCV| ≤ 0.10, and shape within empirical limits built from "
  "the 7 reference bursts (normalized levels in 8 windows, rise, occupancy, cumulative area, "
  "t50/t90). <b>No simulation was compatible</b> (230 incompatible, 181 inconclusive, 172 "
  "censored), and the result does not change with stricter or looser limits. A leave-one-out "
  "check on the reference accepts 4 of its 7 bursts, so the criterion is not unreasonably "
  "strict. The recorded decision was to stop the search and check the training dataset.")
fig(O / "analisi_finale_20260922" / "report_finale" / "figures" / "benchmark__001.png",
    "Final joint evaluation for candidate 1: accepted bursts, median profile, normalized levels in "
    "the 8 time windows (blue) against the empirical limits of the reference (black), and "
    "cumulative area. The case is classified <i>not_jointly_compatible</i>.")
p("<b>Limit of this phase.</b> The analysis is retrospective on the available simulations and "
  "the reference has few bursts; the negative result does not prove that the model cannot "
  "produce that shape, but shows that it is not found by searching near the right timing.")

# ------------------------------------------------------------------ 4
h1("4. Phase 2 – Conditioning on shape as well")
p("The natural step after Phase 1 was to give the posterior information about shape. Besides "
  "the four temporal statistics, the official training set contains two aggregate "
  "morphological descriptors: <i>burst_mean_fr_mean</i> (ratio between mean and peak rate of the "
  "burst: low for a sharp peak, high for a plateau) and <i>burst_numsubpeaks_mean</i> (mean "
  "number of sub-peaks). The idea was to train a posterior conditioned on all six features and "
  "check in simulation whether the shape improves.")
h2("4.1 Dataset and first six-feature posterior")
p("Quality control on the training set (complete 200.1 s simulations, at least three bursts, "
  "finite and in-domain features) kept <b>102,526 of 1,000,000 rows</b>, split 70/15/15 by "
  "parameter hash (71,581 / 15,443 / 15,502); normalizations are fitted on the training split "
  "only. The reference recomputed on the first 200.1 s gives: interval 25.42 s, CV 0.197, width "
  "1.552 s, offset 1.457 s, mean/peak ratio 0.481, sub-peaks 1.857. A first comparison between "
  "a 4-feature and a 6-feature MAF flow, both retrained by us, gave the latter a slightly better "
  "test log-density (Δ log q = +0.30), an index that says nothing about the simulated shape.")
p("Development also taught a methodological rule: the first job version hung in its self-test "
  "(rejection sampling with 0% acceptance) but reported exit 0. Since then every package saves "
  "the model before the diagnostics and reports real exit codes, with 129–131 local tests "
  "before submission.")
h2("4.2 First morphological PPC")
p("Twenty circuits per arm, simulated with the same seed, show plateau median profiles in both "
  "cases (10/20 comparable profiles per arm). The 6-feature arm brings the mean/peak ratio "
  "closer to the reference in some circuits, but sub-peaks remain almost always zero. Above "
  "all, the comparison had a design flaw: the 4-feature control was our own model, not the "
  "authors' posterior. It was therefore decided to use the unchanged official checkpoint as the "
  "control and to rebuild the 6-feature posterior with the authors' recipe.")
fig(O / "ppc_review_143823" / "confronto_profili.png",
    "Pilot PPC (job 143823): peak-aligned normalized profiles for the 4-feature arm (blue) and "
    "the 6-feature arm (red) against the reference (black). Both arms produce plateaus. "
    "Motivational figure: the two posteriors do not share an identical recipe.", max_h_cm=8.5)
h2("4.3 Alignment with the authors' recipe and NSF reconstruction")
p("A read-only scan of the cluster and of the authors' archives did not find the training "
  "configuration, but the architecture could be read from the checkpoint: a <b>neural spline "
  "flow</b> (not a MAF) with 5 rational-quadratic coupling transforms alternating with LU "
  "layers, 50 hidden units, a 4→100→25 embedding, 10 bins (inferred from the number of weights) "
  "and log10 plus standardization on the features. The hashes of posterior, prior and analysis "
  "dictionary were verified.")
p("On this basis a 6-input NSF was trained (184,815 parameters; batch 256, lr 5e-4, patience "
  "30), stating which choices are observed, inferred or ours. The harmonized PPC compares the "
  "official control and the NSF6 on 20 circuits × 3 paired seeds × 2 arms = 120 simulations. The "
  "first launch stopped on a PCA with 100 components on only 64 series (fixed by disabling it); "
  "the second produced empty profiles because of an axis error in the plots (profiles on "
  "−1..+3 s drawn on −1..+1 s), later recovered without new simulations.")
table([["State", "Official control", "NSF6"],
       ["analysed", "34", "37"],
       ["insufficient bursts", "23", "21"],
       ["early stop", "3", "0"],
       ["out of domain", "0", "2"],
       ["profiles with shape comparison", "33", "23"]],
      "Outcomes of the 120 simulations of the harmonized PPC after recovery (source: "
      "<i>RAPPORTO_RECUPERO.md</i>).", widths=[6, 4, 4])
table([["Measure (median)", "Official control", "NSF6", "Reference / notes"],
       ["mean interval error", "0.548", "3.95", "NSF6 much worse"],
       ["width error", "0.489", "4.65", "NSF6 much worse"],
       ["mean/peak ratio error", "4.57", "0.969", "NSF6 better"],
       ["sub-peak error", "1.86", "1.86", "0 sub-peaks in both"],
       ["profile RMSE", "0.343", "0.324", "—"],
       ["occupancy80", "0.886", "0.11", "ref. 0.114"]],
      "Timing/shape comparison in the harmonized PPC: normalized screening errors and shape "
      "measures.", widths=[5, 3.2, 2.4, 4.4])
fig(T / "recupero_out" / "recupero_v1" / "figures" / "confronto_profili.png",
    "Harmonized PPC: normalized burst profile for the official control (blue) and the "
    "reconstructed NSF6 (red), median and interquartile band, against the reference (black). The "
    "control stays on a plateau until about 1.4 s; the NSF6 produces a short peak with "
    "oscillations, but without the tail of the reference.", max_h_cm=8.5)
fig(T / "recupero_out" / "recupero_v1" / "figures" / "candidati" /
    "controllo_ufficiale_c004_s0.png",
    "Example circuit from the official control: traces, zoom around bursts, normalized profile "
    "and feature table. The plateau at about 300 contrasts with the peak followed by "
    "reverberations in the reference.")
p("The outcome is <b>mixed</b>: the NSF6 removes the plateau (occupancy close to the reference) "
  "and brings the mean/peak ratio closer, but loses clearly on the temporal statistics and "
  "produces neither sub-peaks nor a tail. Moreover, the comparison does not isolate the effect "
  "of the two features, because the control was trained with a recipe we do not fully know.")
h2("4.4 The spectrum as conditioning")
p("The training set also contains the power spectrum of the rate (<i>psd_*</i> columns), which "
  "the authors however disable for organoids. Before spending hours on training, a check "
  "without simulations was run with criteria fixed in advance: the reference lies "
  "<b>outside</b> the support of the training set in the 0.5–10 Hz band (kNN at the 99.3rd "
  "percentile) and at the edge up to 50 Hz; above about 20 Hz the reference spectrum is "
  "dominated by counting noise. The same check revealed the key fact about the shape features: "
  "the reference mean/peak ratio is at the 2.3rd percentile of the training set and <b>98.3% of "
  "the training rows have zero sub-peaks</b>. Conclusion: do not proceed with the spectrum and "
  "look directly at the rare simulations with internal structure (Phase 3).")
fig(T / "spettro_out" / "verifica_spettro_v1" / "figure" / "feature_di_burst_supporto.png",
    "Position of the reference (dot) relative to the training distribution (q5–q95 bar, median "
    "tick) for the burst features. The reference mean/peak ratio is below the 5th percentile and "
    "its sub-peaks are at the 99th percentile: the reference shape is extremely rare in the data "
    "the posterior learns from.")
fig(T / "spettro_out" / "verifica_spettro_v1" / "figure" / "spettro_riferimento_vs_training.png",
    "Power spectrum of the reference relative to the training bands and to the medians of the two "
    "PPC arms. Right: spectrum normalized over 0.5–50 Hz; the official control (blue) follows the "
    "training set, while the NSF6 median (red) stays flat and far from the reference below "
    "10 Hz.", max_h_cm=8.5)

# ------------------------------------------------------------------ 5
h1("5. Phase 3 – Diagnosing the causes")
h2("5.1 Does the MEA measurement explain the difference?")
p("The recording comes from a 64-electrode MEA, each electrode picking up several units; the "
  "simulated rate is instead computed over the whole network. To test whether this difference "
  "explains the shape, the PPC simulations were re-observed as all neurons, as 64 random neurons "
  "and as 64 multi-unit channels with the rate calibrated on the reference (22.1 spikes/s per "
  "channel). The recovered distance is between 0 and 3% for every metric, and 0% for sub-peaks "
  "and shape: <b>the measurement does not explain the gap</b>.")
fig(T / "espl_out" / "esplorazione_morfologia_v1_20261002T102048Z" / "figure" / "misura_ppc.png",
    "PPC simulations observed as all neurons (grey), 64 neurons (blue) and 64 calibrated "
    "multi-unit channels (pink); the black line is the reference. No distribution moves towards "
    "the reference on any metric.")
h2("5.2 Rare rows of the training set")
p("In the training set accepted by quality control (102,526 rows) only 1,723 simulations (1.7%) "
  "have at least one sub-peak. Forty of them, the closest to the reference, were re-simulated "
  "from their parameters and seeds: 37 reproduce the saved features exactly and all keep their "
  "sub-peaks. Their profile is closer to the reference (median RMSE 0.29, minimum 0.19, versus "
  "0.34 for the official PPC), but the decay remains much faster (median 90–10% decay 0.19 s "
  "versus 0.78 s). The «rare region of the prior» hypothesis is therefore plausible and deserves "
  "a targeted exploration.")
h2("5.3 Targeted round on 2000 simulations")
p("The targeted round re-simulated 1000 training rows with sub-peaks, 500 without and 500 "
  "Gaussian perturbations around six neighbours (σ = 0.05 and 0.10 in the unit space of the "
  "prior), saving the traces and computing 15 new shape features. Outcomes: 1747 analysed, 98 "
  "with insufficient bursts, 135 early stops (all perturbations), 20 out of domain. On the 1445 "
  "tasks evaluable on both axes: <b>3 compatible in timing, 0 close in shape, 0 jointly "
  "compatible</b>; the minimum shape distance is 1.30 against a threshold of 1.")
fig(FIG / "R3_round_mirato_forma.png",
    SYN + "Distribution of the shape distance S in the targeted round; red lines mark the five "
    "points of the timing/shape Pareto front (inset). No task goes below the threshold S = 1, and "
    "the front shows the trade-off: what gets closer in shape moves away in timing.")
fig(O / "round_mirato_review_20261003" / "figure" / "top20" / "tr_row0490095.png",
    "The top task for shape (tr_row0490095): the initial profile resembles the reference, but the "
    "full trace shows persistent, oscillatory activity (interval 9.8 s versus 25.4 s; burst "
    "duration 4.1 s versus 1.6 s). Closeness in shape does not imply good overall agreement.")
p("A descriptive classification tree (plateau / reverberation / other) has modest balanced "
  "accuracy (0.49), but points to the adaptation parameters of the excitatory population, "
  "<i>Epop.b</i> and <i>Epop.tau_w</i>, as the most informative, followed by the inhibitory "
  "Poisson input. It is a hint, not a causal identification.")
p("<b>Reproducibility.</b> Re-simulating 1500 training rows with the saved seeds, 1056 reproduce "
  "the six features within 1e-6 relative; the rate, however, differs sharply between rows with "
  "sub-peaks (919/1000) and without (137/500), with deviations concentrated in "
  "<i>interval_cv</i> and <i>offset_time</i>. The cause is not yet clear and is one of the "
  "questions put to the authors.")
h2("5.4 Activity between bursts and the trade-off front")
p("Re-reading the saved traces without new simulations (audit 1B) revealed perhaps the most "
  "important fact: the training rows «with sub-peaks» are mostly <b>persistent activity</b> "
  "rather than separate bursts. Their median duty fraction is 0.56 versus 0.068 in the reference, "
  "and the level between bursts is 37% of the peak versus zero.")
fig(FIG / "R2_background_gruppi.png",
    SYN + "Median duty fraction per group of the targeted round (source: "
    "<i>background_summary.json</i>). Sub-peaks in the training set come with background activity "
    "about eight times that of the reference; perturbations stay close to the reference "
    "background but, as shown above, do not reach its shape.", max_h_cm=8)
fig(O / "audit1b_review_20261003" / "galleria_rappresentanti.png",
    "Recomputed profiles of the representatives of the Pareto front and of the shape ranking, "
    "compared with the reference (black). Colours: blue training with sub-peaks, grey without, red "
    "and orange perturbations σ = 0.05 and 0.10. No profile combines slow decay and "
    "reverberations.")
h2("5.5 Ten-seed check")
p("Three parameter vectors along the front were re-simulated with ten new seed pairs each, plus "
  "a replay with the original seeds (33 tasks, all analysed). The replay returns identical traces "
  "(maximum difference 0), so the observed variability is due to the seeds alone.")
table([["Vector", "T med.", "S med.", "T&lt;1", "S&lt;1", "Both", "Duty", "Rev."],
       ["timing control 887497", "1.374", "4.131", "0/10", "0/10", "0/10", "0.060", "0"],
       ["candidate 0018", "2.062", "2.486", "1/10", "0/10", "0/10", "0.149", "1"],
       ["candidate 0013", "4.011", "1.986", "0/10", "0/10", "0/10", "0.584", "3"],
       ["reference", "—", "—", "—", "—", "—", "0.068", "3"]],
      "Medians over the ten new seeds (source: <i>REPORT_MULTISEED.md</i>). The reference is a "
      "single recording, not an eleventh seed.", widths=[4.6, 1.6, 1.6, 1.4, 1.4, 1.4, 1.4, 1.2])
fig(FIG / "R1_multiseed_tradeoff.png",
    SYN + "Left: timing error T versus shape distance S for each seed (circles), median (star) "
    "and original seed (diamond). The joint region T &lt; 1, S &lt; 1 stays empty. Control 887497 had "
    "T = 0.32 with its original seed but a median of 1.37 on the new seeds: the good timing "
    "agreement was lucky. Right: duty fraction per seed; 0013 achieves the best shape with "
    "background activity about nine times that of the reference.")
fig(O / "multiseed_review_20261004" / "esempio_pert_c06_s010_0018.png",
    "Candidate 0018, seed representative of the median distance: internal structure appears and "
    "the periods between bursts stay quiet, but the rise is early, the burst ends early and the "
    "tail is missing. It is the most balanced compromise and was chosen as the centre of the "
    "local round.")
fig(O / "multiseed_review_20261004" / "galleria_seed_pert_c06_s010_0018.png",
    "Candidate 0018 on the ten new seeds (normalized profiles against the reference, in black): "
    "the morphological defect (early rise, end between 1.0 and 1.3 s) is systematic and does not "
    "depend on the seed.")
fig(O / "multiseed_review_20261004" / "esempio_pert_c05_s005_0013.png",
    "Candidate 0013: the initial shape is closer to the reference, but activity outside the "
    "bursts is very high (duty about 0.60 versus 0.068) and the timing gets worse.")
h2("5.6 Local round around 0018")
p("To find out whether a small, identifiable change of the parameters improves the shape while "
  "keeping timing and background, the local round changes one parameter at a time by ±2.5% of "
  "the prior width for each of the 28 dimensions around 0018 (52 variants plus the centre; 4 "
  "variants omitted because 0018 already sits on the prior bound). Screening uses three common "
  "seed pairs (159 simulations); a rule declared in advance selects up to three variants from "
  "the Pareto front on five axes (timing T, shape S, late area L, level between bursts G, duty "
  "D), which are then compared with the centre on seven new seed pairs (28 simulations). The "
  "round does not train a posterior.")
p("<b>Execution</b> (job 144293, 2 h 30 min): 187 of 187 tasks launched, no timeout or "
  "preparation error. The outcome is «partial» because of a single validation task with "
  "out-of-domain features. 19 of the 52 variants were not eligible for selection, almost always "
  "because one seed produced fewer than three accepted bursts: around 0018 the network is close "
  "to the boundary between a bursting and an almost silent regime, and small parameter changes "
  "are enough to lose events.")
fig(FIG / "L1_sensibilita_oat.png",
    SYN + "(from <i>per_task_screening.csv</i>). Effect of each variant on shape S (left) and "
    "timing T (right), as the median of the paired differences with the centre over the 3 "
    "screening seeds; negative values = improvement. The grey band is half the interquartile range "
    "of the centre over the 7 validation seeds, i.e. the variability due to the seed alone. "
    "Outlined: the three variants selected for validation. Note: the job's own figure "
    "(<i>sensibilita_oat.png</i>) has no legend; there red is T and blue is S.", max_h_cm=15)
p("<b>Reading the screening.</b> Most effects on shape fall within the seed-to-seed variability: "
  "with a 2.5% step the landscape around 0018 is almost flat compared with the noise. Only 16 of "
  "52 variants leave the band, and half of them make the shape worse. Among those that improve "
  "both shape and timing, three stand out: <b>Epop.b +</b> (ΔS −0.57, ΔT −0.74), "
  "<b>Epop.v_reset +</b> (−0.57 / −0.40) and <b>Ipop.Q_gi +</b> (−0.61 / −0.33). Increasing "
  "the adaptation <i>b</i> is exactly the direction suggested by the classifier of the targeted "
  "round (§5.3); <i>tau_w +</i> also improves the shape (−0.55) but worsens the timing (+1.13). "
  "These are estimates on three seeds, hence hints to be verified, not demonstrated effects.")
p("<b>Selection and validation.</b> The five-axis rule chose <i>Ipop.Q_ge −</i>, "
  "<i>Epop.tau_gi −</i> and <i>Epop.b −</i>: variants that in screening improved mainly timing, "
  "late area or duty, with almost no effect on shape. The best variants for shape, such as "
  "<i>Epop.b +</i>, were on the front but ranked lower (tenth), penalized on the L and D axes.")
table([["Configuration", "S median", "T median", "Duty", "90–10 decay", "Interval", "Joint"],
       ["centre 0018", "2.62", "2.49", "0.146", "0.93 s", "21.7 s", "0/7"],
       ["Ipop.Q_ge −", "2.54", "3.41", "0.146", "1.00 s", "20.0 s", "0/7"],
       ["Epop.tau_gi −", "3.15", "2.64", "0.127", "1.35 s", "38.8 s", "0/7"],
       ["Epop.b −", "2.67", "2.35", "0.155", "0.95 s", "20.0 s", "0/7"],
       ["reference", "—", "—", "0.068", "0.78 s", "25.4 s", "—"]],
      "Validation on 7 new seeds (source: <i>REPORT_ROUND_LOCALE0018.md</i>, §5). No "
      "configuration is compatible in timing, in shape or in both on any seed.",
      widths=[3.4, 1.9, 1.9, 1.5, 2.3, 2.1, 1.9])
fig(FIG / "L2_validazione_locale.png",
    SYN + "(from <i>per_task_validation.csv</i>). Validation: single seeds (circles), median over "
    "the 7 seeds (bar) and screening median (diamond). The timing gain of <i>Ipop.Q_ge −</i> seen "
    "in screening (T 1.48 versus 2.63 for the centre) does not repeat on the new seeds (3.41 "
    "versus 2.49): with three seeds, selection also rewards luck. The only reproducible effects "
    "concern the background: <i>Epop.tau_gi −</i> lowers the duty fraction on 7 of 7 seeds and "
    "<i>Epop.b −</i> raises it on 7 of 7, but both by about 0.01–0.02, far from the reference "
    "0.068.")
p("<b>What we take from it.</b> (1) The centre 0018 on the seven new seeds confirms the values "
  "of the multi-seed check (S 2.62 versus 2.49; T 2.49 versus 2.06): the compromise is stable. "
  "(2) No local 2.5% perturbation brings timing and shape into the joint region: the result is "
  "<b>negative for this region and this step size</b>. (3) Seed-to-seed noise is of the same "
  "order as the effects being sought, so three screening seeds are not enough to select "
  "reliably: small effects must be estimated with more seeds or larger steps. (4) The background "
  "(duty) is the least noisy quantity and responds consistently to inhibition (<i>tau_gi</i>) "
  "and adaptation (<i>b</i>). (5) The five-axis selection rule diluted the morphological goal: a "
  "next round should rank on shape first, with timing and background as constraints. (6) The "
  "«more adaptation» direction (<i>b +</i>, possibly with <i>tau_w</i>) is the natural "
  "candidate for a dedicated check with 7–10 seeds and larger steps.")
p("<b>Limits.</b> One-at-a-time analysis: it does not estimate interactions between parameters "
  "and does not explore beyond ±2.5%. With 7 paired seeds no significance is claimed. The "
  "out-of-domain task and the seeds with insufficient bursts stay in the denominators. Other job "
  "figures (paired validation and selection trade-off) also use a single colour for all curves "
  "or lines joining categories: in this report they are replaced by the two synthesis figures "
  "above.", SMALL)

# ------------------------------------------------------------------ 6
h1("6. Discussion")
h2("6.1 What we have established")
table([["Hypothesis", "Check", "Outcome"],
       ["Different preprocessing or detector", "recomputed reference; harmonized binning",
        "ruled out (deviations ≤ 1e-4; height +1.1%)"],
       ["64-channel MEA measurement", "simulations re-observed as 64 multi-unit channels",
        "ruled out (recovered distance 0–3%)"],
       ["The posterior does not explore enough", "100 from the posterior, 200 from the prior, "
        "local search; 583 simulations", "no joint case"],
       ["The features do not describe the shape", "6-feature posterior; neighbours with the "
        "same features and different shape", "confirmed (see ch. 4)"],
       ["Rare region of the prior", "2000 targeted re-simulations; 10 seeds on 3 vectors",
        "shape and timing in conflict; similar shape only with persistent activity"],
       ["A small change around 0018 is enough", "OAT ±2.5% on 28 parameters; 7 validation seeds",
        "ruled out for this step (0/28 joint; effects ≈ noise)"],
       ["Role of adaptation", "descriptive classifier; OAT screening",
        "hint strengthened (b + improves S and T in screening), to be verified"]],
      "Summary of hypotheses and checks.", widths=[4.4, 6.2, 5.4])
h2("6.2 Interpretation")
p("The results converge on a coherent picture. The four temporal statistics constrain "
  "<i>when</i> bursts occur but not <i>what</i> they look like inside, and the training set "
  "contains almost no examples with internal structure; a posterior trained on these data has no "
  "way of preferring reverberating bursts. Where internal structure does appear, it is tied to a "
  "different regime, with persistent activity and shorter intervals, which worsens precisely the "
  "timing and the background. The link with adaptation makes physical sense: in AdEx models the "
  "adaptation current determines how a burst runs down and whether the network returns to "
  "silence, so it is the natural mechanism for a slow decay with re-ignitions. If the prior "
  "range of <i>b</i> and <i>tau_w</i> does not allow reverberations and silence between bursts "
  "at the same time, a wider prior or an additional mechanism, such as short-term synaptic "
  "depression, may be needed.")
h2("6.3 Limits")
bullets([
    "A single experimental reference with few bursts (7 accepted epochs): the shape measures of "
    "the reference carry non-negligible uncertainty.",
    "The thresholds (T &lt; 1, S &lt; 1) and the shape distance are exploratory tools, not "
    "validated criteria of biological equivalence.",
    "The samples of the targeted rounds are biased towards rows with sub-peaks: the observed "
    "frequencies are not frequencies in the prior, and a negative result in the sample does not "
    "prove impossibility for the model.",
    "The training recipe of the official posterior is not known in every detail: the retrained "
    "posteriors are documented reconstructions, not exact replicas.",
    "The partial reproducibility of rows without sub-peaks must be clarified before using those "
    "rows as a control.",
])

h1_inline("7. Next steps")
bullets([
    "<b>Dedicated check of adaptation</b>: re-simulate <i>Epop.b +</i> (and possibly "
    "<i>v_reset +</i>, <i>Ipop.Q_gi +</i>) with 7–10 seeds and steps larger than 2.5% (e.g. +5% "
    "and +10%), ranking on shape with timing and background as constraints. This is the main "
    "lesson of the local round.",
    "<b>Analyses on data already saved</b>: timing/shape front coloured by <i>b</i> and "
    "<i>tau_w</i>, a between-burst activity metric as an explicit axis, investigation of "
    "reproducibility.",
    "<b>Answers from the authors</b> on the disabled PSD, recommended shape features, training "
    "recipe, seeds and analysis settings of the training batches.",
    "Only afterwards: a possible sequential round with a restricted prior and a local posterior, "
    "if a region with joint coverage of timing and shape emerges; otherwise an extension of the "
    "prior or of the model.",
])

# ------------------------------------------------------------------ appendix
h1("Appendix A – Job timeline")
table([["Date", "Experiment", "Simulations", "Main outcome"],
       ["18/09", "Preliminary checks, Demo 2 benchmark (job 142465)", "20",
        "7/20 evaluable; timing yes, shape no"],
       ["20–21/09", "Morphological diagnostics (job 142656)", "0 (re-analysis)",
        "plateau in every case; RMSE 0.31–0.39"],
       ["21/09", "Wider search in the posterior", "118", "height yes, shape no"],
       ["21/09", "Prior pilot (job 142703)", "221", "8% evaluable; no tail"],
       ["21/09", "Re-analysis with epoch QC", "0 (re-analysis)", "stable QC criterion"],
       ["21/09", "Targeted local search", "224", "occupancy yes, tail no"],
       ["22/09", "Final joint evaluation", "583 (archive)", "0 compatible"],
       ["22/09", "Training set check", "—", "QC: 102,526 / 1,000,000 rows"],
       ["25/09–01/10", "6-feature posterior, PPC, NSF, spectrum", "see ch. 4", "see ch. 4"],
       ["02/10", "Morphology exploration", "40 + PPC re-analysis",
        "measurement ruled out; rare neighbours plausible"],
       ["02–03/10", "Targeted round (job 144191)", "2000", "0 jointly compatible"],
       ["03/10", "Audit 1B of the traces", "0 (re-analysis)",
        "shape tied to persistent activity"],
       ["03/10", "Multi-seed check (job 144242)", "33", "systematic trade-offs"],
       ["04/10", "Local round 0018 (job 144293)", "187", "0 joint; effects ≈ seed noise"]],
      "Short timeline.", widths=[2.2, 6.3, 3.0, 4.5])
p("The questions sent to the AutoMIND authors are collected in "
  "<i>outputs/AutoMIND_questions_for_authors.pdf</i>.", BULLET)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Serif", 8.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    if doc.page > 1:
        canvas.drawString(2.2 * cm, 1.2 * cm, "AutoMIND Demo 2 – burst morphology")
        canvas.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, str(doc.page))
    canvas.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.4 * cm, rightMargin=2.4 * cm,
                  topMargin=2.2 * cm, bottomMargin=2 * cm,
                  title="Burst morphology in AutoMIND – work report").build(
    story, onFirstPage=footer, onLaterPages=footer)
print(OUT, "figures:", fig_counter[0], "tables:", tab_counter[0])
