#!/usr/bin/env python3
"""Report del run, HTML in italiano e archivio leggero da condividere.

Regge i casi degeneri: `run_status.json` assente (job morto prima di scrivere lo
stato), fasi mancanti, PPC non eseguito: in quei casi lo dichiara invece di
inventare un esito.

L'archivio e costruito con una LISTA DI PERMESSO (solo gli artefatti di review),
non escludendo per esclusione: raw delle simulazioni, pesi, checkpoint e NPZ
restano sul cluster, e nessun file pesante puo finire nell'archivio per errore di
suffisso. L'archivio non include mai se stesso.
"""
import json
from pathlib import Path
import re
import sys
import tarfile

ARCHIVE_ROOT = "pilota_v42_posterior_v1"
ARCHIVE_NAME = "report_pilota_v42_posterior.tar.gz"
HTML_NAME = "RAPPORTO.html"
ALLOWED_SUFFIXES = (".json", ".md", ".csv", ".png", ".html", ".txt", ".log")
ALLOWED_FILES = ("run_status.json", "job_exit.json", "RAPPORTO.md")
ALLOWED_DIRS = ("phases", "stages", "cohort", "staged", "models", "real",
                "samples", "ppc", "selftest", "provenance")
ALLOWED_COHORT_FILES = ("selection.json", "census.json", "candidates.csv")
ALLOWED_TASK_DIAGNOSTICS = ("status.json", "identity_report.json", "worker.log")
BLOCKED_IN_DIRS = ("candidates",)  # per-task JSON restano fuori se non richiesti


def read(root, name, default=None):
    path = Path(root) / name
    if not path.is_file():
        return default if default is not None else {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default if default is not None else {}


def _fmt(value, spec="%s"):
    if value is None:
        return "n/d"
    try:
        return spec % value
    except (TypeError, ValueError):
        return str(value)


def archive_members(root):
    """Lista di permesso dei file da condividere, con il motivo di ogni esclusione."""
    root = Path(root)
    included, excluded = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(root)
        parts = relative.parts
        if any(part in ("brian2_cache", "matplotlib_cache", "cython_cache",
                        "__pycache__", "_brian2_cache") for part in parts):
            excluded.append({"path": str(relative), "reason": "cache"})
            continue
        if path.name == ARCHIVE_NAME:
            excluded.append({"path": str(relative), "reason": "l'archivio non include se stesso"})
            continue
        if parts[0] == "code":
            if path.name == ARCHIVE_NAME:
                excluded.append({"path": str(relative), "reason": "archivio"})
                continue
            included.append(relative)
            continue
        if len(parts) == 1:
            if path.name in ALLOWED_FILES or path.name == HTML_NAME or path.suffix in (".out",".err",".log") or path.name in ("traceback.txt","report_error.txt","LAUNCH_COMMAND.txt","pipeline_rc.txt"):
                included.append(relative)
            else:
                excluded.append({"path": str(relative),
                                 "reason": "file di primo livello non in lista di permesso"})
            continue
        if parts[0] not in ALLOWED_DIRS:
            excluded.append({"path": str(relative),
                             "reason": "cartella non in lista di permesso"})
            continue
        cohort_summary = len(parts) == 2 and path.name in ALLOWED_COHORT_FILES
        cohort_diagnostic = len(parts) == 3 and (
            (re.fullmatch(r"riga_[0-9]+", parts[1]) is not None and
             path.name in ALLOWED_TASK_DIAGNOSTICS) or
            (parts[1] == "_logs" and path.suffix.lower() == ".log"))
        if parts[0] == "cohort" and not (cohort_summary or cohort_diagnostic):
            excluded.append({"path": str(relative),
                             "reason": ("cartella cohort: si condividono solo " +
                                        ", ".join(ALLOWED_COHORT_FILES) +
                                        " e i log/stati/controlli di identita; "
                                        "raw e analisi per task restano sul cluster")})
            continue
        if path.suffix.lower() not in ALLOWED_SUFFIXES:
            excluded.append({"path": str(relative),
                             "reason": ("suffisso " + path.suffix +
                                        " fuori dalla lista di permesso (raw/pesi/NPZ "
                                        "restano sul cluster)")})
            continue
        if any(part in ("brian2_cache", "matplotlib_cache", "cython_cache",
                        "__pycache__") for part in parts):
            excluded.append({"path": str(relative), "reason": "cache"})
            continue
        included.append(relative)
    return included, excluded


def _cohort_section(lines, root):
    selection = read(root, "cohort/selection.json", {})
    census = read(root, "cohort/census.json", {})
    stage = read(root, "staged/stage_report.json", {})
    lines += ["", "## Selezione e completamento della coorte", ""]
    if selection:
        verification = ((selection.get("band_runs") or {}).get("prefix_verification")
                        or {})
        lines += ["| Voce | Valore |", "|---|---|",
                  "| Righe della coorte | " + str(selection.get("n_cohort")) + " |",
                  "| Righe con riuso | " + str(selection.get("n_reuse")) + " |",
                  "| Seme di selezione | " + str(selection.get("seed")) + " |",
                  "| Prefisso verificato contro il run B | " +
                  str(verification.get("verified_rows")) + " righe |",
                  "| Definizione del prefisso | " +
                  str(verification.get("prefix_definition")) + " |",
                  "| Righe diverse con l'interpretazione errata | " +
                  str((verification.get("alternative_interpretation") or {}).get(
                      "rows_differing_from_prefix")) + " |",
                  "| Run B | " + str(((selection.get("band_runs") or {}).get(
                      "b_run") or {}).get("run")) + " |"]
    else:
        lines.append("Selezione non registrata: la fase non e stata completata.")
    if census:
        lines += ["", "| Esito della coorte | Numero |", "|---|---:|"]
        for key, value in sorted((census.get("states") or {}).items()):
            lines.append("| " + str(key) + " | " + str(value) + " |")
        lines += ["", "Righe con raw originale riusato e identita verificata: " +
                  str(census.get("reused_verified")) + "; righe con le quattro feature "
                  "misurate: " + str(census.get("measured_features")) + "; esclusi "
                  "matematicamente senza burst: " + str(census.get("no_bursts")) + ".",
                  "Esclusioni legittime di tracce complete: senza burst " +
                  str(census.get("no_bursts")) + ", statistica non definita " +
                  str(census.get("insufficient_statistic")) + ", feature fuori "
                  "dominio " + str(census.get("excluded_feature_domain")) + ".",
                  "Guasti tecnici: " + str(census.get("technical_failures")) +
                  " (bloccano il fitting, nessun ritentativo silenzioso); task che "
                  "richiedono revisione esplicita: " +
                  str(len(census.get("technical_review_required") or [])) +
                  "; analisi da riprendere: " + str(census.get("analysis_pending")) + "."]
    if stage:
        lines += ["", "| Conteggio staging | Valore |", "|---|---:|"]
        for key, value in sorted((stage.get("counts") or {}).items()):
            lines.append("| " + str(key) + " | " + str(value) + " |")
        exclusions = stage.get("exclusions") or []
        if exclusions:
            reasons = {}
            for item in exclusions:
                key = (str(item.get("kind")) + ": " + str(item.get("reason")))[:90]
                reasons[key] = reasons.get(key, 0) + 1
            lines += ["", "Motivi delle esclusioni (riga per riga nel report JSON):",
                      "", "| Motivo | Righe |", "|---|---:|"]
            for key, value in sorted(reasons.items(), key=lambda pair: -pair[1]):
                lines.append("| " + key + " | " + str(value) + " |")
        lines += ["", "| Split | Righe |", "|---|---:|"]
        for name, block in sorted((stage.get("splits") or {}).items()):
            lines.append("| " + str(name) + " | " + str(block.get("rows")) + " |")
    return lines


def _training_section(lines, root):
    lines += ["", "## Addestramento NSF4 (due semi)", "",
              "Obiettivo: **log-verosimiglianza condizionata media** sul pool QC",
              "(pesi uniformi), ciclo esplicito con Adam: nessuna inferenza SNPE",
              "round-zero mascherata da training.", "",
              "| Fit | Seme | Righe train/val | Epoche | Fermato da | NLL val | Curva |",
              "|---|---:|---|---:|---|---:|---|"]
    any_fit = False
    for fit in ("fit1", "fit2"):
        model = read(root, "models/%s/model.json" % fit, {})
        if not model:
            lines.append("| " + fit + " | n/d | n/d | n/d | non addestrato | n/d | n/d |")
            continue
        any_fit = True
        rows = model.get("rows") or {}
        training = model.get("training") or {}
        metrics = model.get("metrics") or {}
        lines.append("| " + fit + " | " + str(model.get("seed")) + " | " +
                     str(rows.get("train")) + "/" + str(rows.get("validation")) + " | " +
                     str(training.get("epochs_completed")) + " | " +
                     str(training.get("stopped_by")) + " | " +
                     _fmt(metrics.get("best_validation_nll"), "%.3f") + " | " +
                     str(metrics.get("learning_curve_png") or "non prodotta") + " |")
    if not any_fit:
        lines.append("")
        lines.append("Nessun modello salvato: l'addestramento non e stato completato.")
    lines += ["", "Curve di validazione (NLL media, pesi uniformi):"]
    for fit in ("fit1", "fit2"):
        model = read(root, "models/%s/model.json" % fit, {})
        metrics = model.get("metrics") or {}
        curve = metrics.get("training_curve") or []
        if curve:
            points = curve[::max(1, len(curve) // 8)]
            lines.append("- " + fit + ": " + "; ".join(
                "ep " + str(point.get("epoch")) + " NLL val " +
                _fmt(point.get("validation_nll"), "%.3f") for point in points))
    lines += ["", "Ripartenza: il checkpoint contiene pesi correnti, stato "
              "dell'ottimizzatore, pesi MIGLIORI, epoca, epoche senza miglioramento, "
              "storia della curva e stato dei generatori torch/numpy/Python, ed e "
              "scritto prima del primo passo di ottimizzazione. Il selftest confronta "
              "PESI, ottimizzatore, migliori pesi, bad epoche e generatori fra un "
              "addestramento ininterrotto e uno interrotto e ripreso da un processo "
              "nuovo."]
    return lines


def _real_section(lines, root):
    summary = read(root, "real/inputs_summary.json", {})
    support = read(root, "real/support_gate.json", {})
    lines += ["", "## Reali UTSA e calibrazione a blocchi", ""]
    if not summary:
        lines.append("Analisi dei reali non eseguita.")
        return lines
    lines += ["Otto registrazioni fisse, blocchi non sovrapposti di 200.1 s, bersaglio "
              "primario = blocco 4 [800.4, 1000.5) s per OGNI registrazione. " +
              str(summary.get("calibration", {}).get("note", "")), ""]
    lines += ["| Etichetta | Condizione (provvisoria) | Griglia reale | Canali | "
              "Blocco 4 |", "|---|---|---:|---:|---|"]
    for target in summary.get("primary_targets", []):
        grid = (summary.get("grids") or {}).get(target.get("label"), {}).get("real_hz")
        lines.append("| " + str(target.get("label")) + " | " +
                     str(target.get("condition_provisional")) + " | " +
                     ("n/d" if grid is None else str(grid) + " Hz") + " | " +
                     str((summary.get("channel_counts") or {}).get(
                         target.get("label"), "n/d")) + " | " +
                     str(target.get("state")) +
                     ("" if target.get("eligible") else
                      " (" + str(target.get("anchored_bursts")) + " burst: " +
                      str(target.get("reason"))[:70] + ")") + " |")
    lines += ["", "Minimo di burst ancorati per il condizionamento primario: " +
              str(summary.get("min_anchors_for_primary")) + ". Stati dei blocchi: " +
              json.dumps(summary.get("block_states") or {}) + "."]
    lines += ["", "| Registrazione | Feature | Intera | Blocco 4 | Mediana blocchi | "
              "log10(blocco4/intera) |", "|---|---|---:|---:|---:|---:|"]
    for label, rows in sorted((summary.get("block_vs_full") or {}).items()):
        for row in rows:
            lines.append("| " + str(label) + " | " + str(row.get("feature")) + " | " +
                         _fmt(row.get("full_recording"), "%.4g") + " | " +
                         _fmt(row.get("primary_block"), "%.4g") + " | " +
                         _fmt(row.get("block_median"), "%.4g") + " | " +
                         _fmt(row.get("log10_ratio_primary_over_full"), "%+.3f") + " |")
    if support:
        lines += ["", "Gate di supporto (" + str(support.get("support_percentile")) +
                  "esimo percentile del train leave-one-out): " +
                  str(support.get("note")), ""]
        lines += ["| Condizione | Stato |", "|---|---|"]
        for key in ("eligible", "skipped"):
            for item in support.get(key) or []:
                lines.append("| " + str(item.get("label")) + " | " + key +
                             " (" + str(item.get("state") or item.get("reason")) + ") |")
    return lines


def _sampling_section(lines, root):
    lines += ["", "## Campionamento condizionato (1.000 campioni per fit e condizione)",
              "", "| Fit / condizione | Campioni | Proposte | Accettazione | Secondi |",
              "|---|---:|---:|---:|---:|"]
    found = False
    for path in sorted(Path(root).glob("samples/*/*/sampling_report.json")):
        report = read(root, path.relative_to(root).as_posix(), {})
        found = True
        detail = report.get("sampling") or {}
        lines.append("| " + path.parent.parent.name + "/" + path.parent.name + " | " +
                     str(report.get("n_samples")) + " | " +
                     str(detail.get("proposals")) + " | " +
                     _fmt(detail.get("acceptance_fraction"), "%.3f") + " | " +
                     _fmt(report.get("sampling_seconds"), "%.1f") + " |")
    if not found:
        lines.append("| (nessun campionamento registrato) | | | | |")
    lines += ["", "Reiezione esplicita dentro il cubo unitario: nessun campione viene "
              "tagliato o riportato dentro la scatola, e l'ordine e quello di estrazione. "
              "Se le proposte non bastano il campionamento fallisce invece di "
              "consegnare campioni mancanti."]
    for path in sorted(Path(root).glob("samples/*/*/summary/summary.json")):
        report = read(root, path.relative_to(root).as_posix(), {})
        lines.append("- " + str(report.get("label")) + ": " +
                     str(report.get("samples")) + " campioni, " +
                     str(report.get("spearman_nan_pairs")) + " coppie Spearman non "
                     "calcolabili (parametri costanti). Le correlazioni sono "
                     "descrittive, separate per fit e condizione, non effetti causali.")
    return lines


def _ppc_section(lines, root):
    plan = read(root, "ppc/ppc_plan.json", {})
    report = read(root, "ppc/ppc_report.json", {})
    lines += ["", "## PPC (fino a 48 simulazioni nuove)", ""]
    if plan:
        lines += ["Piano: " + str(plan.get("tasks")) + " task, fit " +
                  str(plan.get("fits")) + ", condizioni " + str(plan.get("targets")) +
                  ", semi " + str(plan.get("sim_seeds")) + ".",
                  "Semi accoppiati fra i fit: " +
                  str((plan.get("pairing") or {}).get("paired")) + "."]
        if plan.get("targets_skipped"):
            lines.append("Condizioni saltate: " + json.dumps(plan["targets_skipped"]))
    if not report:
        lines.append("PPC non eseguito o non completato: nessun esito inventato.")
        return lines
    lines += ["", "| Esito | Numero |", "|---|---:|"]
    for key, value in sorted((report.get("states") or {}).items()):
        lines.append("| " + str(key) + " | " + str(value) + " |")
    lines += ["", "Task con esito terminale: " + str(report.get("terminal_tasks")) +
              "/" + str(report.get("tasks")) + "; guasti tecnici: " +
              str(report.get("technical_failures")) + "; non avviati: " +
              str(report.get("unfinished_or_missing")) + ".",
              "Figure: " + str((report.get("figures") or {}).get("rendered")) +
              " per circuito, " + str((report.get("figures") or {}).get("placeholders")) +
              " segnaposto, " + str((report.get("figures") or {}).get("skipped")) +
              " senza file; galleria completa: " +
              str((report.get("figures") or {}).get("complete")) + "."]
    figure_errors = report.get("figure_errors") or {}
    if figure_errors:
        lines += ["", "Errori di rendering (dichiarati, non mascherati): " +
                  json.dumps(figure_errors)[:600]]
    groups = ((report.get("predictive_variation") or {}).get("groups") or [])
    if groups:
        lines += ["", "Variabilita predittiva fra circuiti e semi (descrittiva):",
                  "", "| Fit / condizione | Task | Analizzati | Esclusi | Guasti | "
                  "Feature | n | min | mediana | max |", "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
        for group in groups:
            for name, stats in sorted((group.get("feature_summary") or {}).items()):
                lines.append("| " + str(group["fit"]) + "/" + str(group["target"]) +
                             " | " + str(group["tasks"]) + " | " +
                             str(group["analyzed"]) + " | " +
                             str(group["legitimate_exclusions"]) + " | " +
                             str(group["technical_failures"]) + " | " + str(name) +
                             " | " + str(stats.get("n")) + " | " +
                             _fmt(stats.get("min"), "%.4g") + " | " +
                             _fmt(stats.get("median"), "%.4g") + " | " +
                             _fmt(stats.get("max"), "%.4g") + " |")
    return lines


def _provenance_section(lines, root):
    """Quale artefatto e stato usato per cosa: nessun scambio di opzioni."""
    status = read(root, "run_status.json", {})
    lifecycle = read(root, "provenance/lifecycle.json", {})
    recovery = read(root, "provenance/recovery.json", {})
    if recovery:
        lines += ["", "## Recupero del lavoro completato", "",
                  "Run sorgente: `" + str(recovery.get("source_run")) + "`.",
                  "Coorte, due fit, statistiche sperimentali e gate di supporto "
                  "ereditati con verifica degli hash. Questo job riparte dal "
                  "campionamento; non ripete le simulazioni della coorte o il training."]
    lines += ["", "## Provenienza e identita del run", "",
              "| Voce | Valore |", "|---|---|",
              "| Opzioni del backend MK1 | `" + str(status.get("mk1_options")) +
              "` (SHA " + str(status.get("mk1_options_sha256"))[:16] + "...) |",
              "| `analysis_options.pickle` del run NSF | `" +
              str(status.get("nsf_options_provenance")) + "` (SHA " +
              str(status.get("nsf_options_sha256"))[:16] +
              "...): SOLO provenienza, non e un'opzione MK1 valida |",
              "| Impronta degli ingressi | " +
              str(status.get("input_fingerprint_digest"))[:16] + "... |",
              "| Impronta del codice | " + str(status.get("code_digest"))[:16] +
              "... |",
              "| Scadenza efficace | " +
              _fmt((lifecycle.get("lifecycle") or {}).get("deadline_epoch"), "%.0f") +
              " (epoch); fonte: " + str(status.get("deadline_source")) + " |",
              "| Lock del run | " + json.dumps(status.get("lock") or {}) + " |"]
    return lines


def collect(root):
    root = Path(root)
    status = read(root, "run_status.json", {})
    if not status:
        status = {"state": "unknown_missing_run_status",
                  "exception": ("run_status.json assente: il job e terminato prima di "
                                "scrivere lo stato. Consultare i log SLURM.")}
    job_exit = read(root, "job_exit.json", {})
    selftest = read(root, "selftest/selftest_report.json", {})
    lines = [
        "# Pilota v4.2 -> posterior -> PPC (2026-10-17)",
        "",
        "Esperimento esplorativo su coorte simulata e otto registrazioni UTSA. Non",
        "certifica il rilevatore: l'audit cieco del professore e pendente e resta cieco.",
        "",
        "Stato: " + str(status.get("state")),
        "Exit code: " + str(status.get("exit_code")),
        "Exit code riconciliato: " + str(job_exit.get("exit_code")),
        "Stato incompleto: " + str(job_exit.get("incomplete")),
        "Errore: " + str(status.get("exception", "nessuno")),
        "",
        "## Protocollo in una tabella",
        "",
        "| Voce | Valore |",
        "|---|---|",
        "| Coorte | " + str(status.get("n_cohort")) + " righe, righe con riuso " +
        str(status.get("n_reuse")) + " |",
        "| Durata | blocchi e simulazioni da 200.1 s |",
        "| Rilevatore | v4.2 congelato (breve + lunga), ancoraggio v2 |",
        "| Backend | unico MK1 condiviso fra simulazioni raggruppate e reali |",
        "| Feature | le quattro temporali dell'autore |",
        "| Obiettivo di training | log-verosimiglianza condizionata media sul pool QC "
        "(pesi uniformi), Adam esplicito |",
        "| Backend MK1 | dizionario dell'autore, SHA verificato; il derivato NSF e "
        "solo provenienza |",
        "| Fit | " + str(status.get("fits")) + ", semi " +
        str(status.get("training_seeds")) + " |",
        "| Campioni | 1.000 per fit e condizione, reiezione esplicita |",
        "| PPC | fino a 48 simulazioni nuove |",
        "",
    ]
    lines += ["## Selftest scientifico (prima delle simulazioni)", ""]
    if selftest:
        lines += ["sbi " + str(selftest.get("sbi_version")) + "; canale sincronizzato: " +
                  str(selftest.get("mk1", {}).get("synchronized", {}).get("state")) +
                  "; canale tonico: " +
                  str(selftest.get("mk1", {}).get("tonic", {}).get("state")) +
                  "; ripartenza equivalente: " +
                  str((selftest.get("resume") or {}).get("equivalent")) + ".",
                  "Coperto: " + "; ".join(selftest.get("tested", []) or []) + ".",
                  "NON coperto: " + "; ".join(selftest.get("not_tested", []) or []) + "."]
    else:
        lines.append("Nessun selftest registrato: l'ambiente scientifico non e stato "
                     "verificato in questo run.")
    lines = _cohort_section(lines, root)
    lines = _provenance_section(lines, root)
    lines = _training_section(lines, root)
    lines = _real_section(lines, root)
    lines = _sampling_section(lines, root)
    lines = _ppc_section(lines, root)
    lines += ["", "## Limiti dichiarati", "",
              "- L'audit cieco e pendente: computabilita numerica non significa burst "
              "veri.",
              "- La calibrazione e su blocchi indipendenti di 200.1 s, coerente con "
              "durata del training e del bersaglio, ma DIVERSA dalla calibrazione "
              "sull'intera registrazione (~1800 s) delle finestre U riviste: il buon "
              "accordo misurato li non si trasferisce automaticamente qui (vedi la "
              "tabella blocco/intera registrazione).",
              "- Il posterior e condizionato al sottoinsieme QC del simulatore: non e "
              "il prior non condizionato.",
              "- L'obiettivo di training e la log-verosimiglianza condizionata con "
              "pesi uniformi sul pool QC: e un addestramento supervisionato sulla "
              "coorte simulata, non una inferenza round-zero sul prior.",
              "- Le esclusioni per statistica non definita o per feature fuori dominio "
              "sono esclusioni legittime di tracce complete e restano distinte dai "
              "guasti tecnici, che bloccano il fitting.",
              "- La griglia di arrotondamento delle simulazioni (25 kHz) e dichiarata; "
              "ogni registrazione reale usa la propria frequenza di campionamento.",
              "- Il modello di osservazione a 60 canali e un proxy deterministico, non "
              "una calibrazione fisica degli elettrodi.",
              "- 28 dimensioni con poche centinaia di righe: identificazione biologica "
              "non affidabile; degenerazione e correlazioni fra parametri sono attese.",
              "- Le etichette delle condizioni vengono dai nomi dei file e sono "
              "provvisorie: nessuna interpretazione causale del farmaco e nessuna "
              "rivendicazione su organismi indipendenti.",
              "- Le feature corrispondenti non sono la biologia o la morfologia vera.",
              "- I file pesanti (pesi, checkpoint, raw, NPZ) restano sul cluster.",
              ]
    (root / "RAPPORTO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / HTML_NAME).write_text(html_document(status, job_exit, selftest, root),
                                  encoding="utf-8")
    included, excluded = archive_members(root)
    archive = root / ARCHIVE_NAME
    with tarfile.open(archive, "w:gz") as tar:
        for relative in included:
            tar.add(root / relative, arcname=ARCHIVE_ROOT + "/" + relative.as_posix())
    payload = {"archive": str(archive), "included_files": len(included),
               "excluded_files": len(excluded),
               "excluded_examples": excluded[:5],
               "html": HTML_NAME, "run_status_missing":
                   not (root / "run_status.json").is_file()}
    return payload


def html_document(status, job_exit, selftest, root):
    """HTML di ingresso: spiegazioni in italiano e risultati mancanti espliciti."""
    from html import escape

    def block(title, rows):
        body = "".join("<tr><th>%s</th><td>%s</td></tr>" % (escape(str(key)),
                                                           escape(str(value)))
                       for key, value in rows)
        return "<h2>%s</h2><table>%s</table>" % (escape(title), body)

    nothing = []
    for path, name in ((root / "staged" / "stage_report.json", "staging"),
                       (root / "models" / "fit1" / "model.json", "modello fit1"),
                       (root / "models" / "fit2" / "model.json", "modello fit2"),
                       (root / "real" / "inputs_summary.json", "analisi dei reali"),
                       (root / "real" / "support_gate.json", "gate di supporto"),
                       (root / "ppc" / "ppc_report.json", "PPC")):
        if not path.is_file():
            nothing.append(name)
    parts = ["<!DOCTYPE html><html lang='it'><head><meta charset='utf-8'>",
             "<title>Pilota v4.2 - posterior - PPC</title>",
             "<style>body{font-family:system-ui,sans-serif;margin:2rem;max-width:60rem}"
             "table{border-collapse:collapse;margin:.6rem 0}th,td{border:1px solid #ccc;"
             "padding:.3rem .6rem;text-align:left}code{background:#f4f4f4;padding:0 .2rem}"
             ".warn{background:#fff4e5;border:1px solid #e0a458;padding:.6rem}</style>",
             "</head><body>",
             "<h1>Pilota v4.2 &rarr; posterior &rarr; PPC</h1>",
             "<p>Esperimento esplorativo: una coorte simulata, due reti NSF4 e otto "
             "registrazioni UTSA. Non certifica il rilevatore: l'audit cieco e pendente."
             "</p>",
             block("Stato del run", [
                 ("stato", status.get("state")),
                 ("exit code", status.get("exit_code")),
                 ("exit code riconciliato", job_exit.get("exit_code")),
                 ("errore", status.get("exception", "nessuno"))]),
             block("Selftest scientifico", [
                 ("sbi", selftest.get("sbi_version")),
                 ("canale sincronizzato",
                  (selftest.get("mk1") or {}).get("synchronized", {}).get("state")),
                 ("canale tonico",
                  (selftest.get("mk1") or {}).get("tonic", {}).get("state")),
                 ("ripartenza equivalente", (selftest.get("resume") or {}).get(
                     "equivalent"))]),
             block("Risultati mancanti", [("non prodotti", ", ".join(nothing) or "nessuno")]),
             "<h2>Come si legge</h2><ul>",
             "<li>Il bersaglio di condizionamento e un blocco indipendente di 200.1 s "
             "(blocco 4, da 800.4 a 1000.5 s) per ogni registrazione.</li>",
             "<li>La calibrazione a blocchi e coerente con durata di training e "
             "bersaglio, ma diversa dalla calibrazione sull'intera registrazione usata "
             "nelle finestre U riviste.</li>",
             "<li>L'unico backend numerico MK1 e condiviso fra spike simulati "
             "raggruppati in 60 canali e dati reali.</li>",
             "<li>I campioni sono estratti con reiezione esplicita: nessun campione "
             "viene tagliato. Se le proposte non bastano il campionamento fallisce.</li>",
             "<li>I guasti tecnici del simulatore bloccano il fitting e restano contati; "
             "le assenze di burst sono esclusioni matematiche legittime.</li>",
             "<li>Le etichette delle condizioni sono provvisorie: nessuna "
             "interpretazione causale.</li>",
             "</ul>",
             "<p>Il dettaglio completo e in <code>RAPPORTO.md</code>; i dati pesanti "
             "(pesi, checkpoint, raw, NPZ) restano sul cluster.</p>",
             "</body></html>"]
    return "\n".join(parts) + "\n"


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    root = Path(argv[0]) if argv else Path(__file__).parent
    result = collect(root)
    print("Report: " + result["archive"] + " (" + str(result["included_files"]) +
          " file inclusi, " + str(result["excluded_files"]) + " esclusi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
