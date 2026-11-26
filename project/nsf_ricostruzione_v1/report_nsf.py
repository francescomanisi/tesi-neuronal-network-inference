#!/usr/bin/env python3
"""Report compatto del run (fase 1 e PPC) e archivio leggero da condividere.

Regge i casi degeneri: `run_status.json` assente (job morto prima di scrivere lo
stato), cartelle mancanti, PPC non eseguito. In quei casi lo dichiara, invece di
fallire o inventare un esito. I file pesanti (pesi, dataset staged, pickle delle
simulazioni, npz) restano sul cluster: l'archivio contiene solo cio che serve alla
revisione scientifica e la loro posizione e documentata.
"""
import json
from pathlib import Path
import sys
import tarfile

import feature_contract as fc

MAX_MEMBER_BYTES = 30 * 1024 * 1024
EXCLUDED_SUFFIXES = (".npz", ".pt", ".pickle", ".pkl")
EXCLUDED_PARTS = ("brian2_cache", "matplotlib_cache", "cython_cache", "__pycache__",
                  "execution.lock")
ARCHIVE_ROOT = "nsf_ricostruzione_v1"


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


def _stage_table(lines, root):
    stage_reports = []
    stages_dir = Path(root) / "stages"
    if stages_dir.is_dir():
        for path in sorted(stages_dir.glob("*.json")):
            payload = read(root, "stages/" + path.name, {})
            stage_reports.append(payload)
    lines += ["", "| Stadio | Esito | Secondi | Limite (s) | Log |", "|---|---|---:|---:|---|"]
    if not stage_reports:
        lines.append("| (nessuno stadio figlio registrato) | | | | |")
    for payload in stage_reports:
        lines.append("| " + str(payload.get("stage", "?")) + " | " +
                     str(payload.get("exit_status")) + " | " +
                     _fmt(payload.get("elapsed_s"), "%.1f") + " | " +
                     str(payload.get("timeout_s")) + " | " +
                     Path(str(payload.get("log", ""))).name + " |")
    return lines


def _ppc_section(lines, root):
    report = read(root, "ppc/ppc_report.json", {})
    status = read(root, "ppc/ppc_status.json", {})
    plan = read(root, "ppc/ppc_plan.json", {})
    lines += ["", "## PPC armonizzato (20 circuiti x 3 semi x 2 rami)", ""]
    if plan:
        lines += ["Piano: " + str(plan.get("tasks")) + " task; semi di simulazione " +
                  str(plan.get("sim_seeds")) + "; seme di campionamento " +
                  str(plan.get("sampling_seed")) + ".",
                  "Selezione: " + str(plan.get("selection_rule")) + ".",
                  "Semi accoppiati fra i rami: " +
                  str((plan.get("pairing") or {}).get("paired")) + "."]
    if not report:
        lines.append("PPC non eseguito o non completato. Stato registrato: " +
                     str(status.get("state", "assente")) + ".")
        return lines
    lines += ["Exit code PPC: " + str(report.get("exit_code")) + "; task con stato "
              "terminale: " + str(report.get("terminal_tasks")) + "/" +
              str(report.get("tasks")) + "; non avviati: " +
              str(report.get("not_run_or_unfinished")) + ".",
              "Segnale ricevuto: " + str(report.get("signal")) + "; limite globale "
              "raggiunto: " + str(report.get("deadline_hit")) + ".",
              "", "| Stato | Numero |", "|---|---:|"]
    for key, value in sorted((report.get("states") or {}).items()):
        lines.append("| " + key + " | " + str(value) + " |")
    figures = report.get("figures") or {}
    lines += ["", "Figure: " + str(figures.get("rendered")) + " rese, " +
              str(figures.get("skipped")) + " saltate, backend " +
              str(figures.get("backend")) + ".", ""]
    return lines


def collect(root):
    root = Path(root)
    status = read(root, "run_status.json", {})
    if not status:
        status = {"state": "unknown_missing_run_status",
                  "exception": ("run_status.json assente: il job e terminato prima di "
                                "scrivere lo stato. Consultare i log SLURM.")}
    job_exit = read(root, "job_exit.json", {})
    stage = read(root, "staged/stage_report.json", {})
    model = read(root, "models/nsf6_ricostruito/model.json", {})
    target = read(root, "target/target.json", {})
    control = read(root, "samples/controllo_ufficiale/controllo_ufficiale_sampling_report.json", {})
    nsf6 = read(root, "samples/nsf6_ricostruito/nsf6_ricostruito_sampling_report.json", {})
    selftest = read(root, "selftest/selftest_report.json", {})

    lines = [
        "# NSF6 ricostruito contro posterior ufficiale 5065886",
        "",
        "Confronto **armonizzato**: stesso riferimento Demo 2, primi **200.1 s**,",
        "stesso dizionario di analisi originale e stessa finestra esplicita per",
        "riferimento e simulazioni. Non e la riproduzione bit-per-bit del target a",
        "250 s del notebook, che resta riferimento storico.",
        "",
        "Stato: " + str(status.get("state")),
        "Exit code: " + str(status.get("exit_code")),
        "Exit code riconciliato (job_exit.json): " + str(job_exit.get("exit_code")),
        "Stato incompleto: " + str(job_exit.get("incomplete")),
        "Errore: " + str(status.get("exception", "nessuno")),
        "Input protetti modificati durante il run: " + str(status.get("changed_inputs", [])),
        "",
        "## Protocollo in una tabella",
        "",
        "| Voce | Valore |",
        "|---|---|",
        "| Riferimento | Demo 2, primi 200.1 s, 64 serie |",
        "| Finestra di analisi | " + str((target.get("configuration") or {}).get(
            "used_analysis_window")) + " (esplicita) |",
        "| Seed di analisi | " + str(target.get("analysis_seed")) + " |",
        "| Controllo | posterior ufficiale 5065886, mai addestrato qui |",
        "| Modello nuovo | NSF6 addestrata da zero (nessun fine-tuning) |",
        "| Ingressi | 4 temporali + rapporto medio/picco + sottopicchi |",
        "| Addestramento | " + str((model.get("rows") or {})) +
        ", seed " + str(model.get("seed")) + " |",
        "| Campionamento | 20 circuiti per ramo, ordine di estrazione, nessun ranking |",
        "| PPC | 20 circuiti x 3 semi x 2 rami = 120 simulazioni |",
        "",
    ]

    lines += ["## Smoke test reale di sbi (prima dello staging)", ""]
    if selftest:
        lines += ["Versione sbi: " + str(selftest.get("sbi_version")) +
                  "; dati sintetici dichiarati: " + str(selftest.get("synthetic_smoke_only")) +
                  "; campioni scientifici prodotti: " +
                  str(selftest.get("scientific_samples_produced")) + ".",
                  "Addestramento a chiamata singola verificato nel selftest: " +
                  str((selftest.get("training") or {}).get("single_train_call")) +
                  "; snapshot dei soli pesi: " +
                  str((selftest.get("training") or {}).get("snapshot_semantics")) + ".",
                  "Coperto: " + "; ".join(selftest.get("tested", []) or []) + ".",
                  "NON coperto: " + "; ".join(selftest.get("not_tested", []) or []) + "."]
    else:
        lines.append("Nessun selftest registrato: l'ambiente sbi non e stato verificato.")

    lines = _stage_table(lines, root)

    lines += ["", "## Conteggi dello staging (gate QC)", "", "| Misura | Valore |",
              "|---|---:|"]
    for key, value in sorted((stage.get("counts") or {}).items()):
        lines.append("| " + str(key) + " | " + str(value) + " |")
    lines += ["", "| Split | Righe | Gruppi |", "|---|---:|---:|"]
    for name, block in sorted((stage.get("splits") or {}).items()):
        lines.append("| " + str(name) + " | " + str(block.get("rows")) + " | " +
                     str(block.get("groups")) + " |")

    lines += ["", "## Riferimento armonizzato a 200.1 s", "",
              "Metodo: `compute_summary_features` ufficiale sui primi 200.1 s della",
              "registrazione Demo 2, con il dizionario di analisi ORIGINALE e la sola",
              "finestra resa esplicita. Le 6 feature sono ricalcolate una volta, con",
              "seed fisso.", "", "| Feature | Valore |", "|---|---:|"]
    for name in fc.FEATURES_6:
        lines.append("| " + name + " | " + _fmt((target.get("target") or {}).get(name),
                                                "%.6g") + " |")
    lines += ["", "Departenze dichiarate: " +
              "; ".join(target.get("departures", []) or []) + "."]

    architecture = model.get("architecture") or {}
    lines += ["", "## Architettura (osservato / derivato / scelto)", ""]
    observed = architecture.get("observed_from_checkpoint") or {}
    inferred = architecture.get("inferred_from_checkpoint") or {}
    chosen = architecture.get("chosen_for_this_experiment") or {}
    lines += ["| Classe | Voce | Valore |", "|---|---|---|"]
    for key, value in sorted(observed.items()):
        lines.append("| osservato | " + str(key) + " | " + str(value) + " |")
    for key, value in sorted(inferred.items()):
        lines.append("| derivato | " + str(key) + " | " + str(value) + " |")
    for key, value in sorted(chosen.items()):
        lines.append("| scelto | " + str(key) + " | " + str(value) + " |")
    summary = architecture.get("summary") or {}
    lines += ["", "Rete costruita e verificata: " +
              _fmt(summary.get("n_parameters")) + " parametri, " +
              str(summary.get("coupling_transforms")) + " trasformazioni di coupling, " +
              str(summary.get("lu_transforms")) + " LULinear, uscita del coupling " +
              str(summary.get("final_layer_out_features")) + "."]

    metrics = model.get("metrics") or {}
    scores = metrics.get("log_q_unnormalized") or {}
    lines += ["", "## Diagnostici del density estimator (NSF6)", "",
              "| Split | Righe | log q medio | log q mediano | Frazione finita |",
              "|---|---:|---:|---:|---:|"]
    for name in ("train", "validation", "test"):
        block = scores.get(name) or {}
        lines.append("| " + name + " | " + str(block.get("rows")) + " | " +
                     _fmt(block.get("mean"), "%.4f") + " | " +
                     _fmt(block.get("median"), "%.4f") + " | " +
                     _fmt(block.get("finite_fraction"), "%.4f") + " |")
    lines += ["", "Il punteggio e log q del **conditional density estimator**, non la",
              "densita posteriore normalizzata: la densita propria resta",
              "`not_computed` e non viene inventata."]

    lines += ["", "## Campionamento dei due rami", ""]
    for label, block in (("Controllo ufficiale", control), ("NSF6 ricostruito", nsf6)):
        if not block:
            lines.append("- " + label + ": nessun report di campionamento disponibile.")
            continue
        lines += ["- " + label + ": " + str(block.get("n_samples")) +
                  " campioni, seed " + str(block.get("seed")) + ", campionamento " +
                  _fmt(block.get("sampling_seconds"), "%.1f") + " s; ranking per densita: " +
                  str(block.get("no_posterior_density_ranking")) + "."]
    lines += ["", str((control or {}).get("departure_from_notebook", ""))]

    lines = _ppc_section(lines, root)

    lines += ["", "## Immagini", "",
              "`ppc/figures/candidati/<ramo>_c0NN_sK.png` per OGNI circuito e seme con",
              "dati: traccia del riferimento e traccia della simulazione su pannelli",
              "separati con scale native dichiarate, zoom di burst, profilo normalizzato",
              "allineato al picco. Gallerie complete, confronto di gruppo, le 6 feature e",
              "le metriche di forma sono in `ppc/figures/`. Le simulazioni senza dati",
              "restano contate nella figura degli stati e nel CSV dei candidati.", ""]

    lines += ["## Limiti dichiarati", "",
              "- Il confronto ufficiale-contro-ricostruito non isola da solo l'effetto",
              "  causale delle due feature aggiunte: un NSF4 riaddestrato con la stessa",
              "  ricetta sarebbe un'ablazione secondaria futura.",
              "- Il PPC e armonizzato su un unico riferimento reale: nessuna",
              "  generalizzazione ad altri organoidi o preparazioni.",
              "- Le ampiezze native del riferimento e delle simulazioni non sono",
              "  calibrate fra loro: si confrontano forma, distribuzione e metriche",
              "  descrittive, non l'ampiezza assoluta.",
              "- Le soglie della diagnostica morfologica sono esplorative e non",
              "  validate biologicamente.",
              "- I burst spontanei non devono coincidere nel tempo con il riferimento:",
              "  il confronto e statistico, non di fase.",
              "- I file pesanti (pesi, staged, simulation_raw) restano nella cartella",
              "  del run sul cluster.",
              ]
    (root / "RAPPORTO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    archive = root / "nsf_ricostruzione_da_condividere.tar.gz"
    included = 0
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.is_symlink() or path == archive:
                continue
            relative = path.relative_to(root).as_posix()
            if any(part in relative for part in EXCLUDED_PARTS):
                continue
            if path.suffix in EXCLUDED_SUFFIXES:
                continue
            if path.stat().st_size >= MAX_MEMBER_BYTES:
                continue
            tar.add(path, arcname=ARCHIVE_ROOT + "/" + relative)
            included += 1
    return {"archive": str(archive), "included_files": included,
            "run_status_missing": not (root / "run_status.json").is_file()}


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    root = Path(argv[0]) if argv else Path(__file__).parent
    result = collect(root)
    print("Report: " + result["archive"] + " (" + str(result["included_files"]) +
          " file)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
