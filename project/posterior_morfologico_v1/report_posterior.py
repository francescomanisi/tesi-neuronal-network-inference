#!/usr/bin/env python3
"""Report compatto del run: RAPPORTO.md + archivio leggero da condividere.

Regge anche i casi degeneri: run_status.json assente (job morto prima di scrivere
lo stato), cartelle mancanti, PPC non eseguito. In quei casi lo dichiara invece di
fallire o di inventare un esito.

L'archivio esclude per progetto i file pesanti (pesi dei modelli, dataset staged,
pickle delle simulazioni): le loro posizioni sono documentate nel report.
"""
import json
import sys
import tarfile
from pathlib import Path

MAX_MEMBER_BYTES = 30 * 1024 * 1024
EXCLUDED_SUFFIXES = (".npz", ".pt", ".pickle")
EXCLUDED_PARTS = ("cython_cache", "matplotlib_cache")


def _read(root, name):
    path = Path(root) / name
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def collect(root):
    root = Path(root)
    status = _read(root, "run_status.json")
    missing_status = not status
    if missing_status:
        status = {"state": "unknown_missing_run_status",
                  "exception": ("run_status.json assente: il job e terminato prima di "
                                "scrivere lo stato. Consultare i log SLURM.")}
    stage = _read(root, "staged/stage_report.json")
    training = _read(root, "models/training_report.json")
    target = _read(root, "target/target.json")
    prior = _read(root, "models/prior_report.json")
    selftest = _read(root, "selftest/selftest_report.json")
    comparison = _read(root, "models/predictive_score_comparison.json")

    lines = [
        "# Posterior temporale + morfologico (4 vs 6 feature)",
        "",
        "Addestramento **esplorativo esplicitamente etichettato**. La provenienza di tutti "
        "i batch del training non e certificata: nessun risultato qui e una certificazione "
        "di provenienza o di validazione scientifica.",
        "Esperimento **grezzo a 6 feature**: non e un posterior condizionato sulla forma "
        "d'onda del burst.",
        "",
        "Stato: " + str(status.get("state", "incompleto")),
        "Exit code: " + str(status.get("exit_code")),
        "Errore: " + str(status.get("exception", "nessuno")),
        "Input modificati durante il run: " + str(status.get("changed_inputs", [])),
        "",
        "## Smoke test reale di sbi (prima dello staging)",
        "",
    ]
    if selftest:
        lines += ["Versione sbi: " + str(selftest.get("sbi_version")),
                  "Byte sintetici (nessun risultato scientifico): " +
                  str(selftest.get("synthetic_smoke_only")), "",
                  "| Variante | Feature | Campioni esportati | log q finito |",
                  "|---|---|---:|---:|"]
        for label, block in sorted(selftest.get("variants", {}).items()):
            lines.append("| " + label + " | " + ", ".join(block.get("features", [])) + " | " +
                         str(block.get("sampled_rows")) + " | " +
                         str(block.get("estimator_score_finite_fraction")) + " |")
    else:
        lines.append("Nessun selftest registrato: l'ambiente sbi non e stato verificato "
                     "in questo run.")

    lines += ["", "## Conteggi dello staging (QC stretto)", "",
              "| Misura | Valore |", "|---|---:|"]
    counts = stage.get("counts", {})
    for key in ("rows_total", "rows_accepted", "early_stopped_true", "early_stop_unknown",
                "duration_not_exact", "bursts_below_min", "theta_nonfinite",
                "feature_nonfinite", "feature_out_of_domain"):
        if key in counts:
            lines.append("| " + key + " | " + str(counts[key]) + " |")
    lines += ["", "Split per hash di theta (stesso circuito mai in due split):", "",
              "| Split | Righe | Gruppi |", "|---|---:|---:|"]
    for name, block in stage.get("splits", {}).items():
        lines.append("| " + name + " | " + str(block.get("rows")) + " | " +
                     str(block.get("groups")) + " |")

    lines += ["", "## Target a 200.1 s", "",
              "Metodo: `compute_summary_features` ufficiale con la configurazione di analisi "
              "fornita nel pacchetto heldout e riusata dallo stadio predittivo. "
              "Configurazione usata come **ipotesi di confronto**: non prova che ogni batch "
              "del training usasse le stesse impostazioni.", "",
              "| Feature | Valore |", "|---|---:|"]
    for name, value in target.get("target", {}).items():
        lines.append("| " + name + " | " + str(value) + " |")

    lines += ["", "## Prior fornito", "",
              "SHA256 osservato: `" + str(prior.get("sha256")) + "`",
              "Hash corrispondente all'atteso: " + str(prior.get("sha256_matched_expected")),
              "Corrispondenza con PRIOR_CONTRACT.json: " +
              str(prior.get("contract", {}).get("matches_contract")),
              "Righe staged fuori supporto: " +
              str(prior.get("staged_support_check", {}).get("n_outside")),
              "Limiti mai dedotti dai campioni: " +
              str(prior.get("bounds_never_inferred_from_samples")), ""]

    lines += ["", "## Modelli addestrati", "",
              "| Modello | Feature | Righe train | log q val. (media) | log q test (media) |",
              "|---|---|---:|---:|---:|"]
    for variant in training.get("variants", []):
        metrics = variant.get("metrics", {})
        lines.append("| " + variant.get("name", "?") + " | " +
                     ", ".join(variant.get("features", [])) + " | " +
                     str(variant.get("rows", {}).get("train")) + " | " +
                     str(metrics.get("declared_validation_mean_log_q_unnormalized")) + " | " +
                     str(metrics.get("test_mean_log_q_unnormalized")) + " |")
    if training.get("variants"):
        lines += ["",
                  "Early stopping: esterno, guidato dalla split di **validazione dichiarata**; "
                  "l'early stopping interno di sbi e neutralizzato e la split di test non "
                  "entra mai nell'addestramento.",
                  "",
                  "Il punteggio e il **conditional density estimator** (log q, non "
                  "normalizzato rispetto alla troncatura del prior); la densita posteriore "
                  "propria e riportata separatamente su un sottoinsieme limitato. I due "
                  "diagnostici non vengono fusi."]
    if comparison:
        lines += ["",
                  "Confronto predittivo (stesse righe e split; stesso spazio dei 28 parametri): "
                  "delta validazione = " +
                  str(comparison.get("declared_validation_delta_mean_log_q_unnormalized")) +
                  ", delta test = " + str(comparison.get("test_delta_mean_log_q_unnormalized")),
                  "Il confronto non e una probabilita calibrata e non dimostra la "
                  "riproduzione del plateau o della coda."]

    lines += ["", "## Ricontrollo predittivo (stadio separato)", ""]
    ppc_reports = sorted(root.glob("ppc/*/ppc_report.json"))
    ppc_status = sorted(root.glob("ppc/*/ppc_status.json"))
    if ppc_reports:
        for path in ppc_reports:
            block = json.loads(path.read_text(encoding="utf-8"))
            lines.append("- " + path.parent.name + ": candidati " + str(block.get("n_candidates")) +
                         ", analizzati " + str(block.get("analyzed")) + ", stati " +
                         str(block.get("states")))
    elif ppc_status:
        for path in ppc_status:
            block = json.loads(path.read_text(encoding="utf-8"))
            lines.append("- " + path.parent.name + ": " + str(block.get("state")) +
                         " (PPC non completato)")
    else:
        lines.append("PPC non eseguito in questo run. Lo stadio esiste ma non e stato "
                     "lanciato: nessuna evidenza di forma d'onda e disponibile.")

    lines += ["", "## Limiti dichiarati", "",
              "- L'estimand e una posterior **condizionata al sottoinsieme che supera il QC**: "
              "selezione dichiarata, non campionamento uniforme delle configurazioni.",
              "- Il training non contiene waveform grezze: 6 feature sono un esperimento "
              "grezzo di morfologia, non un condizionamento completo sulla forma.",
              "- `burst_mean_fr_mean` e la media del rapporto rate medio/altezza del picco nel "
              "codice verificato: rapporto adimensionale, non altezza in unita confrontabili.",
              "- Un numero di sottopicchi negativo e trattato come valore non interpretabile.",
              "- Il pacchetto heldout ufficiale resta riservato e non entra in training, "
              "scaler o early stopping.",
              "- L'inferenza fuori dal supporto osservato non e affidabile e non viene "
              "promessa; la diagnosi di supporto usa solo il train.",
              "- I file pesanti restano nella cartella del run: `models/*/posterior.pickle`, "
              "`models/*/density_estimator_state.pt`, `models/*/density_estimator.pickle`, "
              "`staged/*.npz`, `ppc/*/candidates/*/simulation_raw.pickle`.",
              ]
    (root / "RAPPORTO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    archive = root / "report_posterior_morfologico_da_condividere.tar.gz"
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
            tar.add(path, arcname="posterior_morfologico_v1/" + relative)
            included += 1
    print("Report: " + str(archive) + " (" + str(included) + " file)")
    return {"archive": str(archive), "included_files": included,
            "run_status_missing": missing_status}


if __name__ == "__main__":
    collect(Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent))
