"""Fork verificato del run fix3: riusa gli artefatti completi, riparte dal sampling.

Non modifica il run originale. Copia modelli/staging/analisi e solo i riepiloghi
della coorte; non copia ne riesegue i raw della coorte o il training.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np

import direct_training
import feature_contract as fc
import json_safe
import run_identity

INHERITED_PHASES = ("selftest", "cohort_selection", "cohort_completion", "cohort_stage",
                    "training", "real_analysis", "support_gate")
PROTECTED = ("feature_contract.py", "prior_guard.py", "observation.py", "cohort.py",
             "cohort_task.py", "cohort_pipeline.py", "cohort_stage.py", "direct_training.py",
             "nsf_training.py", "nsf_builder.py", "mk1_backend.py", "detector_v42.py",
             "detector_v41.py", "detector_v4.py", "detector_v2.py", "procedura.py",
             "spikes_summary_official.py", "real_analysis.py", "support_gate.py",
             "sample_export.py", "ppc_task.py", "ppc_run.py", "UTSA_INPUTS.json",
             "PRIOR_CONTRACT.json", "PROTOCOL_PILOTA.json")
REQUIRED_MODELS = ("model.json", "posterior.pickle", "density_estimator.pickle",
                   "density_estimator_state.pt")


class RecoveryError(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_contract(package):
    return read(Path(package)/"RECOVERY_SOURCE.json")


def validate_staged_models(source):
    """Verifica array reali contro gli hash registrati dai due fit completati."""
    source = Path(source)
    for fit, seed in (("fit1", 202610171), ("fit2", 202610172)):
        folder = source/"models"/fit
        for name in REQUIRED_MODELS:
            if not (folder/name).is_file():
                raise RecoveryError("Modello incompleto sull'HPC: " + str(folder/name))
        meta = read(folder/"model.json")
        if (meta["seed"] != seed or meta["features"] != fc.FEATURES_4 or
                meta["theta_order"] != fc.THETA_NAMES):
            raise RecoveryError("Contratto del modello diverso: " + fit)
        for split in ("train", "validation", "test"):
            expected = meta["identity"]["splits"][split]
            with np.load(source/"staged"/(split+".npz"), allow_pickle=False) as data:
                for key in ("row_id", "theta", "features"):
                    digest = direct_training.sha256_array(np.asarray(data[key]))
                    if digest != expected[key+"_sha256"]:
                        raise RecoveryError("Staging non corrispondente al modello: " +
                                            fit+"/"+split+"/"+key)
                if len(data["theta"]) != expected["rows"]:
                    raise RecoveryError("Conteggio staging diverso: " + split)


def validate_source(source, package):
    source, package = Path(source).resolve(), Path(package).resolve()
    contract = load_contract(package)
    if (source/"execution.lock").exists():
        raise RecoveryError("Run sorgente occupato: nessun recupero durante un job attivo")
    status = read(source/"run_status.json")
    if status.get("state") != "failed" or not str(status.get("exception", "")).startswith(
            "ExportError: Feature del bersaglio assenti:"):
        raise RecoveryError("Questo recupero e riservato al blocco di sampling del fix3")
    for relative, expected in contract["file_sha256"].items():
        if run_identity.sha256_file(source/relative) != expected:
            raise RecoveryError("Artefatto sorgente cambiato: " + relative)
    if run_identity.code_manifest(source/"code")["digest"] != contract["code_digest"]:
        raise RecoveryError("Snapshot sorgente diverso dal fix3 verificato")
    for name in PROTECTED:
        if run_identity.sha256_file(source/"code"/name) != run_identity.sha256_file(package/name):
            raise RecoveryError("Codice scientifico modificato: recupero non ammesso per " + name)
    for phase in INHERITED_PHASES:
        if read(source/"phases"/(phase+".json")).get("state") != "completed":
            raise RecoveryError("Fase sorgente incompleta: " + phase)
    census = read(source/"cohort"/"census.json")
    if (census.get("definitive") != 1024 or census.get("technical_failures") != 0 or
            census.get("unfinished") != 0):
        raise RecoveryError("Coorte sorgente non completa")
    validate_staged_models(source)
    return contract


def safe_files(root):
    root = Path(root)
    if root.is_symlink():
        raise RecoveryError("Cartella sorgente simbolica non ammessa: " + str(root))
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RecoveryError("Link simbolico non ammesso: " + str(path))
        if path.is_file() and not any(part in ("__pycache__", "checkpoints")
                                      for part in path.relative_to(root).parts):
            yield path


def prepare(source, output, package):
    source, output, package = Path(source).resolve(), Path(output).resolve(), Path(package).resolve()
    if (output == source or output.is_relative_to(source) or source.is_relative_to(output)):
        raise RecoveryError("La nuova cartella deve essere separata dal run sorgente")
    if output.exists() and any(output.iterdir()):
        raise RecoveryError("La cartella di recupero non e vuota: nessuna sovrascrittura")
    contract = validate_source(source, package)
    output.mkdir(parents=True, exist_ok=True)
    copied = {}

    def copy_file(path, relative):
        target = output/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        before = run_identity.sha256_file(path)
        shutil.copy2(path, target)
        if run_identity.sha256_file(target) != before:
            raise RecoveryError("Copia non integra: " + str(relative))
        copied[Path(relative).as_posix()] = before

    for directory in ("models", "staged", "real"):
        for path in safe_files(source/directory):
            copy_file(path, path.relative_to(source))
    for name in ("selection.json", "census.json", "candidates.csv"):
        copy_file(source/"cohort"/name, Path("cohort")/name)
    copy_file(source/"selftest"/"selftest_report.json", Path("selftest/selftest_report.json"))
    for phase in INHERITED_PHASES:
        path = source/"phases"/(phase+".json")
        copy_file(path, path.relative_to(source))
    for relative in ("run_status.json", "job_exit.json", "provenance/code_manifest.json",
                     "provenance/input_fingerprint.json"):
        copy_file(source/relative, Path("provenance/recovery_source")/relative)
    # Manifest scritto per ultimo: un trasferimento interrotto non diventa un run pronto.
    result = {"source_run": str(source), "source_code_digest": contract["code_digest"],
              "inherited_phases": list(INHERITED_PHASES), "copied_sha256": copied,
              "source_fingerprint": read(source/"provenance/input_fingerprint.json"),
              "rule": "coorte,fit e statistiche invariati; ripresa solo dal sampling",
              "ready": True}
    json_safe.write_json(output/"provenance/recovery.json", result)
    return result


def validate_recovery(run, fingerprint, package):
    """Invocata PRIMA di saltare fasi ereditate, anche ad ogni ripresa successiva."""
    run = Path(run)
    record = read(run/"provenance/recovery.json")
    if record.get("ready") is not True or record.get("inherited_phases") != list(INHERITED_PHASES):
        raise RecoveryError("Recupero privo del manifest finale")
    if record["source_code_digest"] != load_contract(package)["code_digest"]:
        raise RecoveryError("Origine del recupero non riconosciuta")
    for relative, expected in record["copied_sha256"].items():
        target = (run/relative).resolve()
        if not target.is_relative_to(run.resolve()) or run_identity.sha256_file(target) != expected:
            raise RecoveryError("Artefatto recuperato cambiato: " + relative)
    previous = deepcopy(record["source_fingerprint"])
    # Unica migrazione ammessa: nuovo codice di coordinamento dichiarato nel fork.
    # Gli hash originali restano nel verbale, mai riscritti nel run sorgente.
    previous["code_digest"] = fingerprint["code_digest"]
    differences = run_identity.compare_fingerprints(previous, fingerprint)
    if differences:
        raise RecoveryError("Input,ambiente o configurazione diversi dal fit recuperato: " +
                            json.dumps(differences[:6]))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--package", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.output is None:
        validate_source(args.source, args.package)
        print("Recupero verificato: modelli e1024 righe completi, ripresa dal sampling.")
    else:
        result = prepare(args.source, args.output, args.package)
        print("Recupero pronto: " + str(args.output) + "; file copiati=" +
              str(len(result["copied_sha256"])))


if __name__ == "__main__":
    main()
