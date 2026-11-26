#!/usr/bin/env python3
"""Ricalcolo del target a 200.1 s con la procedura ufficiale AutoMIND.

Logica congelata da project/controllo_training_originale/check_original.py
(funzione target_for_tables): stessa finestra 200.1 s, stesso seed 20241121,
stessa configurazione di analisi fornita nel pacchetto heldout, stessi output
indipendenti disabilitati (do_spikes, do_psd, do_pca). Le impostazioni burst
restano quelle fornite.

Questa configurazione e una ipotesi di confronto documentata: NON prova che ogni
batch del training usasse le stesse impostazioni.

Richiede l'ambiente AutoMIND sull'HPC: in locale lo script rifiuta di girare.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
import pickle
import pprint
import sys
import zipfile
from pathlib import Path

import numpy as np

import feature_contract as fc

BASE = Path("/scratch1/fmanisi/automind_sara_test")
BENCH = "benchmark_riferimento/demo2_20260918T152400Z_n6wWa2"
TARGET_SEED = 20241121
HELDOUT_CSV = "heldout/3285553_MK1_summary_data_merged.csv"


class TargetError(RuntimeError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_official_modules():
    """Ordine di import del preflight riuscito: sim prima di utils.

    Lo stesso ordine del benchmark_demo2_v1 verificato evita differenze di
    inizializzazione dei moduli AutoMIND/Brian2.
    """
    try:
        import brian2  # noqa: F401
        import automind  # noqa: F401
        from automind.sim import b2_interface, runners  # noqa: F401
        from automind.utils import analysis_utils, data_utils, dist_utils  # noqa: F401
        from automind.analysis import spikes_summary  # noqa: F401
    except ImportError as exc:
        raise TargetError(
            "AutoMIND non importabile in questo ambiente: " + str(exc) +
            ". Il ricalcolo del target avviene solo nel job HPC.") from exc
    return analysis_utils, spikes_summary


def verify_analysis_module(base, ledger, module):
    """L'analysis_utils importata deve coincidere con quella del benchmark riuscito."""
    env_path = base / BENCH / "provenance" / "environment.json"
    if not env_path.is_file():
        raise TargetError("Environment del benchmark non trovato: " + str(env_path))
    recorded = json.loads(env_path.read_text(encoding="utf-8"))
    expected = recorded.get("modules", {}).get("automind.utils.analysis_utils", {}).get("sha256")
    if not expected:
        raise TargetError("Hash di automind.utils.analysis_utils assente dal benchmark")
    observed = sha256(module.__file__)
    if observed != expected:
        raise TargetError("automind.utils.analysis_utils diversa dal benchmark riuscito")
    ledger[str(Path(module.__file__).resolve())] = observed
    return {"module_path": str(Path(module.__file__).resolve()), "sha256": observed,
            "matches_benchmark": True}


def recompute(base, out, spikes_path=None, heldout_zip=None, prior_contract=None):
    base = Path(base)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ledger = {}
    analysis_utils, _ = load_official_modules()
    provenance = verify_analysis_module(base, ledger, analysis_utils)

    spikes_path = Path(spikes_path or (base / BENCH / "target" / "spikes_seconds.pickle"))
    if not spikes_path.is_file():
        raise TargetError("Spike del riferimento Demo 2 non trovate: " + str(spikes_path))
    heldout_zip = Path(heldout_zip or (base / "heldout.zip"))
    if not heldout_zip.is_file():
        raise TargetError("heldout.zip non trovato: " + str(heldout_zip))

    ledger[str(heldout_zip.resolve())] = sha256(heldout_zip)
    with zipfile.ZipFile(heldout_zip) as archive:
        if archive.testzip() is not None:
            raise TargetError("CRC dell'archivio heldout non valido")
        held_params = pickle.loads(
            archive.read("heldout/3285553_MK1_params_dict_analysis_updated.pickle"))
        heldout_prior = pickle.loads(archive.read("heldout/3285553_prior.pickle"))
        default_params = archive.read("heldout/3285553_params_dict_default.pickle")
    (out / "heldout_default_params.pickle").write_bytes(default_params)
    (out / "heldout_params.txt").write_text(pprint.pformat(held_params), encoding="utf-8")

    contract_path = Path(prior_contract or (Path(__file__).parent / "PRIOR_CONTRACT.json"))
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    names = list(heldout_prior.names)
    if names != contract["names"]:
        raise TargetError("Ordine/nomi dei parametri del prior heldout diversi dal contratto")

    with spikes_path.open("rb") as handle:
        spikes = pickle.load(handle)
    if not isinstance(spikes, dict) or "t_end" not in spikes:
        raise TargetError("Pickle degli spike del riferimento in formato inatteso")
    ledger[str(spikes_path.resolve())] = sha256(spikes_path)

    working = deepcopy(spikes)
    working["t_end"] = 200.1
    options = deepcopy(held_params)
    for key in ("do_spikes", "do_psd", "do_pca"):
        options["params_analysis"][key] = False
    options["params_analysis"]["do_bursts"] = True
    np.random.seed(TARGET_SEED)
    result = analysis_utils.compute_summary_features(working, options)
    frame = result["summary_bursts"]
    if len(frame) != 1:
        raise TargetError("Il riferimento a 200.1 s non produce una singola riga di burst")
    row = frame.iloc[0].to_dict()

    missing = [name for name in fc.FEATURES_6 if name not in row]
    if missing:
        raise TargetError("Feature del target assenti: " + ", ".join(missing))
    values = np.asarray([row[name] for name in fc.FEATURES_6], dtype=float)
    if not np.isfinite(values).all():
        raise TargetError("Target con valori non finiti")
    if not fc.valid_mask(values[None, :], fc.FEATURES_6)[0]:
        raise TargetError("Target fuori dominio: " + str(dict(zip(fc.FEATURES_6, values))))

    # La stessa configurazione di analisi e gli stessi oggetti intermedi vengono
    # salvati: lo stadio predittivo deve usare esattamente questa configurazione,
    # non una versione modificata a mano.
    with (out / "analysis_options.pickle").open("wb") as handle:
        pickle.dump(options, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with (out / "pop_rates.pickle").open("wb") as handle:
        pickle.dump(result["pop_rates"], handle, protocol=pickle.HIGHEST_PROTOCOL)
    with (out / "burst_stats.pickle").open("wb") as handle:
        pickle.dump(result["summary_burst_stats"], handle, protocol=pickle.HIGHEST_PROTOCOL)
    quality = {}
    try:
        import quality_core
        summary, rows, profiles, epochs, accepted = quality_core.analyze(
            result["pop_rates"], result["summary_burst_stats"], "target_demo2_200.1s")
        quality = {"state": summary.get("state"),
                   "qc_accepted_epochs": summary.get("qc_accepted_epochs"),
                   "settings_version": quality_core.SETTINGS["version"]}
        (out / "quality_summary.json").write_text(
            json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False,
                       default=str) + "\n", encoding="utf-8")
        np.savez_compressed(out / "quality_profiles.npz", **{
            key: value for key, value in profiles.items()}, epochs=epochs,
            accepted_index=accepted)
    except ImportError as exc:
        quality = {"state": "quality_core_unavailable", "error": str(exc)}
    except Exception as exc:  # la diagnostica morfologica non deve invalidare il target
        quality = {"state": "quality_core_failed", "error": type(exc).__name__ + ": " + str(exc)}

    report = {
        "duration_s": 200.1, "seed": TARGET_SEED,
        "method": "official compute_summary_features with heldout updated analysis configuration",
        "heldout_analysis_configuration_used_as_hypothesis": True,
        "training_configuration_provenance_verified": False,
        "disabled_independent_outputs": ["do_spikes", "do_psd", "do_pca"],
        "burst_settings_changed": False,
        "feature_order": fc.FEATURES_6,
        "target": dict(zip(fc.FEATURES_6, values.tolist())),
        "target_transformed": dict(zip(
            fc.FEATURES_6, fc.transform(values[None, :], fc.FEATURES_6)[0].tolist())),
        "provenance": provenance,
        "heldout_rows_used_for_selection": False,
        "heldout_used_only_for_configuration_metadata": True,
        "protected_inputs": ledger,
        "saved_for_predictive_stage": {
            "analysis_options_pickle": "analysis_options.pickle",
            "pop_rates_pickle": "pop_rates.pickle",
            "burst_stats_pickle": "burst_stats.pickle",
            "quality_profiles_npz": "quality_profiles.npz",
            "coherent_with_target": True,
        },
        "quality_diagnostic": quality,
    }
    (out / "target.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ricalcolo del target a 200.1 s.")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--spikes", type=Path, default=None)
    parser.add_argument("--heldout-zip", type=Path, default=None)
    parser.add_argument("--prior-contract", type=Path, default=None)
    args = parser.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        print("Avviso: ricalcolo del target fuori da un job SLURM.", file=sys.stderr)
    report = recompute(args.base, args.out, args.spikes, args.heldout_zip, args.prior_contract)
    print(json.dumps(report["target"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
