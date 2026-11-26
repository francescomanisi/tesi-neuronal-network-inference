#!/usr/bin/env python3
"""Riferimento armonizzato: stessa registrazione Demo 2, primi 200.1 s, 6 feature.

Scelte dichiarate (nessuna e silenziosa):

- sorgente: gli spike del riferimento ufficiale del benchmark Demo 2
  (`benchmark_riferimento/demo2_.../target/spikes_seconds.pickle`), con fallback
  su `input_corrente_automind.npz` convertito con la funzione ufficiale;
- durata: primi 200.1 s ESPLICITI (gli spike oltre il limite vengono esclusi);
- dizionario di analisi: `5065886_MK1_params_dict_analysis_updated.pickle`
  ORIGINALE, hash obbligatorio; due modifiche dichiarate: finestra
  `analysis_window` (originale `[5.1, null]` -> `[5.1, 200.1]`) e `do_pca=False`.
  La PCA originale richiede 100 componenti su un riferimento con 64 serie; le
  sei feature di burst sono calcolate prima della PCA nel codice AutoMIND.
  Riferimento e simulazioni usano identiche opzioni salvate;
- seed di analisi fisso (le funzioni ufficiali di burst usano `np.random`);
- le 6 feature sono ricalcolate UNA volta con le funzioni ufficiali.

Questo e un PPC ARMONIZZATO, non la riproduzione bit-per-bit del target a 250 s del
notebook: tutte le differenze sono elencate in `target.json`.
"""
import argparse
from copy import deepcopy
import json
import os
import pickle
import pprint
import sys
from pathlib import Path

import numpy as np

import feature_contract as fc
import quality_core
import trace_utils

BASE = Path("/scratch1/fmanisi/automind_sara_test")
BENCHMARK = "benchmark_riferimento/demo2_20260918T152400Z_n6wWa2"
NATIVE_RECORDING = "input_corrente_automind.npz"
PARAMS_PICKLE = "demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
PARAMS_SHA256 = "fed9705649ad395e495491f534a94977368fdbc7759495f318f13bc83420f38f"

T_END = 200.1
ANALYSIS_WINDOW = [5.1, T_END]
ANALYSIS_SEED = 2026093003


class TargetError(RuntimeError):
    pass


def sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_official_modules():
    """Ordine di import verificato: brian2, sim, poi utils (import circolare noto)."""
    try:
        import brian2  # noqa: F401
        import automind  # noqa: F401
        from automind.sim import b2_interface, runners  # noqa: F401
        from automind.utils import analysis_utils, data_utils  # noqa: F401
        from automind.analysis import spikes_summary  # noqa: F401
    except ImportError as exc:
        raise TargetError(
            "AutoMIND non importabile in questo ambiente: " + str(exc) +
            ". Il ricalcolo del target avviene solo nel job HPC.") from exc
    return analysis_utils, data_utils, spikes_summary


def verify_analysis_module(base, ledger, module):
    """L'analysis_utils importata deve coincidere con quella del benchmark riuscito."""
    env_path = Path(base) / BENCHMARK / "provenance" / "environment.json"
    if not env_path.is_file():
        raise TargetError("Environment del benchmark non trovato: " + str(env_path))
    recorded = json.loads(env_path.read_text(encoding="utf-8"))
    expected = recorded.get("modules", {}).get("automind.utils.analysis_utils", {}).get(
        "sha256")
    if not expected:
        raise TargetError("Hash di automind.utils.analysis_utils assente dal benchmark")
    observed = sha256(module.__file__)
    if observed != expected:
        raise TargetError("automind.utils.analysis_utils diversa dal benchmark riuscito")
    ledger[str(Path(module.__file__).resolve())] = observed
    return {"module_path": str(Path(module.__file__).resolve()), "sha256": observed,
            "matches_benchmark": True}


def load_reference_spikes(base, data_utils, spikes_path=None, npz_path=None):
    """Spike del riferimento Demo 2: pickle del benchmark, con fallback sull'npz."""
    base = Path(base)
    source, payload = None, None
    candidate = Path(spikes_path) if spikes_path else base / BENCHMARK / "target" / (
        "spikes_seconds.pickle")
    if candidate.is_file():
        with candidate.open("rb") as handle:
            payload = pickle.load(handle)
        source = str(candidate)
        if not isinstance(payload, dict) or "exc_spikes" not in payload:
            raise TargetError(
                "Spike di riferimento in formato inatteso (manca exc_spikes): " + source)
        t_end = float(payload.get("t_end", 0.0))
    else:
        candidate = Path(npz_path) if npz_path else base / NATIVE_RECORDING
        if not candidate.is_file():
            raise TargetError(
                "Riferimento Demo 2 non trovato ne come spikes_seconds.pickle ne come " +
                str(candidate))
        with np.load(candidate, allow_pickle=True) as archive:
            spikes = deepcopy(archive["spikes"])
            fs = float(archive["fs"].item())
            t_end = float(archive["t_end"].item())
            name = str(archive["recording_name"].item())
        payload = data_utils.convert_spike_array_to_dict(spikes, fs, "exc_spikes")
        payload["t_end"] = t_end
        source = str(candidate) + " (convertito con convert_spike_array_to_dict: " + name + ")"
    return payload, {"source": source, "t_end_native_s": t_end,
                     "series": len(payload["exc_spikes"]),
                     "spikes_total": int(sum(len(np.asarray(v)) for v in
                                             payload["exc_spikes"].values()))}


def analysis_configuration(params_pickle):
    """Copia del dizionario originale con le due modifiche esplicite del PPC.

    Le sei feature sono prodotte nel ramo `do_bursts` di AutoMIND. La PCA viene
    eseguita dopo quel ramo e non e usata nel target o nelle metriche PPC.
    Sul riferimento a 64 serie `n_pcs=100` del file originale genera ValueError;
    disabilitiamo la PCA senza ridurne arbitrariamente il numero di componenti.
    """
    if not params_pickle.is_file():
        raise TargetError("Dizionario di analisi originale assente: " + str(params_pickle))
    observed_sha = sha256(params_pickle)
    if observed_sha != PARAMS_SHA256:
        raise TargetError("SHA256 del dizionario di analisi diverso dall'atteso: " +
                          observed_sha)
    with params_pickle.open("rb") as handle:
        params = pickle.load(handle)
    original_window = params["params_analysis"].get("analysis_window")
    original_do_pca = params["params_analysis"].get("do_pca")
    original_n_pcs = params["params_analysis"].get("n_pcs")
    if not bool(params["params_analysis"].get("do_bursts")):
        raise TargetError("Il dizionario originale non abilita l'analisi dei burst")
    analysis = deepcopy(params)
    analysis["params_analysis"]["analysis_window"] = list(ANALYSIS_WINDOW)
    analysis["params_analysis"]["do_pca"] = False
    return analysis, {
        "params_path": str(params_pickle.resolve()), "params_sha256": observed_sha,
        "original_analysis_window": list(original_window) if original_window else None,
        "used_analysis_window": list(ANALYSIS_WINDOW),
        "original_do_pca": original_do_pca,
        "original_n_pcs": original_n_pcs,
        "used_do_pca": False,
        "pca_reason": ("Le sei feature del confronto vengono calcolate dal ramo "
                       "do_bursts prima della PCA. Il job precedente e fallito "
                       "per n_pcs=100 con sole 64 serie nel riferimento; la PCA "
                       "accessoria e disabilitata sia sul target sia nel PPC."),
        "departure": ("`analysis_window` originale [5.1, null] resa esplicita a "
                      "[5.1, 200.1]: riferimento e simulazioni condividono la stessa "
                      "finestra; `do_pca` disabilitato per evitare la PCA accessoria "
                      "impossibile sul riferimento a 64 serie. Le altre chiavi "
                      "del dizionario restano invariate."),
        "changed_analysis_keys": ["analysis_window", "do_pca"],
    }


def _burst_axes(burst_stats):
    peaks = np.asarray(burst_stats.get("burst_times", []), dtype=float)
    heights = np.asarray(burst_stats.get("burst_heights", []), dtype=float)
    if peaks.shape != heights.shape:
        heights = np.array([], dtype=float)
    return peaks, heights


def recompute(base=BASE, out=None, spikes_path=None, npz_path=None, params_path=None,
              seed=ANALYSIS_SEED):
    base, out = Path(base), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ledger = {}
    analysis_utils, data_utils, spikes_summary = load_official_modules()
    provenance = verify_analysis_module(base, ledger, analysis_utils)

    reference, reference_info = load_reference_spikes(base, data_utils, spikes_path,
                                                      npz_path)
    ledger[reference_info["source"].split(" ")[0]] = sha256(
        reference_info["source"].split(" ")[0])
    clipped = trace_utils.truncate_spikes(reference, T_END)
    clipped_info = {
        "native_t_end_s": reference_info["t_end_native_s"],
        "used_t_end_s": T_END,
        "spikes_dropped_after_limit": int(
            reference_info["spikes_total"] - sum(len(v) for v in clipped["exc_spikes"].values())),
        "spikes_used": int(sum(len(v) for v in clipped["exc_spikes"].values())),
    }
    if clipped_info["spikes_used"] <= 0:
        raise TargetError("Nessuno spike del riferimento nei primi 200.1 s")

    params_path = Path(params_path) if params_path else base / PARAMS_PICKLE
    analysis, configuration = analysis_configuration(params_path)
    ledger[str(Path(params_path).resolve())] = configuration["params_sha256"]

    np.random.seed(int(seed))
    computed = analysis_utils.compute_summary_features(deepcopy(clipped), analysis)
    frame = computed.get("summary_bursts")
    if frame is None or len(frame) != 1:
        rows = 0 if frame is None else len(frame)
        raise TargetError(
            "Il riferimento a 200.1 s non produce una riga di burst (righe: " +
            str(rows) + "): nessun target inventato")
    row = frame.iloc[0].to_dict()
    missing = [name for name in fc.FEATURES_6 if name not in row]
    if missing:
        raise TargetError("Feature del target assenti: " + ", ".join(missing))
    values = np.asarray([row[name] for name in fc.FEATURES_6], dtype=float)
    if not np.isfinite(values).all():
        raise TargetError("Target con valori non finiti")
    if not fc.valid_mask(values[None, :], fc.FEATURES_6)[0]:
        raise TargetError("Target fuori dominio: " +
                          str(dict(zip(fc.FEATURES_6, values.tolist()))))

    pop_rates = computed["pop_rates"]
    burst_stats = computed["summary_burst_stats"]
    rate_t, rate_y = trace_utils.validate_trace(pop_rates["t_ds"],
                                                pop_rates["avgpop_rate"])
    harmonized_t, harmonized_y = trace_utils.harmonized_rate(
        clipped["exc_spikes"], spikes_summary.bin_population_spikes, t_start=0.0,
        t_end=T_END)
    cross_check = {
        "official_analysis_trace_samples": int(len(rate_t)),
        "harmonized_bin_trace_samples": int(len(harmonized_t)),
        "max_abs_difference": float(np.max(np.abs(
            np.interp(harmonized_t, rate_t, rate_y) - harmonized_y))),
        "note": ("La traccia dei pannelli e quella dell'analisi ufficiale; la "
                 "binarizzazione armonizzata e usata come controprova indipendente."),
    }

    quality = {}
    try:
        summary, rows, profiles, epochs, accepted = quality_core.analyze(
            pop_rates, burst_stats, "target_demo2_200.1s")
        quality = {"state": summary.get("state"),
                   "qc_accepted_epochs": summary.get("qc_accepted_epochs"),
                   "settings_version": quality_core.SETTINGS["version"]}
        _json(out / "quality_summary.json", {"summary": summary, "rows": rows})
        np.savez_compressed(out / "quality_profiles.npz",
                            **dict(profiles), epochs=epochs, accepted_index=accepted)
    except Exception as exc:
        quality = {"state": "quality_core_failed",
                   "error": type(exc).__name__ + ": " + str(exc)}

    peaks, heights = _burst_axes(burst_stats)
    np.savez_compressed(out / "reference_trace.npz", t=rate_t, rate=rate_y,
                        burst_times=peaks, burst_heights=heights)
    with (out / "analysis_options.pickle").open("wb") as handle:
        pickle.dump(analysis, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with (out / "pop_rates.pickle").open("wb") as handle:
        pickle.dump(pop_rates, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with (out / "burst_stats.pickle").open("wb") as handle:
        pickle.dump(burst_stats, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with (out / "spikes_seconds_200p1.pickle").open("wb") as handle:
        pickle.dump(clipped, handle, protocol=pickle.HIGHEST_PROTOCOL)

    report = {
        "method": "compute_summary_features ufficiale su spike Demo 2, primi 200.1 s",
        "duration_s": T_END,
        "analysis_seed": int(seed),
        "feature_order": fc.FEATURES_6,
        "temporal_features": fc.FEATURES_4,
        "morphological_features": fc.FEATURES_MORPH,
        "target": dict(zip(fc.FEATURES_6, values.tolist())),
        "target_transformed": dict(zip(
            fc.FEATURES_6, fc.transform(values[None, :], fc.FEATURES_6)[0].tolist())),
        "reference": reference_info,
        "clipping": clipped_info,
        "configuration": configuration,
        "provenance": provenance,
        "trace_cross_check": cross_check,
        "quality_diagnostic": quality,
        "departures": [
            ("Finestra di analisi della registrazione resa esplicita a 200.1 s "
             "(originale [5.1, null])."),
            ("PCA accessoria disabilitata in riferimento e simulazioni: il "
             "dizionario originale chiede 100 componenti ma il riferimento "
             "contiene 64 serie. Le sei feature di burst sono calcolate prima "
             "della PCA nel codice AutoMIND."),
            ("Il baseline storico del notebook usava un orizzonte di 250 s: qui e "
             "riferimento storico, non il target di confronto."),
            ("Le due feature morfologiche sono ricalcolate con la stessa funzione "
             "ufficiale delle quattro temporali."),
        ],
        "not_bitwise_notebook_reproduction": True,
        "protected_inputs": ledger,
        "saved_for_predictive_stage": {
            "analysis_options_pickle": "analysis_options.pickle",
            "pop_rates_pickle": "pop_rates.pickle",
            "burst_stats_pickle": "burst_stats.pickle",
            "reference_trace_npz": "reference_trace.npz",
            "quality_profiles_npz": "quality_profiles.npz",
            "quality_summary_json": "quality_summary.json",
        },
        "coherent_with_target": True,
    }
    _json(out / "target.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Riferimento armonizzato a 200.1 s.")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--spikes", type=Path, default=None)
    parser.add_argument("--npz", type=Path, default=None)
    parser.add_argument("--params", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=ANALYSIS_SEED)
    args = parser.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        print("Avviso: ricalcolo del target fuori da un job SLURM.", file=sys.stderr)
    report = recompute(args.base, args.out, args.spikes, args.npz, args.params, args.seed)
    print(pprint.pformat(report["target"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
