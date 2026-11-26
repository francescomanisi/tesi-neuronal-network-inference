#!/usr/bin/env python3
"""Demo 2 AutoMIND: benchmark limitato e tracciato, da eseguire in SLURM.

Protocollo: notebook ufficiale 43dceb5c4ca8cdada7a6d9014ebdf7697a599c53.
Non cambia il package installato. I pickle devono essere quelli fidati del progetto.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import inspect
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import platform
import pprint
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

COMMIT = "43dceb5c4ca8cdada7a6d9014ebdf7697a599c53"
SOURCE = f"https://github.com/mackelab/automind/blob/{COMMIT}/notebooks/demo-2_automind_inference_from_spikes.ipynb"
FEATURES = ["burst_interval_mean", "burst_interval_cv", "burst_width_mean", "burst_offset_time_mean"]
EXPECTED_RAW = np.array([24.393750, .201014, 1.524269, 1.421244])
EXPECTED_STANDARD = np.array([-.3947, 1.4649, .1235, .5578])
SEED = 20241121
N_SAMPLES = 20
MODEL_FILES = {
    "posterior": "5065886_posterior.pickle",
    "params_dict_analysis_updated": "5065886_MK1_params_dict_analysis_updated.pickle",
    "summary_data_merged": "5065886_MK1_summary_data_merged.csv",
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(json_safe(obj), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_pickle(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_pickle(path):
    with Path(path).open("rb") as f:
        return pickle.load(f)


def command_result(args, cwd=None):
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=40)
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": str(exc)}


def load_reference(path):
    with np.load(path, allow_pickle=True) as f:
        spikes = deepcopy(f["spikes"])
        fs, duration = float(f["fs"].item()), float(f["t_end"].item())
        name = str(f["recording_name"].item())
    if (name, fs, duration) != ("LFP_Sp_161223.mat", 12500., 250.):
        raise ValueError(f"Questo benchmark richiede il riferimento Demo 2: trovati {(name, fs, duration)}")
    if spikes.ndim != 1 or len(spikes) != 64:
        raise ValueError("Attese 64 serie nel riferimento.")
    for train in spikes:
        a = np.asarray(train, dtype=float)
        if a.ndim != 1 or not np.isfinite(a).all() or np.any(a < 0) or np.any(a >= fs * duration) or np.any(np.diff(a) < 0):
            raise ValueError("Timestamp di riferimento non validi.")
    count = sum(len(a) for a in spikes)
    if count != 349705:
        raise ValueError(f"Conteggio riferimento cambiato: {count}, atteso 349705.")
    return spikes, fs, duration, name


def feature_vector(frame):
    """Non confondere una tabella vuota o con NaN con un candidato valido."""
    if frame is None or len(frame) == 0:
        return "insufficient_bursts", None
    if len(frame) != 1 or not all(c in frame for c in FEATURES):
        return "invalid_feature_schema", None
    try:
        values = frame.loc[:, FEATURES].iloc[0].to_numpy(dtype=float, copy=True)
    except (TypeError, ValueError):
        return "non_numeric_features", None
    if not np.isfinite(values).all():
        return "nonfinite_features", values
    if np.any(values <= 0):
        return "nonpositive_log_features", values
    return "valid", values


def demo_distance(raw, target_transformed):
    raw = np.asarray(raw, dtype=float)
    target = np.asarray(target_transformed, dtype=float)
    if raw.shape != (4,) or target.shape != (4,) or not np.isfinite(raw).all() or not np.isfinite(target).all() or np.any(raw <= 0):
        return None
    return float(np.abs(np.log10(raw) - target).sum())


def transformed_features(frame, posterior, dist_utils, torch):
    processed, _, _, _ = dist_utils.preproc_dataframe(
        frame.copy(deep=True), posterior.x_bounds_and_transforms,
        drop_nans=False, replace_infs=True)
    if len(processed) != 1:
        raise ValueError("Preprocessing senza una singola osservazione.")
    transformed = processed.loc[:, FEATURES].iloc[0].to_numpy(dtype=float, copy=True)
    if not np.isfinite(transformed).all():
        raise ValueError("Feature trasformate non finite.")
    with torch.no_grad():
        # Copia esplicita: evita l'alias a un array pandas/NumPy non scrivibile.
        tensor = posterior.x_standardizing_func(torch.tensor(transformed[None, :], dtype=torch.float32))
    standard = tensor.detach().cpu().numpy().copy()
    if standard.shape != (1, 4) or not np.isfinite(standard).all():
        raise ValueError("Tensore standardizzato non valido.")
    return transformed, standard[0], tensor


def capture_provenance(run, modules, source_paths):
    prov = run / "provenance"
    info = {"utc": utc(), "python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "hostname": platform.node(), "source_notebook": SOURCE,
            "packages": {}, "modules": {}, "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")}}
    for package in ("numpy", "scipy", "pandas", "torch", "sbi", "brian2", "automind", "matplotlib"):
        try:
            info["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            info["packages"][package] = "metadata unavailable"
    (prov / "pip_freeze.txt").write_text(pprint.pformat(command_result([sys.executable, "-m", "pip", "freeze"])), encoding="utf-8")
    for module in modules:
        path = Path(inspect.getsourcefile(module) or module.__file__).resolve()
        info["modules"][module.__name__] = {"path": str(path), "sha256": sha256(path)}
        shutil.copy2(path, prov / (module.__name__.replace(".", "_") + path.suffix))
    repo = Path(modules[0].__file__).resolve().parent.parent
    info["git"] = {"root_candidate": str(repo),
                   "commit": command_result(["git", "rev-parse", "HEAD"], repo),
                   "status": command_result(["git", "status", "--porcelain", "--untracked-files=no"], repo)}
    (prov / "git_diff.txt").write_text(pprint.pformat(command_result(["git", "diff", "HEAD", "--", "automind", "notebooks"], repo)), encoding="utf-8")
    notebook = repo / "notebooks" / "demo-2_automind_inference_from_spikes.ipynb"
    if notebook.is_file():
        doc = json.loads(notebook.read_text(encoding="utf-8"))
        info["installed_notebook_sha256"] = sha256(notebook)
        # Archivia sorgenti delle celle, senza immagini incorporate o risultati obsoleti.
        save_json(prov / "installed_notebook_cells.json", [
            {"index": i, "type": c["cell_type"], "source": "".join(c.get("source", []))}
            for i, c in enumerate(doc["cells"])])
    for label, path in source_paths.items():
        path = Path(path)
        if path.is_file():
            shutil.copy2(path, prov / label)
    save_json(prov / "environment.json", info)
    return info


def simulate_one(task):
    """Worker isolato; i dati pesanti restano su disco, non attraversano il Pool."""
    cid, folder_text = task
    folder = Path(folder_text).resolve()
    status_path = folder / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(state="running", started_utc=utc(), worker_pid=os.getpid())
    save_json(status_path, status)
    started = time.monotonic()
    with (folder / "simulator.log").open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                os.chdir(folder)
                import brian2 as b2
                from automind.sim import b2_interface, runners
                b2.start_scope()
                cache = folder / "cython_cache"
                cache.mkdir(exist_ok=False)
                b2_interface.set_b2_cache(str(cache), True)
                params = load_pickle(folder / "params_input.pickle")
                result = runners.run_simulator(params)
                save_pickle(folder / "simulation_raw.pickle", result)
                if not isinstance(result, (tuple, list)) or len(result) != 3 or not isinstance(result[0], dict) or not isinstance(result[1], dict):
                    raise ValueError("Formato restituito da run_simulator inatteso; conservato nel pickle.")
                out_params, spikes, series = result
                status["early_stopped"] = bool(out_params["params_analysis"].get("early_stopped", False))
                status["actual_sim_time_s"] = float(out_params["params_settings"]["sim_time"] / b2.second)
                status["spike_populations"] = [k for k in spikes if k != "t_end"]
                status["spike_count"] = int(sum(len(train) for k, pop in spikes.items() if k != "t_end" for train in pop.values()))
                # La versione ufficiale cattura eccezioni e restituisce {}, {}.
                if not spikes:
                    status["state"] = "simulator_empty_return"
                    status["reason"] = "Nessun dizionario di popolazione restituito: consultare simulator.log; non classificato come assenza biologica di burst."
                else:
                    status["state"] = "simulated"
                status["raw_sha256"] = sha256(folder / "simulation_raw.pickle")
            except Exception:
                status.update(state="simulation_error", reason=traceback.format_exc())
                traceback.print_exc()
            finally:
                status.update(finished_utc=utc(), wall_seconds=time.monotonic() - started)
                save_json(status_path, status)
    return cid, status["state"]


def plot_target(run, analyzed, plt):
    _, rates, bursts = analyzed
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.plot(rates["t_ds"], rates["avgpop_rate"], color=".2", lw=.6)
    times = np.asarray(bursts.get("burst_times", []), dtype=float)
    for t in times:
        ax.axvline(t, color="#bd322b", alpha=.45, lw=.7)
    ax.set(xlim=(0, 250), xlabel="Tempo (s)", ylabel="Rate medio AutoMIND",
           title=f"Riferimento Demo 2: {len(times)} picchi; tutti i dati di ingresso")
    fig.tight_layout()
    fig.savefig(run / "figures" / "target.png", dpi=150)
    plt.close(fig)


def plot_candidate(run, cid, raw, result, target_spikes, target_rates, status, plot_utils, plt):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    plot_utils._plot_raster_pretty(raw[1], XL=[0, 200], every_other=200, fontsize=8, ax=axes[0, 0])
    plot_utils._plot_raster_pretty(target_spikes, plot_inh=False, XL=[0, 200], every_other=50, fontsize=8, ax=axes[0, 1])
    for ax, rates in ((axes[1, 0], result["pop_rates"]), (axes[1, 1], target_rates)):
        ax.plot(rates["t_ds"], rates["avgpop_rate"], color=".2", lw=.6)
        ax.set(xlim=(0, 200), xlabel="Tempo (s)", ylabel="Rate medio AutoMIND")
    max_y = max(axes[1, 0].get_ylim()[1], axes[1, 1].get_ylim()[1])
    for ax in axes[1]:
        ax.set_ylim(0, max_y)
    duration = status.get("actual_sim_time_s", 200.)
    if duration < 200:
        axes[1, 0].axvspan(duration, 200, color=".8", alpha=.8)
        axes[1, 0].text(.98, .95, "Zona grigia: tempo non simulato", transform=axes[1, 0].transAxes, ha="right", va="top", fontsize=8)
    axes[0, 0].set_title(f"Candidato {cid:03d} | {status['state']}")
    axes[0, 1].set_title("Riferimento registrato")
    fig.suptitle("Stessa scala del rate; raster sottocampionati come nella demo (modello 200, dato 50)", fontsize=10)
    fig.tight_layout()
    fig.savefig(run / "figures" / f"candidate_{cid:03d}.png", dpi=140)
    plt.close(fig)


def execute(args):
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=True)
    # Un secondo avvio sullo stesso percorso non deve sovrascrivere alcun esito.
    with (run / "execution.lock").open("x", encoding="utf-8") as f:
        f.write(f"pid={os.getpid()} utc={utc()}\n")
    for name in ("provenance", "target", "candidates", "tables", "figures"):
        (run / name).mkdir(exist_ok=True)
    state = {"state": "initializing", "started_utc": utc(), "source_notebook": SOURCE,
             "batch_seed": SEED, "n_samples": N_SAMPLES, "scientific_fit_validated": False}
    protected = {}
    exit_code = 2
    save_json(run / "run_status.json", state)
    try:
        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("Benchmark completo consentito soltanto in un job SLURM. Usare avvia_benchmark_demo2.sh.")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        import torch
        import automind
        import brian2 as b2
        from automind.sim import b2_interface, runners, b2_models
        from automind.inference import inferer
        from automind.utils import data_utils, analysis_utils, dist_utils, plot_utils
        from automind.analysis import spikes_summary
        from automind.sim.default_configs import MKI_pretty_param_names
        torch.set_num_threads(1)
        models = args.models.resolve()
        reference = args.input.resolve()
        paths = {"root_path": str(models) + "/", **MODEL_FILES}
        protected_paths = [reference] + [models / f for f in MODEL_FILES.values()]
        original_utsa = Path("/scratch1/fmanisi/automind_sara_test/input_corrente_automind.npz")
        if original_utsa.is_file():
            protected_paths.append(original_utsa)
        protected = {str(p): sha256(p) for p in protected_paths}
        save_json(run / "provenance" / "input_hashes_before.json", protected)
        save_json(run / "provenance" / "model_paths.json", paths)
        capture_provenance(run, [automind, data_utils, analysis_utils, dist_utils, plot_utils,
                                inferer, runners, b2_interface, b2_models, spikes_summary],
                           {"demo2_hpc_original.py": original_utsa.parent / "demo2.py",
                            "benchmark_script.py": Path(__file__)})
        spikes, fs, duration, rec_name = load_reference(reference)
        df_existing, posterior, params = data_utils.load_df_posteriors(paths)
        del df_existing
        if list(posterior.x_bounds_and_transforms) != FEATURES:
            raise ValueError("Ordine o identita delle feature differente dalla Demo 2 verificata.")
        save_pickle(run / "provenance" / "params_loaded.pickle", params)
        (run / "provenance" / "params_loaded.txt").write_text(pprint.pformat(params), encoding="utf-8")
        (run / "provenance" / "feature_contract.txt").write_text(pprint.pformat(posterior.x_bounds_and_transforms), encoding="utf-8")
        data_utils.set_all_seeds(SEED)
        spike_dict = data_utils.convert_spike_array_to_dict(spikes, fs, "exc_spikes")
        spike_dict["t_end"] = duration
        # La funzione ufficiale poppa t_end: conserva una copia originale per l'archivio.
        save_pickle(run / "target" / "spikes_seconds.pickle", spike_dict)
        analyzed = analysis_utils.compute_spike_burst_features(deepcopy(spike_dict), deepcopy(params))
        save_pickle(run / "target" / "analysis.pickle", analyzed)
        summary, rates, bursts = analyzed
        summary.to_csv(run / "target" / "all_features.csv", index=False, float_format="%.17g")
        validity, target_raw = feature_vector(summary)
        if validity != "valid":
            raise ValueError("Feature riferimento non valide: " + validity)
        target_transformed, target_standard, xo_tensor = transformed_features(summary, posterior, dist_utils, torch)
        target_info = {"recording_name": rec_name, "fs": fs, "duration_s": duration,
                       "spike_count": sum(len(t) for t in spikes), "features": FEATURES,
                       "raw": target_raw, "transformed": target_transformed, "standardized": target_standard,
                       "burst_times_s": np.asarray(bursts.get("burst_times", []), dtype=float),
                       "raw_atol": 1e-4, "standard_atol": 2e-4,
                       "raw_matches": bool(np.allclose(target_raw, EXPECTED_RAW, rtol=0, atol=1e-4)),
                       "standard_matches": bool(np.allclose(target_standard, EXPECTED_STANDARD, rtol=0, atol=2e-4))}
        save_json(run / "target" / "reference_check.json", target_info)
        np.savez(run / "target" / "feature_vectors.npz", raw=target_raw, transformed=target_transformed, standardized=target_standard)
        plot_target(run, analyzed, plt)
        if not target_info["raw_matches"] or not target_info["standard_matches"]:
            raise ValueError("Il controllo di ingresso prima dell'inferenza non coincide piu con quello gia superato: dettagli in target/reference_check.json.")
        if not np.allclose(np.log10(target_raw), target_transformed, rtol=0, atol=1e-8):
            raise ValueError("Trasformazione diversa da log10: il ranking del notebook richiede revisione esplicita.")

        # Da qui l'ordine RNG segue le celle 16, 18 e 20 del notebook.
        data_utils.set_all_seeds(SEED)
        cfg_sample = {"name": "demo_NPE", "oversample_factor": 200,
                      "do_sample_map": False, "do_sample_pmean": False}
        state.update(state="sampling", target_reference_passed=True, sampling=cfg_sample)
        save_json(run / "run_status.json", state)
        start = time.monotonic()
        df_samples, samples_dict = inferer.sample_from_posterior(
            posterior=posterior, prior=posterior, num_samples=N_SAMPLES,
            x_o=xo_tensor, cfg_algorithm=cfg_sample)
        state["inference_seconds"] = time.monotonic() - start
        save_pickle(run / "samples_returned.pickle", (df_samples, samples_dict))
        if len(df_samples) != N_SAMPLES:
            raise ValueError("Il campionamento non ha restituito 20 candidati.")
        for col in posterior.names:
            df_samples[col] = pd.to_numeric(df_samples[col], errors="raise").astype(np.float64)
        if not np.isfinite(df_samples[posterior.names].to_numpy(dtype=float)).all():
            raise ValueError("Parametri campionati non finiti.")
        _, theta_minmax = dist_utils.standardize_theta(posterior.prior.sample((1,)), posterior)
        fig, axes = plt.subplots(10, 3, figsize=(12, 18))
        plot_utils.plot_params_1D(df_samples[posterior.names].values, theta_minmax, MKI_pretty_param_names,
            (fig, axes), color="k", draw_canvas=True, draw_kde=False, draw_samples=True,
            labelpad=12, draw_median=False, sample_ms=3, sample_alpha=.5)
        fig.tight_layout()
        fig.savefig(run / "figures" / "parameter_candidates.png", dpi=130)
        plt.close(fig)
        random_seeds = np.sort(np.random.choice(a=int(N_SAMPLES * 100), size=N_SAMPLES, replace=False))
        df_samples.insert(0, "params_settings.batch_seed", SEED)
        df_samples.insert(1, "params_settings.random_seed", random_seeds)
        save_pickle(run / "samples_with_seeds.pickle", df_samples)
        export = df_samples.copy()
        export.insert(0, "candidate_id", np.arange(1, N_SAMPLES + 1))
        export.to_csv(run / "tables" / "parameters_with_seeds.csv", index=False, float_format="%.17g")
        params_sim = deepcopy(params)
        params_sim["params_analysis"]["analysis_window"] = [.1, None]
        params_run = data_utils.fill_params_dict(params_sim, df_samples, posterior.as_dict, N_SAMPLES)
        save_pickle(run / "params_all_candidates.pickle", params_run)
        save_pickle(run / "analysis_rng_state.pickle", np.random.get_state())
        state["simulation_protocol"] = {
            "analysis_window": [.1, None],
            "requested_sim_times_s": [float(p["params_settings"]["sim_time"] / b2.second) for p in params_run],
            "random_seeds": random_seeds,
            "duration_override": False,
            "analysis_note": "compute_summary_features ufficiale; se manca t_end puo usare il default interno. Durata effettiva registrata per candidato."}
        cpu_budget = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
        workers = min(N_SAMPLES, cpu_budget, args.workers or cpu_budget)
        if workers < 1:
            raise ValueError("Numero di worker non valido.")
        tasks = []
        for cid, p in enumerate(params_run, 1):
            folder = run / "candidates" / f"{cid:03d}"
            folder.mkdir(exist_ok=False)
            save_pickle(folder / "params_input.pickle", p)
            save_json(folder / "status.json", {"candidate_id": cid, "state": "queued",
                "random_seed": int(random_seeds[cid - 1]), "requested_sim_time_s": float(p["params_settings"]["sim_time"] / b2.second)})
            tasks.append((cid, str(folder)))
        state.update(state="simulating", workers=workers)
        save_json(run / "run_status.json", state)
        # spawn isola Brian/PyTorch; i modelli ufficiali reimpostano b2 e numpy col seed del candidato.
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            futures = {pool.submit(simulate_one, task): task[0] for task in tasks}
            for future in as_completed(futures):
                cid = futures[future]
                try:
                    _, outcome = future.result()
                    print(f"Candidato {cid:03d}: {outcome}", flush=True)
                except Exception:
                    path = run / "candidates" / f"{cid:03d}" / "status.json"
                    item = json.loads(path.read_text(encoding="utf-8"))
                    item.update(state="worker_error", reason=traceback.format_exc())
                    save_json(path, item)
        state["state"] = "analyzing"
        save_json(run / "run_status.json", state)
        np.random.set_state(load_pickle(run / "analysis_rng_state.pickle"))
        rows = []
        for cid, _ in tasks:
            folder = run / "candidates" / f"{cid:03d}"
            item = json.loads((folder / "status.json").read_text(encoding="utf-8"))
            item["eligible_complete_simulation"] = False
            if item["state"] != "simulated":
                rows.append(item)
                continue
            try:
                raw = load_pickle(folder / "simulation_raw.pickle")
                with (folder / "analysis.log").open("w", encoding="utf-8") as log:
                    with redirect_stdout(log), redirect_stderr(log):
                        result = analysis_utils.compute_summary_features(raw[1], raw[0])
                save_pickle(folder / "analysis.pickle", result)
                bursts_sim = result.get("summary_burst_stats", {})
                item["detected_peaks"] = len(bursts_sim.get("burst_times", []))
                validity, values = feature_vector(result.get("summary_bursts"))
                item["feature_state"] = validity
                item["state"] = "early_stopped" if item.get("early_stopped") else validity
                if values is not None:
                    item["raw_features"] = values
                if validity == "valid":
                    item["distance_demo_log_l1"] = demo_distance(values, target_transformed)
                    # Conserva RNG per rendere la diagnostica aggiuntiva ininfluente sul candidato seguente.
                    np_rng, torch_rng = np.random.get_state(), torch.get_rng_state()
                    try:
                        tr, st, _ = transformed_features(result["summary_bursts"], posterior, dist_utils, torch)
                        item["transformed_features"], item["standardized_features"] = tr, st
                        item["distance_standard_l1"] = float(np.abs(st - target_standard).sum())
                        item["distance_standard_l2"] = float(np.linalg.norm(st - target_standard))
                    except Exception:
                        item["diagnostic_preprocessing_error"] = traceback.format_exc()
                    finally:
                        np.random.set_state(np_rng)
                        torch.set_rng_state(torch_rng)
                    item["eligible_complete_simulation"] = not item.get("early_stopped", False)
                rates_sim = result.get("pop_rates", {})
                if "t_ds" in rates_sim:
                    ts = np.asarray(rates_sim["t_ds"], dtype=float)
                    item["analysis_rate_first_s"] = float(ts[0]) if ts.size else None
                    item["analysis_rate_last_s"] = float(ts[-1]) if ts.size else None
                # Grafici fuori dalla sequenza casuale delle analisi.
                np_rng, torch_rng = np.random.get_state(), torch.get_rng_state()
                try:
                    plot_candidate(run, cid, raw, result, spike_dict, rates, item, plot_utils, plt)
                except Exception:
                    item["plot_error"] = traceback.format_exc()
                    plt.close("all")
                finally:
                    np.random.set_state(np_rng)
                    torch.set_rng_state(torch_rng)
            except Exception:
                item.update(state="analysis_error", reason=traceback.format_exc())
            save_json(folder / "status.json", item)
            rows.append(item)
            print(f"Analisi {cid:03d}: {item['state']}", flush=True)
        save_json(run / "tables" / "all_candidates.json", rows)
        table_rows = []
        for item in rows:
            flat = {k: v for k, v in item.items() if not isinstance(v, (dict, list, tuple, np.ndarray))}
            for key, prefix in (("raw_features", "raw"), ("transformed_features", "transformed"), ("standardized_features", "standard")):
                for feature, value in zip(FEATURES, item.get(key, [])):
                    flat[f"{prefix}.{feature}"] = value
            table_rows.append(flat)
        pd.DataFrame(table_rows).to_csv(run / "tables" / "all_candidates.csv", index=False, float_format="%.17g")
        ranked = sorted((x for x in rows if x.get("distance_demo_log_l1") is not None), key=lambda x: (x["distance_demo_log_l1"], x["candidate_id"]))
        eligible = [x for x in ranked if x.get("eligible_complete_simulation")]
        save_json(run / "tables" / "ranking_demo_finite.json", [{"rank": i, **x} for i, x in enumerate(ranked, 1)])
        save_json(run / "tables" / "ranking_complete_simulations.json", [{"rank": i, **x} for i, x in enumerate(eligible, 1)])
        # Nessuna soglia arbitraria di 'buon fit': i valori restano da valutare scientificamente.
        counts = {}
        for x in rows:
            counts[x["state"]] = counts.get(x["state"], 0) + 1
        state.update(candidate_states=counts, finite_demo_distances=len(ranked),
                     eligible_complete_simulations=len(eligible),
                     best_complete_candidate=eligible[0]["candidate_id"] if eligible else None)
        has_errors = any(x["state"] in ("simulation_error", "simulator_empty_return", "worker_error", "analysis_error", "invalid_feature_schema", "non_numeric_features") for x in rows)
        state["state"] = "completed_with_errors" if has_errors else ("completed_for_review" if eligible else "completed_no_eligible_models")
        exit_code = 4 if has_errors else (0 if eligible else 3)
    except Exception:
        state.update(state="failed", error=traceback.format_exc())
        (run / "error.txt").write_text(state["error"], encoding="utf-8")
        traceback.print_exc()
    finally:
        changed = []
        for path, digest in protected.items():
            try:
                if sha256(path) != digest:
                    changed.append(path)
            except OSError:
                changed.append(path)
        state.update(finished_utc=utc(), protected_inputs_checked=bool(protected), changed_inputs=changed)
        if changed:
            state["state"], exit_code = "input_integrity_failed", 5
        state["exit_code"] = exit_code
        save_json(run / "run_status.json", state)
        print(f"Stato: {state['state']} | output: {run}", flush=True)
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)
    return execute(args)


if __name__ == "__main__":
    sys.exit(main())
