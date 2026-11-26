#!/usr/bin/env python3
"""Esperimento delimitato: 100 circuiti, confronto di selezione, nuovi seed."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from contextlib import redirect_stdout, redirect_stderr
import inspect
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import benchmark_core as b
import morphology_core as m
import search_protocol as p


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate_raw(raw, target, label, out):
    """Solo analisi degli spike; nessun PSD/PCA superfluo per questo esperimento."""
    from automind.analysis import spikes_summary
    rates, bursts, observation = m.harmonized(raw[1], target["params"], spikes_summary)
    summary, events, profile = m.describe(rates, bursts, label, "harmonized")
    m.compare(summary, profile, target["summary"], target["profile"])
    summary.update(observation)
    values = p.timing_features(bursts)
    summary["timing_features_common_window"] = values
    summary["eligible"] = False
    summary["analysis_state"] = "insufficient_bursts_or_nonpositive_timing"
    if values is not None:
        if summary["usable_epochs"] < 3:
            summary["analysis_state"] = "insufficient_morphology_epochs"
        else:
            summary.update(p.scores(values, summary["peak_rate_median"], summary["normalized_profile_rmse"], target["timing"], target["summary"]["peak_rate_median"]))
            summary.update(eligible=True, analysis_state="evaluated")
    b.save_json(out/"metrics.json", summary)
    b.save_json(out/"events.json", events)
    b.save_json(out/"burst_summary.json", {key:bursts.get(key, []) for key in ("burst_times", "burst_widths", "burst_width_ips", "burst_heights")})
    if profile:
        np.savez_compressed(out/"profile.npz", time_relative_s=m.GRID, **profile)
    return summary


def run_one(task):
    cid, folder_text, target_path = task
    folder = Path(folder_text).resolve()
    _, _ = b.simulate_one((cid, str(folder)))
    status = read_json(folder/"status.json")
    status["eligible"] = False
    if status["state"] != "simulated":
        return cid, status["state"]
    if status.get("early_stopped") or status.get("actual_sim_time_s", 0) < 200:
        status["state"] = "early_stopped"
        b.save_json(folder/"status.json", status)
        return cid, status["state"]
    try:
        with (folder/"analysis.log").open("w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
            target = b.load_pickle(target_path)
            raw = b.load_pickle(folder/"simulation_raw.pickle")
            metrics = evaluate_raw(raw, target, str(cid), folder)
        status.update(metrics)
        status["state"] = metrics["analysis_state"]
    except Exception:
        status.update(state="analysis_error", error=traceback.format_exc())
    b.save_json(folder/"status.json", status)
    return cid, status["state"]


def run_pool(tasks, workers):
    if not tasks:
        return
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(run_one, task):task for task in tasks}
        for future in as_completed(futures):
            cid, folder, _ = futures[future]
            try:
                _, state = future.result()
                print(f"{cid}: {state}", flush=True)
            except Exception:
                path = Path(folder)/"status.json"
                status = read_json(path)
                status.update(state="worker_error", eligible=False, error=traceback.format_exc())
                b.save_json(path, status)


def make_task(folder, params, target_path, cid, arm, phase, seed, source_id=None):
    folder.mkdir(parents=True, exist_ok=False)
    b.save_pickle(folder/"params_input.pickle", params)
    b.save_json(folder/"status.json", {"candidate_id":cid, "arm":arm, "phase":phase, "random_seed":seed,
        "source_candidate_id":source_id, "state":"queued", "eligible":False, "requested_sim_time_s":200.1})
    return cid, str(folder.resolve()), str(target_path.resolve())


def plot_selected(run, selected, target):
    errors = []
    for item in selected:
        folder = run/"discovery"/item["candidate_id"]
        if not (folder/"profile.npz").exists():
            continue
        try:
            with np.load(folder/"profile.npz") as data:
                profile = {k:data[k] for k in data.files if k != "time_relative_s"}
            m.plot_pair(run, item["candidate_id"], "discovery", profile, target["profile"], read_json(folder/"metrics.json"), target["summary"])
        except Exception:
            errors.append({"candidate_id":item["candidate_id"], "error":traceback.format_exc()})
    return errors


def execute(args):
    import torch
    import pandas as pd
    import brian2 as b2
    import automind
    from automind.inference import inferer
    from automind.utils import data_utils, dist_utils
    from automind.analysis import spikes_summary
    from automind.sim import runners, b2_models, b2_interface
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Eseguire con il launcher SLURM incluso")
    run, old = args.output.resolve(), args.baseline.resolve()
    if run == old or old in run.parents:
        raise ValueError("Output non puo essere nella cartella benchmark originale")
    run.mkdir(parents=True, exist_ok=True)
    with (run/"execution.lock").open("x") as lock:
        lock.write(b.utc())
    for name in ("provenance", "target", "tables", "figures", "discovery", "validation", "historical_baseline"):
        (run/name).mkdir(exist_ok=True)
    protected = {}
    status = {"state":"initializing", "started_utc":b.utc(), "training":False, "n_discovery":100, "max_simulations":121}
    b.save_json(run/"protocol.json", p.PROTOCOL)
    b.save_json(run/"run_status.json", status)
    code = 1
    try:
        torch.set_num_threads(1)
        environment = m.load_recorded(old/"provenance/environment.json", protected, "json")
        for mod in (inferer, data_utils, dist_utils, spikes_summary, runners, b2_models, b2_interface):
            path = Path(inspect.getsourcefile(mod)).resolve()
            expected = environment["modules"][mod.__name__]["sha256"]
            if b.sha256(path) != expected:
                raise ValueError("Codice AutoMIND cambiato dal benchmark: "+mod.__name__)
            protected[str(path)] = expected
        expected_inputs = m.load_recorded(old/"provenance/input_hashes_before.json", protected, "json")
        post_path = args.models.resolve()/b.MODEL_FILES["posterior"]
        params_path = args.models.resolve()/b.MODEL_FILES["params_dict_analysis_updated"]
        for path in (post_path, params_path):
            if expected_inputs.get(str(path)) != b.sha256(path):
                raise ValueError("Input diverso dal benchmark: "+str(path))
        posterior = m.load_recorded(post_path, protected)
        params = m.load_recorded(params_path, protected)
        if list(posterior.x_bounds_and_transforms) != p.FEATURES or len(posterior.names) != 28:
            raise ValueError("Contratto del posterior diverso da 4 feature / 28 parametri")
        reference = m.load_recorded(old/"target/reference_check.json", protected, "json")
        analysis = m.load_recorded(old/"target/analysis.pickle", protected)
        spikes = m.load_recorded(old/"target/spikes_seconds.pickle", protected)
        state_features, raw_features = b.feature_vector(analysis[0])
        transformed, standard, xo_tensor = b.transformed_features(analysis[0], posterior, dist_utils, torch)
        if state_features != "valid" or not np.allclose(raw_features, b.EXPECTED_RAW, rtol=0, atol=1e-4) or not np.allclose(standard, b.EXPECTED_STANDARD, rtol=0, atol=2e-4):
            raise ValueError("Controllo del riferimento non superato")
        if reference["recording_name"] != "LFP_Sp_161223.mat":
            raise ValueError("Registrazione non ufficiale")
        b.save_json(run/"target/conditioning.json", {"features":p.FEATURES, "raw":raw_features, "transformed":transformed, "standardized":standard, "source_reference":reference})
        if not np.isclose(float(params["params_settings"]["sim_time"]/b2.second), 200.1):
            raise ValueError("Durata diversa da 200.1 s")
        if not np.isclose(params["params_analysis"]["smooth_std"], .005) or not np.isclose(float(params["params_analysis"]["dt_poprate"]/b2.second), .001):
            raise ValueError("Parametri analisi diversi da quelli verificati")
        rates, bursts, obs = m.harmonized(spikes, params, spikes_summary)
        summary, events, profile = m.describe(rates, bursts, "reference", "harmonized")
        timing = p.timing_features(bursts)
        if timing is None or summary["usable_epochs"] < 3:
            raise ValueError("Riferimento non valutabile sulla finestra comune")
        summary.update(obs)
        target = {"params":params, "summary":summary, "profile":profile, "timing":timing}
        target_path = run/"target/evaluation.pickle"
        b.save_pickle(target_path, target)
        b.save_json(run/"target/evaluation.json", {"summary":summary, "timing":timing, "events":events})
        np.savez_compressed(run/"target/profile.npz", time_relative_s=m.GRID, **profile)
        b.capture_provenance(run, [automind, inferer, data_utils, dist_utils, spikes_summary, runners, b2_models, b2_interface], {"search_circuits.py":Path(__file__)})
        del analysis, spikes, rates

        # Mantiene anche il circuito storico come confronto, con parametri congelati.
        old_status = m.load_recorded(old/"candidates/001/status.json", protected, "json")
        original_raw = m.load_recorded(old/"candidates/001/simulation_raw.pickle", protected)
        if protected[str((old/"candidates/001/simulation_raw.pickle").resolve())] != old_status["raw_sha256"]:
            raise ValueError("Il circuito storico 1 e cambiato")
        old_params = m.load_recorded(old/"candidates/001/params_input.pickle", protected)
        old_metrics = evaluate_raw(original_raw, target, "old_001", run/"historical_baseline")
        old_metrics.update(candidate_id="old_001", arm="historical", phase="historical")
        b.save_json(run/"historical_baseline/status.json", old_metrics)
        del original_raw

        tasks, exported = [], []
        status["state"] = "sampling"
        b.save_json(run/"run_status.json", status)
        for arm, factor, sample_seed in p.ARMS:
            data_utils.set_all_seeds(sample_seed)
            cfg = {"name":arm, "oversample_factor":factor, "do_sample_map":False, "do_sample_pmean":False}
            df, sample_details = inferer.sample_from_posterior(posterior, posterior, p.N_PER_ARM, xo_tensor, cfg)
            if len(df) != p.N_PER_ARM:
                raise ValueError("Numero di campioni inatteso")
            for name in posterior.names:
                df[name] = pd.to_numeric(df[name], errors="raise").astype(np.float64)
            if not np.isfinite(df[posterior.names].to_numpy(float)).all():
                raise ValueError("Parametri non finiti")
            df.insert(0, "params_settings.batch_seed", sample_seed)
            df.insert(1, "params_settings.random_seed", p.DISCOVERY_SEEDS)
            template = deepcopy(params)
            template["params_analysis"]["analysis_window"] = [.1, None]
            configs = data_utils.fill_params_dict(template, df, posterior.as_dict, p.N_PER_ARM)
            for index, config in enumerate(configs):
                cid = f"{arm}_{index+1:03d}"
                tasks.append(make_task(run/"discovery"/cid, config, target_path, cid, arm, "discovery", p.DISCOVERY_SEEDS[index]))
                exported.append({"candidate_id":cid, "arm":arm, **df.iloc[index].to_dict()})
            b.save_pickle(run/"provenance"/f"samples_{arm}.pickle", (df,sample_details))
        b.save_json(run/"tables/parameters.json", exported)
        pd.DataFrame(exported).to_csv(run/"tables/parameters.csv", index=False, float_format="%.17g")
        workers = min(20, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
        if workers < 1:
            raise ValueError("CPU non disponibili")
        status.update(state="discovery", workers=workers)
        b.save_json(run/"run_status.json", status)
        run_pool(tasks, workers)
        rows = [read_json(run/"discovery"/cid/"status.json") for cid, _, _ in tasks]
        b.save_json(run/"tables/discovery.json", rows)
        selected = p.select(rows)
        selection = {"protocol_sha256":b.sha256(run/"protocol.json"), "selected_before_validation":selected,
                     "pareto_ids":p.pareto_ids(rows), "frozen_utc":b.utc()}
        b.save_json(run/"selection.json", selection)
        selection_hash = b.sha256(run/"selection.json")
        status["plot_errors"] = plot_selected(run, selected, target)
        # Nuovi semi fissati prima della discovery. Nessuna riselezione sui loro risultati.
        validation_tasks = []
        for chosen in selected + [{"candidate_id":"old_001", "arm":"historical", "selected_by":["baseline"]}]:
            cid = chosen["candidate_id"]
            source_params = old_params if cid == "old_001" else b.load_pickle(run/"discovery"/cid/"params_input.pickle")
            for seed in p.VALIDATION_SEEDS:
                config = deepcopy(source_params)
                config["params_settings"]["random_seed"] = seed
                config["params_analysis"]["early_stopped"] = False
                vid = f"{cid}_seed{seed}"
                validation_tasks.append(make_task(run/"validation"/vid, config, target_path, vid, chosen["arm"], "validation", seed, source_id=cid))
        status.update(state="validation", selected_count=len(selected), validation_runs=len(validation_tasks))
        b.save_json(run/"run_status.json", status)
        run_pool(validation_tasks, workers)
        validation = [read_json(run/"validation"/cid/"status.json") for cid, _, _ in validation_tasks]
        b.save_json(run/"tables/validation.json", validation)
        for row in validation:
            folder = run/"validation"/row["candidate_id"]
            if (folder/"profile.npz").exists():
                try:
                    with np.load(folder/"profile.npz") as data:
                        pr = {k:data[k] for k in data.files if k != "time_relative_s"}
                    m.plot_pair(run, row["candidate_id"], "validation", pr, target["profile"], row, target["summary"])
                except Exception:
                    status["plot_errors"].append({"candidate_id":row["candidate_id"], "error":traceback.format_exc()})
        if b.sha256(run/"selection.json") != selection_hash:
            raise RuntimeError("La selezione congelata e cambiata durante la verifica")
        errors = [r["candidate_id"] for r in rows+validation if r.get("state") in ("simulation_error", "simulator_empty_return", "worker_error", "analysis_error")]
        final_state = "completed_with_errors" if errors else ("completed_for_review" if selected else "completed_no_eligible_new_circuits")
        status.update(state=final_state, errors=errors,
            discovery_evaluable=sum(p.eligible(r) for r in rows), validation_evaluable=sum(p.eligible(r) for r in validation),
            selection_frozen=True, selection_sha256=selection_hash, total_simulations=len(tasks)+len(validation_tasks))
        code = 4 if errors else 0
    except Exception:
        status.update(state="failed", error=traceback.format_exc())
        traceback.print_exc()
    finally:
        changed = []
        for path, digest in protected.items():
            if not Path(path).is_file() or b.sha256(path) != digest:
                changed.append(path)
        status.update(protected_inputs_checked=len(protected), changed_inputs=changed, finished_utc=b.utc(), exit_code=code)
        if changed:
            code = 5
            status.update(state="input_integrity_failed", exit_code=code)
        b.save_json(run/"provenance/protected_inputs.json", protected)
        b.save_json(run/"run_status.json", status)
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    sys.exit(execute(parser.parse_args()))
