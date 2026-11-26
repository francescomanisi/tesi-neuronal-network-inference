#!/usr/bin/env python3
"""Un task PPC: un circuito del posterior, un seme, una simulazione MK1.

Identico al percorso di training per quanto riguarda osservazione ed estrazione:
stessa simulazione a 200.1 s, stesso raggruppamento in 60 canali, stesso backend
MK1. Nessun filtro con il rilevatore ufficiale e nessuna selezione dei circuiti:
il circuito e quello in posizione `draw_index` nell'ordine di estrazione.
"""
import argparse
from copy import deepcopy
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import pickle
import time
import traceback

import numpy as np

import cohort_task
import json_safe
import observation
import prior_guard


def utc():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def run_task(folder, options, params_pickle, prior_pickle, prior_sha256, cache_dir):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    cohort_task.update_status(folder, state="starting", arm=task["arm"],
                              target=task["target"], draw_index=int(task["draw_index"]),
                              seed=int(task["seed"]), started_utc=utc(),
                              worker_pid=os.getpid())
    with (folder / "worker.log").open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                return _run(folder, task, options, params_pickle, prior_pickle,
                            prior_sha256, cache_dir, started)
            except Exception:
                cohort_task.update_status(folder, state="simulation_error",
                                          reason=traceback.format_exc(),
                                          wall_seconds=time.monotonic() - started,
                                          finished_utc=utc())
                traceback.print_exc()
                return "simulation_error"


def _run(folder, task, options, params_pickle, prior_pickle, prior_sha256, cache_dir,
         started):
    import brian2 as b2
    from automind.sim import b2_interface, runners
    from automind.utils import data_utils

    import mk1_backend

    identity = {"row_id": -1, "theta": task["theta"], "random_seed": task["seed"],
                "batch_seed": task["batch_seed"], "mode": "new"}
    prior, prior_sha, matched = prior_guard.load_prior(prior_pickle, prior_sha256,
                                                       require_match=True)
    if not matched:
        raise ValueError("Hash del prior non corrispondente")
    with Path(params_pickle).open("rb") as handle:
        params_sim = pickle.load(handle)
    expected = cohort_task.build_params(identity, params_sim, prior, data_utils)
    backend = mk1_backend.Backend(options)
    with (folder / "params_input.pickle").open("wb") as handle:
        pickle.dump(expected, handle, protocol=pickle.HIGHEST_PROTOCOL)
    cache = Path(cache_dir) if cache_dir else (folder / "cython_cache")
    cache.mkdir(parents=True, exist_ok=True)
    b2.start_scope()
    b2_interface.set_b2_cache(str(cache), True)
    cohort_task.update_status(folder, state="simulating")
    raw_path=folder/"simulation_raw.pickle"
    if raw_path.is_file():
        with raw_path.open("rb") as handle: result=pickle.load(handle)
    else:
        result=runners.run_simulator(deepcopy(expected))
        temporary=folder/"simulation_raw.pickle.tmp"
        with temporary.open("wb") as handle:
            pickle.dump(result,handle,protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary,raw_path)
    if not isinstance(result, (tuple, list)) or len(result) != 3:
        raise ValueError("Formato restituito da run_simulator inatteso")
    params_out, spikes, _ = result
    # L'early stopping e un esito biologico/QC e puo accorciare la simulazione: va
    # verificato PRIMA del confronto di durata, altrimenti una terminazione
    # anticipata verrebbe scambiata per un guasto tecnico di durata.
    if bool((params_out.get("params_analysis") or {}).get("early_stopped", False)):
        cohort_task.update_status(
            folder, state="early_stopped",
            reason=("simulazione terminata presto (QC biologico): controllata prima "
                    "del confronto di durata"),
            wall_seconds=time.monotonic() - started, finished_utc=utc())
        return "early_stopped"
    duration = float(params_out["params_settings"]["sim_time"])
    if not np.isclose(duration, observation.BENCHMARK_DURATION_S, rtol=0,
                      atol=observation.DURATION_ATOL):
        cohort_task.update_status(folder, state="duration_mismatch",
                                  reason="Durata diversa dai 200.1 s del benchmark",
                                  wall_seconds=time.monotonic() - started)
        return "duration_mismatch"
    if not spikes:
        cohort_task.update_status(folder, state="simulator_empty_return",
                                  reason=("Nessuna popolazione restituita: NON e assenza "
                                          "biologica di burst."),
                                  wall_seconds=time.monotonic() - started)
        return "simulator_empty_return"
    report = cohort_task.identity_report(expected, expected, params_out)
    json_safe.write_json(folder / "identity_report.json", report)
    if not report["ok"]:
        cohort_task.update_status(folder, state="reuse_mismatch",
                                  reason="parametri del simulatore diversi da quelli di ingresso",
                                  identity=report, wall_seconds=time.monotonic() - started)
        return "reuse_mismatch"
    spikes = {key: value for key, value in spikes.items() if key != "t_end"}
    spikes["t_end"] = duration
    channels, group_info = observation.group_to_channels(spikes)
    record, trace = backend.extract(channels, observation.SIM_SPIKE_FS,
                                    observation.BENCHMARK_DURATION_S)
    np.savez_compressed(folder / "rate_trace.npz", t=trace["t"], rate=trace["rate"],
                        burst_times=trace["burst_times"],
                        burst_heights=trace["burst_heights"])
    state = "analyzed" if record["state"] == "measured" else record["state"]
    if state not in cohort_task.DEFINITIVE_OUTCOMES:
        state = "missing_features"
    analysis = {
        "task": task["task"], "arm": task["arm"], "target": task["target"],
        "draw_index": int(task["draw_index"]), "seed": int(task["seed"]),
        "state": state, "features": record["features"],
        "outcome": record["outcome"],
        "batch_seed": int(task["batch_seed"]),
        "feature_order": record["feature_order"], "rate": record["rate"],
        "burst": record["burst"], "detection": record["detection"],
        "observation": group_info, "backend": record["provenance"],
        "actual_sim_time_s": duration, "trace_saved": True,
        "wall_seconds": time.monotonic() - started, "finished_utc": utc(),
    }
    json_safe.write_json(folder / "analysis.json", analysis)
    cohort_task.update_status(folder, state=state, features=record["features"],
                              anchored_bursts=record["burst"]["anchored"],
                              wall_seconds=analysis["wall_seconds"], finished_utc=utc())
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description="Un task PPC del pilota.")
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--options", required=True, type=Path)
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args(argv)
    state = run_task(args.folder, args.options, args.params, args.prior,
                     args.prior_sha256, args.cache)
    print("state=" + str(state))
    return cohort_task.exit_code_for_state(state)


if __name__ == "__main__":
    raise SystemExit(main())
