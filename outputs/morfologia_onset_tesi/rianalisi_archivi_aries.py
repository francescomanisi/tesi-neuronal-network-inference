"""Rianalisi di dati salvati e raccolta delle tracce per le figure della tesi."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--core", required=True, type=Path)
ap.add_argument("--base", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--only-observations", action="store_true")
args = ap.parse_args()
sys.path.insert(0, str(args.core.resolve()))
from onset_analysis import analyze, shape_distance, temporal_distance, fc
from run_audit import clean, trace

base = args.base.resolve()
nsf = base / "nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o"
ref_dir = nsf / "target"
reobs = nsf / "esplorazione_morfologia_v1_20261002T102048Z"
round_dir = base / "round_mirato/20261002T154651Z_round_mirato1/tasks"
figure_names = ("tr_row0974067", "tr_row0155550", "tr_row0650358", "tr_row0158218")
sys.path.insert(1, str(base.parent / "tesi_automind/automind"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_project_pickle(path, expected=None):
    with path.open("rb") as stream:
        if expected is not None:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Hash diverso dal manifesto originale")
            stream.seek(0)
        return pickle.load(stream)


def emit(stream, row):
    stream.write(json.dumps(clean(row), allow_nan=False) + "\n")
    stream.flush()


def metrics(t, rate, peaks, label, temporal):
    branches, profiles, events, _ = analyze(t, rate, peaks, label)
    for branch in ("historical", "onset_quiet"):
        result = branches[branch]
        profile = profiles[branch]
        result["S"] = shape_distance(result["flat"], REF[branch]["flat"])
        result["RMSE"] = (float(np.sqrt(np.mean((profile - REF_PROFILE[branch]) ** 2)))
                          if profile is not None and result["epochs_used"] >= 3 else None)
    return {"T": temporal_distance(temporal, TARGET),
            "historical": branches["historical"], "onset_quiet": branches["onset_quiet"],
            "peaks_detected": len(events), "onsets_detected": sum("onset_s" in e for e in events)}


def archived_case(row):
    from automind.analysis import spikes_summary
    label = row["case"]
    folder = Path(row["folder"]).resolve()
    if not folder.is_relative_to(base):
        raise ValueError("Percorso fuori dal progetto")
    source = folder / "simulation_raw.pickle"
    record = {"case": label, "group": row["group"], "archived_state": row["state"],
              "source": str(source), "input_sha256": row.get("sha256"), "peaks_source": row.get("peaks_source")}
    if row.get("peaks") is None:
        return {**record, "state": "excluded_in_source"}
    try:
        if not row.get("sha256"):
            raise ValueError("Manca l'hash di provenienza della simulazione")
        raw = load_project_pickle(source, row["sha256"])
        t, rate = spikes_summary.bin_population_spikes(raw[1]["exc_spikes"], t_start=0, t_end=200.0,
                                                        dt=.001, return_fr=True, smooth_std=.005,
                                                        downsample_factor=None)
        peaks = np.asarray(row["peaks"], dtype=float)
        record.update(metrics(t, rate, peaks, label, row["temporal"]))
        if row["group"] == "benchmark" and record["onset_quiet"]["epochs_used"] >= 3:
            np.savez_compressed(args.out / (label + ".npz"), t=t, rate=rate, peaks=peaks)
        return {**record, "state": "read"}
    except Exception as error:
        return {**record, "state": "failed", "error": f"{type(error).__name__}: {error}"}


def observations(payload):
    from automind.utils import analysis_utils
    import misura_mea as mm

    source = nsf / "ppc/candidates" / payload["task"] / "simulation_raw.pickle"
    try:
        status = read(source.with_name("status.json"))
        expected = status.get("raw_sha256")
        stored = load_project_pickle(source, expected)
        spikes = stored[1] if isinstance(stored, (list, tuple)) else stored
        options = load_project_pickle(reobs / "analysis_options_psd.pickle")
    except (OSError, ValueError, TypeError, pickle.UnpicklingError) as error:
        return [{"task": payload["task"], "variant": variant, "repeat": rep, "source": str(source),
                 "state": "failed", "error": f"{type(error).__name__}: {error}"}
                for variant, rep in payload["variants"]]
    opts = options["params_analysis"]
    opts["do_psd"] = False  # Lo spettro per S viene calcolato dallo stesso codice onset.
    opts["do_spikes"] = False  # Le feature dei singoli spike train non entrano nel calcolo.
    rows = []
    for variant, rep in payload["variants"]:
        try:
            rng = np.random.default_rng([payload["seed"], mm.VARIANTS.index(variant), rep])
            observed, _ = mm.observe(spikes, variant, rng, payload["ref_rate"])
            np.random.seed(2026093003)
            data = analysis_utils.compute_summary_features(observed, options)
            rates = data["pop_rates"]
            peaks = np.asarray(data["summary_burst_stats"]["burst_times"], dtype=float)
            summaries = data["summary_bursts"]
            official = summaries.iloc[0].to_dict() if len(summaries) else {}
            if not isinstance(rates, dict):
                raise TypeError("Formato pop_rates inatteso")
            row = metrics(rates["t_ds"], rates["avgpop_rate"], peaks, payload["task"], official)
            row["official"] = {name: official.get(name) for name in fc.FEATURES_4}
            row["state"] = "read"
        except Exception as error:
            row = {"state": "failed", "error": f"{type(error).__name__}: {error}"}
        rows.append({"task": payload["task"], "variant": variant, "repeat": rep, "source": str(source), **row})
    return rows


def observation_inputs():
    import misura_mea as mm

    plan = read(nsf / "ppc/ppc_plan.json")["items"]
    seeds = {row["task"]: 1000 + k for k, row in enumerate(plan)}
    reference = load_project_pickle(ref_dir / "spikes_seconds_200p1.pickle")
    ref_rate, _ = mm.reference_channel_rate(reference)
    historical = reobs / "misure_per_variante.csv"
    with historical.open(encoding="utf-8-sig", newline="") as stream:
        previous = [row for row in csv.DictReader(stream) if row["source"] == "ppc"]
    by_task = {}
    for row in previous:
        if row["variant"] not in mm.VARIANTS or not row.get("repeat"):
            continue
        by_task.setdefault(row["task"], []).append((row["variant"], int(row["repeat"])))
    payloads = [{"task": task, "variants": variants, "ref_rate": ref_rate, "seed": seeds[task]}
                for task, variants in by_task.items()]
    return payloads, previous


def main():
    import brian2
    from automind.sim import b2_interface, runners
    from automind.analysis import spikes_summary
    from automind.utils import analysis_utils

    if args.out.resolve().is_relative_to(base):
        raise ValueError("I risultati devono essere fuori dall'albero dei sorgenti")
    args.out.mkdir(parents=True, exist_ok=False)
    global REF, REF_PROFILE, TARGET
    rt, rr, rp = trace(ref_dir / "reference_trace.npz", target=True)
    REF, REF_PROFILE, _, _ = analyze(rt, rr, rp, "reference")
    TARGET = read(ref_dir / "target.json")["target"]
    provenance = {"reference": str(ref_dir / "reference_trace.npz"), "automind_spikes_summary": {
        "path": str(spikes_summary.__file__),
        "sha256": hashlib.sha256(Path(spikes_summary.__file__).read_bytes()).hexdigest()}}
    (args.out / "fonti_aries.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if not args.only_observations:
            figure_data = {"reference__t": rt, "reference__rate": rr, "reference__peaks": rp}
            for label in figure_names:
                source = round_dir / label / "rate_trace.npz"
                provenance[label] = str(source)
                for name, array in zip(("t", "rate", "peaks"), trace(source)):
                    figure_data[label + "__" + name] = array
            np.savez_compressed(args.out / "tracce_figure.npz", **figure_data)
            (args.out / "fonti_aries.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
            tasks = read(Path(__file__).with_name("case_inputs.json"))
            with (args.out / "ricerca_archivi.jsonl").open("x", encoding="utf-8") as stream:
                for row in pool.map(archived_case, tasks, chunksize=3):
                    emit(stream, row)
            print("Benchmark e ricerca archiviata completati", flush=True)
        inputs, previous = observation_inputs()
        with (args.out / "ri_osservazione_storico.jsonl").open("x", encoding="utf-8") as stream:
            for row in previous:
                emit(stream, row)
        with (args.out / "ri_osservazione_onset.jsonl").open("x", encoding="utf-8") as stream:
            for rows in pool.map(observations, inputs, chunksize=1):
                for row in rows:
                    emit(stream, row)
    print("Ri-osservazione PPC completata", flush=True)


if __name__ == "__main__":
    main()
