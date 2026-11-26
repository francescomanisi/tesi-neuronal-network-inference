#!/usr/bin/env python3
"""Diagnostica descrittiva di burst salvati. Nessuna inferenza o simulazione."""
import argparse
import csv
import hashlib
import inspect
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import sys
import tarfile
import traceback
from datetime import datetime, timezone

import numpy as np

START, END, DT = 5.1, 200.0, 0.001
GRID = np.arange(-1000, 3001, dtype=float) * DT
METHOD = {
    "version": 1, "comparison_window_s": [START, END],
    "epoch_relative_s": [-1, 3], "epoch_dt_s": DT,
    "baseline_relative_s": [-1, -0.5],
    "rise_decay": "Attraversamenti piu vicini al picco, 10%-90% della sua altezza sopra baseline; nessun fit esponenziale.",
    "profiles": "Mediana e quartili dei burst completi, allineati al picco; tempo non riscalato. Normalizzazione separata per burst: (rate-baseline)/(picco-baseline).",
    "selection": "Esclusi arresti anticipati; conteggi dei picchi in [5.1,200). Per profili escluse finestre incomplete o contenenti altri picchi rilevati.",
    "branches": {
        "saved": "Rate e picchi archiviati, senza nuova detection. Il rilevatore originale aveva orizzonti 250 s per target e 200.1 s per candidati.",
        "harmonized": "Dagli spike salvati: popolazione exc, bin 1 ms, Gaussian sigma 5 ms, orizzonte [0,200) identico. Detection ufficiale con parametri archiviati e seed 20260921.",
    },
    "interpretation": "Rate per serie registrata: elettrodo per target, neurone registrato per simulazione. Nessuna equivalenza biologica automatica, nessuna soglia di buon fit o graduatoria nuova.",
    "uncertainty": "Quartili descrittivi tra burst; non intervalli di confidenza. Un solo seed per circuito, pochi eventi e una sola registrazione.",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(clean(rows))


def load_recorded(path, ledger, kind="pickle"):
    path = Path(path).resolve()
    before = sha256(path)
    if kind == "pickle":
        with path.open("rb") as f:
            result = pickle.load(f)
    else:
        result = json.loads(path.read_text(encoding="utf-8"))
    if sha256(path) != before:
        raise RuntimeError("Input cambiato durante la lettura: " + str(path))
    ledger[str(path)] = before
    return result


def validate_rate(t, y):
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    if t.ndim != 1 or y.ndim != 1 or len(t) != len(y) or len(t) < 2:
        raise ValueError("Rate o asse temporale non monodimensionale/coerente")
    if not np.isfinite(t).all() or not np.isfinite(y).all() or not (np.diff(t) > 0).all():
        raise ValueError("Rate non finito o asse temporale non strettamente crescente")
    if t[0] > START or t[-1] < END - 1.1 * DT:
        raise ValueError("Rate non copre la finestra comune fino a 200 s")
    if not np.allclose(np.diff(t), DT, rtol=0, atol=1e-9):
        raise ValueError("Campionamento del rate diverso da 1 ms")
    return t, y


def crossing(grid, profile, level, side):
    zero = int(np.argmin(abs(grid)))
    if side == "left":
        indices = np.where((profile[:zero] <= level) & (profile[1:zero+1] > level))[0]
        i = int(indices[-1]) if len(indices) else None
    else:
        indices = np.where((profile[zero:-1] > level) & (profile[zero+1:] <= level))[0]
        i = zero + int(indices[0]) if len(indices) else None
    if i is None:
        return float("nan")
    return float(grid[i] + (level-profile[i]) / (profile[i+1]-profile[i]) * (grid[i+1]-grid[i]))


def describe(rates, bursts, label, branch):
    t, y = validate_rate(rates["t_ds"], rates["avgpop_rate"])
    peaks = np.asarray(bursts.get("burst_times", []), dtype=float)
    if peaks.ndim != 1 or not np.isfinite(peaks).all() or (np.diff(peaks) <= 0).any():
        raise ValueError("Tempi dei picchi non validi")
    selected = peaks[(peaks >= START) & (peaks < END)]
    rows, epochs, normalized = [], [], []
    for peak in selected:
        row = {"dataset": label, "branch": branch, "peak_time_s": float(peak),
               "peak_rate": float(np.interp(peak, t, y))}
        left, right = peak + GRID[0], peak + GRID[-1]
        if left < START or right >= END or left < t[0] or right > t[-1]:
            row["epoch_state"] = "incomplete_window"
        elif np.any((peaks != peak) & (peaks >= left) & (peaks <= right)):
            row["epoch_state"] = "other_detected_peak_in_window"
        else:
            epoch = np.interp(peak + GRID, t, y)
            baseline = float(np.median(epoch[(GRID >= -1) & (GRID <= -.5)]))
            amplitude = row["peak_rate"] - baseline
            row.update(baseline_rate=baseline, peak_above_baseline=amplitude)
            if amplitude <= np.finfo(float).eps:
                row["epoch_state"] = "nonpositive_amplitude"
            else:
                norm = (epoch - baseline) / amplitude
                l10, l90 = crossing(GRID, norm, .1, "left"), crossing(GRID, norm, .9, "left")
                r90, r10 = crossing(GRID, norm, .9, "right"), crossing(GRID, norm, .1, "right")
                trapz = getattr(np, "trapezoid", None) or np.trapz
                row.update(epoch_state="usable", rise_10_90_s=l90-l10,
                           decay_90_10_s=r10-r90, width_10pct_s=r10-l10,
                           positive_area_fixed_window=float(trapz(np.maximum(epoch-baseline, 0), GRID)),
                           normalized_positive_area_s=float(trapz(np.maximum(norm, 0), GRID)))
                epochs.append(epoch)
                normalized.append(norm)
        rows.append(row)
    result = {"dataset": label, "branch": branch, "peaks_common_window": len(selected),
              "usable_epochs": len(epochs), "excluded_epochs": len(selected)-len(epochs)}
    for name in ("peak_rate", "peak_above_baseline", "rise_10_90_s", "decay_90_10_s", "width_10pct_s", "normalized_positive_area_s"):
        # Peak rate describes ALL detected peaks; remaining metrics describe usable epochs.
        values = np.array([row[name] for row in rows if name in row and np.isfinite(row[name])
                           and (name == "peak_rate" or row["epoch_state"] == "usable")], dtype=float)
        result[name+"_n"] = len(values)
        for q, suffix in ((25, "q25"), (50, "median"), (75, "q75")):
            result[name+"_"+suffix] = float(np.percentile(values, q)) if len(values) else float("nan")
    profiles = {}
    if epochs:
        for name, arr in (("raw", epochs), ("normalized", normalized)):
            for q, suffix in ((25, "q25"), (50, "median"), (75, "q75")):
                profiles[name+"_"+suffix] = np.percentile(arr, q, axis=0)
    return result, rows, profiles


def compare(summary, profiles, target_summary, target_profiles):
    for metric in ("peak_rate", "peak_above_baseline", "rise_10_90_s", "decay_90_10_s"):
        key = metric + "_median"
        ref = target_summary[key]
        summary[metric+"_relative_error_pct"] = 100*(summary[key]/ref-1) if np.isfinite(ref) and ref != 0 else float("nan")
    if profiles and target_profiles:
        summary["normalized_profile_rmse"] = float(np.sqrt(np.mean((profiles["normalized_median"]-target_profiles["normalized_median"])**2)))
        summary["raw_profile_rmse"] = float(np.sqrt(np.mean((profiles["raw_median"]-target_profiles["raw_median"])**2)))
    return summary


def harmonized(spikes, params, module):
    if list(params["params_analysis"]["pop_sampler"]) != ["exc"]:
        raise ValueError("Popolazione diversa da exc: protocollo da rivedere")
    pop = spikes["exc_spikes"]
    if not pop:
        raise ValueError("Nessuna serie exc registrata")
    for train in pop.values():
        a = np.asarray(train, dtype=float)
        if a.ndim != 1 or not np.isfinite(a).all() or (a < 0).any() or (np.diff(a) < 0).any():
            raise ValueError("Spike non finiti, negativi o non ordinati")
    t, y = module.bin_population_spikes(pop, t_start=0, t_end=END, dt=DT,
                                        return_fr=True, smooth_std=.005, downsample_factor=None)
    options = {k: v for k, v in params["params_analysis"].items() if "burst_" in k}
    np.random.seed(20260921)
    bursts = module.get_popburst_peaks(y, fs=1/DT, **options)
    info = {"recorded_series": len(pop), "nonempty_series": sum(len(v)>0 for v in pop.values()),
            "spikes_0_200": sum(int(np.sum((np.asarray(v)>=0) & (np.asarray(v)<END))) for v in pop.values())}
    return {"t_ds": t, "avgpop_rate": y}, bursts, info


def plot_pair(out, label, branch, profiles, target_profiles, summary, target_summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not profiles or not target_profiles:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, prefix, ylabel in zip(axes, ("raw", "normalized"), ("Rate medio per serie (spike/s)", "(Rate - baseline) / altezza sopra baseline")):
        for data, name, color in ((target_profiles, "Riferimento", "#202020"), (profiles, label, "#2872b6")):
            ax.plot(GRID, data[prefix+"_median"], color=color, label=name)
            ax.fill_between(GRID, data[prefix+"_q25"], data[prefix+"_q75"], color=color, alpha=.15)
        ax.set(xlabel="Tempo dal picco (s)", ylabel=ylabel, xlim=(-1, 3))
        ax.axvline(0, color=".6", lw=.6)
        ax.legend(fontsize=8)
    fig.suptitle(f"{label} | {branch} | burst utilizzabili: modello {summary['usable_epochs']}, riferimento {target_summary['usable_epochs']}")
    fig.text(.5, .01, "Mediana e quartili descrittivi; stessa finestra 5.1-200 s. Elettrodo e neurone non sono unita equivalenti.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, .94))
    fig.savefig(out / "figures" / f"{label}_{branch}.png", dpi=160)
    fig.savefig(out / "figures" / f"{label}_{branch}.pdf")
    plt.close(fig)


def execute(run, output):
    run, output = run.resolve(), output.resolve()
    if output == run or run in output.parents:
        raise ValueError("L'output deve essere esterno alla cartella benchmark originale")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution.lock").open("x") as f:
        f.write(datetime.now(timezone.utc).isoformat())
    ledger, summaries, events, profiles_saved, skipped = {}, [], [], {}, []
    for name in ("figures", "profiles"):
        (output / name).mkdir(exist_ok=True)
    write_json(output / "protocol.json", METHOD)
    status = {"state": "running", "source_run": str(run), "simulations_performed": 0, "inference_performed": False}
    code = 1
    try:
        from automind.analysis import spikes_summary
        import brian2 as b2
        environment = load_recorded(run / "provenance/environment.json", ledger, "json")
        source_path = Path(inspect.getsourcefile(spikes_summary)).resolve()
        expected = environment["modules"]["automind.analysis.spikes_summary"]["sha256"]
        if sha256(source_path) != expected:
            raise RuntimeError("Il modulo spikes_summary e cambiato dal benchmark: controllare la versione prima di proseguire")
        ledger[str(source_path)] = expected
        params = load_recorded(run / "provenance/params_loaded.pickle", ledger)
        if not np.isclose(params["params_analysis"]["smooth_std"], .005):
            raise ValueError("Smoothing del benchmark diverso da 5 ms")
        if not np.isclose(float(params["params_analysis"]["dt_poprate"]/b2.second), DT):
            raise ValueError("dt_poprate del benchmark diverso da 1 ms")
        write_json(output / "environment.json", {
            "python": sys.version, "job_id": os.environ.get("SLURM_JOB_ID"),
            "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "pandas", "matplotlib", "brian2")},
            "analysis_source": str(source_path), "analysis_sha256": expected,
            "script_sha256": sha256(__file__),
            "target_original_bin_s": float(params["params_settings"]["dt"]/b2.second),
            "harmonized_bin_s": DT, "harmonized_smooth_std_s": .005,
            "detector_options": {k: v for k, v in params["params_analysis"].items() if "burst_" in k},
        })
        reference = load_recorded(run / "target/reference_check.json", ledger, "json")
        if reference["duration_s"] < END:
            raise ValueError("Riferimento piu breve della finestra comune")
        analysis = load_recorded(run / "target/analysis.pickle", ledger)
        spike_dict = load_recorded(run / "target/spikes_seconds.pickle", ledger)
        rates_h, bursts_h, obs_target = harmonized(spike_dict, params, spikes_summary)
        target = {}
        for branch, rates, bursts in (("saved", analysis[1], analysis[2]), ("harmonized", rates_h, bursts_h)):
            row, ev, pr = describe(rates, bursts, "reference", branch)
            row.update(obs_target, original_eligible=True)
            if not pr:
                raise ValueError("Nessun burst del riferimento utilizzabile per i profili")
            summaries.append(row); events.extend(ev); target[branch] = (row, pr)
            profiles_saved[("reference", branch)] = pr
        del analysis, spike_dict, rates_h, bursts_h
        candidates = load_recorded(run / "tables/all_candidates.json", ledger, "json")
        for item in candidates:
            cid, label = int(item["candidate_id"]), f"candidate_{int(item['candidate_id']):03d}"
            if item.get("early_stopped") or item.get("actual_sim_time_s", 0) < END or item["state"] not in ("valid", "insufficient_bursts"):
                skipped.append({"candidate_id": cid, "reason": item["state"], "duration_s": item.get("actual_sim_time_s")})
                continue
            print(f"Analisi delle tracce salvate: {label}", flush=True)
            folder = run / "candidates" / f"{cid:03d}"
            analysis = load_recorded(folder / "analysis.pickle", ledger)
            raw = load_recorded(folder / "simulation_raw.pickle", ledger)
            if item.get("raw_sha256") and ledger[str((folder / "simulation_raw.pickle").resolve())] != item["raw_sha256"]:
                raise ValueError("Hash della simulazione diverso dal benchmark: " + label)
            # Stesso osservatore/rilevatore del target, indipendente dai parametri circuitali.
            rates_h, bursts_h, obs = harmonized(raw[1], params, spikes_summary)
            for branch, rates, bursts in (("saved", analysis["pop_rates"], analysis.get("summary_burst_stats", {})), ("harmonized", rates_h, bursts_h)):
                row, ev, pr = describe(rates, bursts, label, branch)
                row.update(obs, original_eligible=bool(item.get("eligible_complete_simulation")),
                           original_state=item["state"], original_distance_demo=item.get("distance_demo_log_l1"),
                           random_seed=item.get("random_seed"))
                compare(row, pr, *target[branch])
                summaries.append(row); events.extend(ev)
                if pr:
                    profiles_saved[(label, branch)] = pr
                    plot_pair(output, label, branch, pr, target[branch][1], row, target[branch][0])
            del analysis, raw, rates_h, bursts_h
        for (label, branch), pr in profiles_saved.items():
            np.savez_compressed(output / "profiles" / f"{label}_{branch}.npz", time_relative_s=GRID, **pr)
        write_json(output / "metrics.json", {"protocol": METHOD, "summaries": summaries, "skipped": skipped})
        write_csv(output / "summary.csv", summaries)
        write_csv(output / "events.csv", events)
        lines = ["# Controllo altezza e profilo dei burst", "", "Nessuna inferenza o simulazione eseguita. Dati: riferimento ufficiale Demo 2 e circuiti del job 142465; nessun dato UTSA.", "", "Confronto principale armonizzato: stessi bin 1 ms, smoothing 5 ms e orizzonte 200 s; statistiche in 5.1-200 s. I tempi di picco sono ricalcolati solo in questo ramo diagnostico, senza cambiare la classifica originale.", "", "Il ramo saved conserva invece rate e rilevazione originali. Serve a misurare l'effetto del diverso preprocessing della demo (target: bin 0.2 ms e ricampionamento; simulazioni: bin 1 ms).", "", "Altezza: spike/s per elettrodo nel target, per neurone registrato nel modello. L'uguaglianza numerica non implica equivalenza biologica; controllare il modello di osservazione prima di attribuire lo scarto al circuito.", "", "I profili sono mediane con quartili, allineati al picco senza deformare il tempo. Le finestre con un altro picco rilevato o incomplete vengono escluse. I picchi non rilevati non sono valutati: il controllo non convalida il detector.", "", "RMSE normalizzato descrive la forma dopo rimozione di baseline e scala; l'altezza si valuta separatamente. Nessun punteggio complessivo, nuova selezione o soglia di successo. Le misure non cambiano le quattro feature di ingresso al posterior.", "", "Pochi burst, una registrazione e un seed per circuito: nessuna prova di generalizzazione o significativita statistica.", "", "| Serie | Burst armonizzati | Epoche utilizzabili | Altezza mediana | Errore altezza % | RMSE forma normalizzata |", "|---|---:|---:|---:|---:|---:|"]
        for row in summaries:
            if row["branch"] == "harmonized":
                lines.append(f"| {row['dataset']} | {row['peaks_common_window']} | {row['usable_epochs']} | {row['peak_rate_median']:.4g} | {row.get('peak_rate_relative_error_pct', float('nan')):.4g} | {row.get('normalized_profile_rmse', float('nan')):.4g} |")
        lines += ["", "Candidati esclusi (arresto anticipato o errore): " + ", ".join(str(x['candidate_id']) for x in skipped), "", "Consultare events.csv per esclusioni e attraversamenti mancanti; metrics.json e profiles/ contengono le misure numeriche; figures/ le figure PNG e PDF. Il piccolo archivio da condividere esclude i pickle e gli spike grezzi."]
        (output / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        status.update(state="completed_for_review", series_summarized=len(summaries)//2, skipped=skipped)
        code = 0
    except Exception:
        status.update(state="failed", error=traceback.format_exc())
        traceback.print_exc()
    finally:
        changed = [p for p, digest in ledger.items() if not Path(p).is_file() or sha256(p) != digest]
        if changed:
            status.update(state="input_integrity_failed", changed_inputs=changed)
            code = 2
        status.update(exit_code=code, original_inputs_unchanged=not changed, input_files_checked=len(ledger))
        write_json(output / "input_sha256.json", ledger)
        write_json(output / "status.json", status)
        with tarfile.open(output / "report_morfologia_da_condividere.tar.gz", "w:gz") as archive:
            for path in sorted(output.rglob("*")):
                if path.is_file() and (path.name == "SHA256SUMS" or path.suffix in (".json", ".csv", ".md", ".png", ".pdf", ".npz", ".py", ".sh", ".slurm", ".txt")):
                    archive.add(path, arcname="report_morfologia/"+path.relative_to(output).as_posix())
        print(f"Stato: {status['state']}\nOutput: {output}", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return execute(args.run, args.output)


if __name__ == "__main__":
    sys.exit(main())
