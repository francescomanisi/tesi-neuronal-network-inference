"""Esporta curve con onset da simulazioni archiviate. Sorgenti in sola lettura."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np


REPRESENTATIVES = (
    "tr_row0490095", "tr_row0251158", "tr_row0481306", "tr_row0519780", "tr_row0580650",
    "pert_c05_s005_0013", "tr_row0152911", "tr_row0555165", "tr_row0887497", "pert_c06_s010_0018",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--core", required=True, type=Path)
    parser.add_argument("--archive-cases", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    base, out = args.base.resolve(), args.out.resolve()
    if out.is_relative_to(base):
        raise ValueError("Output must be outside the source runs")
    sys.path.insert(0, str(args.core.resolve()))
    sys.path.insert(1, str(base.parent / "tesi_automind/automind"))
    from onset_analysis import analyze, GRID
    from run_audit import clean, trace
    import brian2
    from automind.analysis import spikes_summary

    out.mkdir(parents=True, exist_ok=False)
    nsf = base / "nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o"
    round_root = base / "round_mirato/20261002T154651Z_round_mirato1/tasks"
    seeds = base / "verifica_multiseed/20261003T172326Z_multiseed/tasks"
    pilot = base / "posterior_4plus3/20261005T172313Z_jYQWdu"
    arrays = {"grid": GRID}
    records = []

    def collect(group, name, source, path_label=None, raw=False):
        label = f"{group}__{name}"
        record = {"group": group, "task": name, "key": label, "source": str(path_label or source)}
        try:
            t, rate, peaks = source() if callable(source) else trace(source)
            summary, profiles, events, _ = analyze(t, rate, peaks, name)
            branch = summary["onset_quiet"]
            record.update(state="read", accepted=branch["epochs_used"],
                          onset_count=sum("onset_s" in e for e in events), shape=branch["shape"])
            if profiles["onset_quiet"] is not None:
                arrays[label] = profiles["onset_quiet"]
            if raw:
                for k, a in zip(("t", "rate", "peaks"), (t, rate, peaks)):
                    arrays[label + "__" + k] = a
        except (OSError, ValueError, KeyError, TypeError) as error:
            record.update(state="unavailable", error=str(error))
        records.append(clean(record))

    collect("reference", "recording", nsf / "target/reference_trace.npz", raw=True)
    for name in REPRESENTATIVES:
        collect("round", name, round_root / name / "rate_trace.npz", raw=name == REPRESENTATIVES[0])

    for name in (*(f"pert_c06_s010_0018__new{i:02}" for i in range(1, 11)), "pert_c05_s005_0013__new06"):
        collect("seeds", name, seeds / name / "rate_trace.npz", raw=name.endswith(("new06", "new07")))

    archived = {r["case"]: r for r in read(args.archive_cases)}
    for name in ("prior__prior_045", "mirata__local_prior_187_042_seed930001"):
        row = archived[name]
        path = Path(row["folder"]) / "simulation_raw.pickle"

        def old_trace():
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError("Source hash differs from frozen manifest")
                stream.seek(0)
                raw = pickle.load(stream)
            t, rate = spikes_summary.bin_population_spikes(raw[1]["exc_spikes"], t_start=0,
                          t_end=200., dt=.001, return_fr=True, smooth_std=.005, downsample_factor=None)
            return t, rate, np.asarray(row["peaks"], dtype=float)

        collect("archive", name, old_trace, path, raw=True)

    for plan in read(nsf / "ppc/ppc_plan.json")["items"]:
        name = plan["task"]
        recovery = nsf / "recupero_v1/candidates" / name / "rate_trace.npz"
        path = recovery if recovery.is_file() else nsf / "ppc/candidates" / name / "rate_trace.npz"
        collect("ppc_nsf", name, path, raw=name == "controllo_ufficiale_c004_s0")
    for plan in read(pilot / "ppc_plan.json"):
        collect("ppc_4plus3", plan["task"], pilot / "ppc" / plan["task"] / "rate_trace.npz")

    legacy = base / "ppc_morfologico"
    matching = sorted({p.parent for p in legacy.glob("ppc_*/slurm_143823.*")})
    old_run = matching[0] if len(matching) == 1 else None
    if old_run:
        for subtree in sorted(old_run.glob("ppc/*/candidates")):
            model = subtree.parent.name
            for candidate in sorted(subtree.iterdir()):
                if not candidate.is_dir():
                    continue
                rate_path = candidate / "rate_trace.npz"
                analysis_path = candidate / "analysis.json"

                def legacy_trace():
                    rows = read(analysis_path)["quality"]["rows"]
                    peaks = np.asarray([r["peak_time_s"] for r in rows], dtype=float)
                    with np.load(rate_path, allow_pickle=False) as f:
                        return f["t"], f["rate"], peaks

                collect("ppc_maf", model + "__" + candidate.name, legacy_trace,
                        f"{rate_path} and {analysis_path}")

    np.savez_compressed(out / "onset_plot_data.npz", **arrays)
    (out / "onset_plot_sources.json").write_text(
        json.dumps({"maf_job_143823": str(old_run) if old_run else None,
                    "maf_matching_paths": [str(p) for p in matching],
                    "curves": records}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for group in sorted({r["group"] for r in records}):
        rows = [r for r in records if r["group"] == group]
        print(group, len(rows), sum(r["state"] == "read" for r in rows),
              sum(r.get("accepted", 0) >= 3 for r in rows), flush=True)


if __name__ == "__main__":
    main()
