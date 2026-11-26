"""Figure per la tesi dai dati salvati e dal protocollo onset congelato."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calcola_numeri import HERE, REMOTE, AUDIT

sys.path.insert(0, str(HERE.parents[1] / "project/burst_onset_sensitivity_v1"))
from onset_analysis import GRID, analyze, old


BLUE = "#1f6fb4"
RED = "#c0392b"
ORANGE = "#d97706"
TEAL = "#2a9d8f"
GREY = "#9ca3af"
RATE_LABEL = "Population rate (spikes/s)"
TIME_LABEL = "Time from burst onset (s)"


def clean(axis):
    axis.spines[["top", "right"]].set_visible(False)


def save(fig, path):
    if path.exists():
        raise FileExistsError(path)
    for axis in fig.axes:
        clean(axis)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def selected(t, rate, peaks, label):
    summary, profiles, events, _ = analyze(t, rate, peaks, label)
    usable = [e for e in events if e["branches"]["onset_quiet"]["usable"]]
    individual = np.asarray([np.interp(e["onset_s"] + GRID, t, rate) for e in usable])
    baselines = np.asarray([e["quiet_baseline"] for e in usable])[:, None]
    amplitudes = np.asarray([e["peak_rate"] - e["quiet_baseline"] for e in usable])[:, None]
    if not len(individual):
        raise ValueError(f"No usable onset profiles for {label}")
    normalized = (individual - baselines) / amplitudes
    assert np.allclose(np.median(normalized, axis=0), profiles["onset_quiet"])
    return {"t": t, "rate": rate, "events": usable, "all_events": events, "raw": individual,
            "normalized": normalized, "summary": summary["onset_quiet"], "label": label}


def bands(ax, values, color, label):
    q25, mid, q75 = np.percentile(values, (25, 50, 75), axis=0)
    ax.fill_between(GRID, q25, q75, alpha=.18, color=color, lw=0)
    ax.plot(GRID, mid, color=color, lw=1.2, label=label)
    ax.set_xlim(-1, 3)
    ax.set_xlabel(TIME_LABEL)
    ax.axvline(0, ls=":", lw=.8, color=GREY)
    return mid


def align(reference, path):
    t, rate, events = reference["t"], reference["rate"], reference["events"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": (1.65, 1, 1)})
    a.plot(t, rate, color="k", lw=.6)
    for j, e in enumerate(events):
        start = e["onset_s"]
        a.axvspan(start - 1, start + 3, color=BLUE, alpha=.14, lw=0, label="Analysis window" if j == 0 else None)
        a.axvspan(e["quiet_start_s"], e["quiet_end_s"], color=ORANGE, alpha=.7, lw=0,
                  label="Quiet baseline" if j == 0 else None)
        a.plot(e["peak_s"], e["peak_rate"], "v", color=RED, ms=4, label="Detected peak" if j == 0 else None)
    a.set(xlim=(0, t[-1]), xlabel="Time (s)", ylabel=RATE_LABEL, title="A. Burst windows and quiet baselines")
    a.legend(frameon=False, fontsize=7.5, loc="upper right")
    for i, (e, y) in enumerate(zip(events, reference["raw"])):
        color = plt.cm.viridis(i / max(1, len(events) - 1))
        b.plot(GRID, y, lw=.8, alpha=.8, color=color)
        b.plot(e["delay_s"], e["peak_rate"], "v", ms=3, color=color)
    b.axvline(0, color=BLUE, ls=":", lw=1)
    b.set(xlim=(-1,3), xlabel=TIME_LABEL, ylabel=RATE_LABEL,
          title=f"B. Individual bursts at onset (n={len(events)})")
    bands(c, reference["normalized"], "k", "Median and interquartile range")
    c.set(ylabel="Normalized rate", title="C. Normalized median profile")
    c.legend(frameon=False, fontsize=7.5)
    save(fig, path)


def profile_measures(ref, sim, path):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key, title, label in zip(axs[:2], ("raw", "normalized"),
                                     ("A. Aligned to onset", "B. Baseline-subtracted and normalized"),
                                     (RATE_LABEL, "Normalized rate")):
        bands(ax, ref[key], "k", f"Recording (n={len(ref['events'])})")
        bands(ax, sim[key], BLUE, f"{sim['label']} (n={len(sim['events'])})")
        ax.set(title=title, ylabel=label)
    axs[0].legend(frameon=False, fontsize=8)
    ax = axs[2]
    mid = int(np.argsort([e["delay_s"] for e in ref["events"]])[len(ref["events"])//2])
    y = ref["normalized"][mid]
    peak = ref["events"][mid]["delay_s"]
    idx = np.searchsorted(GRID, peak)
    gx = np.insert(GRID, idx, peak) - peak
    ny = np.insert(y, idx, 1.)
    for label, low, high, side, color in [("Rise (10–90%)", .1, .9, "left", ORANGE),
                                          ("Decay (90–10%)", .9, .1, "right", "#7c3aed")]:
        first = old.crossing(gx, ny, low, side) + peak
        last = old.crossing(gx, ny, high, side) + peak
        if np.isfinite([first,last]).all():
            ax.axvspan(first, last, color=color, alpha=.24, lw=0, label=label)
    late = (GRID >= 1) & (GRID <= 3)
    ax.fill_between(GRID[late], 0, np.maximum(y[late], 0), color=RED, alpha=.25, lw=0, label="Area from 1 to 3 s")
    ax.axhline(.8, xmin=.25, xmax=.5, color=BLUE, ls="--", lw=.9, label="Occupancy80, first second")
    ax.plot(GRID, y, "k", lw=1.2)
    ax.axvline(0, ls=":", lw=.8, color=GREY)
    ax.set(xlim=(-1,3), xlabel=TIME_LABEL, ylabel="Normalized rate", title="C. Measures on one recorded burst")
    ax.legend(frameon=False, fontsize=7.2, loc="upper right")
    save(fig, path)


def gallery(ref, cases, path):
    families = ("Long plateau", "Shorter plateau", "Brief burst")
    fig, axs = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
    for i, (ax, data) in enumerate(zip(axs.flat, [ref, *cases])):
        if i:
            ax.plot(GRID, np.median(ref["normalized"], axis=0), color=GREY, ls="--", lw=1.1)
        bands(ax, data["normalized"], BLUE if i else "k", None)
        ax.axhline(.8, ls=":", lw=1, color=ORANGE)
        title = families[i-1] if i else "Reference recording"
        ax.set(title=f"{chr(65+i)}. {title} (n={len(data['events'])})", ylim=(-.14,1.23))
        if i % 2 == 0:
            ax.set_ylabel("Normalized rate")
        if i < 2:
            ax.set_xlabel("")
    save(fig, path)


def plateau(data, path):
    t, rate = data["t"], data["rate"]
    e = next(e for e in data["events"] if abs(e["peak_s"] - 158.454) < 1e-8)
    onset, peak = e["onset_s"], e["peak_s"]
    assert e["baseline_relative_to_onset"] == "full" and e["historical_qc_accepted"]
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 3.65), gridspec_kw={"width_ratios": (1.2, 1, 1)})
    ax = axs[0]
    lo, hi = onset - 1.15, max(peak + 2, onset + 3)
    keep = (t >= lo) & (t <= hi)
    ax.plot(t[keep], rate[keep], "k", lw=1.0)
    ax.axvspan(peak - 1, peak - .5, color=RED, alpha=.26, label="Historical baseline window")
    ax.axvspan(e["quiet_start_s"], e["quiet_end_s"], color=TEAL, alpha=.25, label="Quiet baseline window")
    ax.axvline(onset, color=TEAL, ls="--", lw=1, label="Estimated onset")
    ax.axvline(peak, color=RED, ls="--", lw=1, label="Detected peak")
    ax.set(xlim=(lo, hi), xlabel="Time (s)", ylabel=RATE_LABEL, title="A. The same simulated plateau")
    ax.legend(frameon=False, loc="upper right", fontsize=7.0)
    for ax, anchor, baseline, color, name in (
            (axs[1], peak, e["historical_baseline"], RED, "B. Peak alignment"),
            (axs[2], onset, e["quiet_baseline"], TEAL, "C. Onset alignment")):
        y = np.interp(anchor + GRID, t, rate)
        ax.plot(GRID, y, color=color, lw=1.1)
        ax.axhline(baseline, ls="--", lw=.9, color=color, label=f"Baseline {baseline:.1f}")
        ax.axvline(0, color=color, ls=":", lw=1)
        if GRID[0] <= onset - anchor <= GRID[-1]:
            ax.axvline(onset-anchor, color=TEAL, lw=.8, ls=":")
        ax.plot(peak-anchor, e["peak_rate"], "v", ms=5, color=RED)
        ax.set(xlim=(-1, 3), xlabel="Time from peak (s)" if anchor==peak else TIME_LABEL,
               ylim=axs[0].get_ylim(), title=name)
        ax.legend(frameon=False, loc="upper right", fontsize=7.5)
    save(fig, path)
    return e


def estimators(path):
    with (HERE / "ppc6_onset_per_simulazione.csv").open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    ref = json.loads((AUDIT / "reference.json").read_text(encoding="utf-8"))["branches"]["onset_quiet"]["flat"]
    arms = [("controllo_ufficiale", BLUE), ("nsf6_ricostruito", RED)]
    metrics = [("occupancy80_first_second", "Occupancy80\n(first second)"),
               ("late_area_fraction", "Late area fraction\n(1–3 s)"),
               ("time_above50_postpeak_s", "Time above 50%\n(0–3 s, s)"),
               ("decay_90_10_s", "Decay time\n90–10% (s)"),
               ("width_50_s", "Width at 50% (s)"),
               ("rise_10_90_s", "Rise time\n10–90% (s)")]
    fig, axs = plt.subplots(1, len(metrics), figsize=(13,3.6))
    for ax, (key, title) in zip(axs, metrics):
        series = [[float(r[key]) for r in data if r["arm"]==group and r[key]] for group, _ in arms]
        bp = ax.boxplot(series, widths=.55, showfliers=False, patch_artist=True)
        for j, (values, color) in enumerate(zip(series, [BLUE, RED])):
            bp["boxes"][j].set(facecolor=color, edgecolor=color, alpha=.35)
            bp["medians"][j].set(color="k")
            ax.scatter(np.full(len(values), 1+j) + np.random.default_rng(j).uniform(-.15,.15,len(values)),
                       values, color=color, s=7)
        ax.axhline(ref[key], color="k", lw=1, ls="--")
        ax.set_title(title, fontsize=8.8)
        ax.set_xticks([1,2], [f"Orig.\n(n={len(series[0])})", f"Shape\n(n={len(series[1])})"])
    handles = [plt.Rectangle((0,0),1,1, fc=c, alpha=.35) for c in (BLUE,RED)]
    handles.append(plt.Line2D([],[],color="k",ls="--"))
    fig.legend(handles, ["Original estimator (4 statistics)","Estimator with shape statistics (6)","Recording"],
               loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(top=.76)
    fig.suptitle(" ", y=.91)
    save(fig, path)


def tradeoff(path):
    with (HERE / "multiseed_per_simulazione.csv").open(encoding="utf-8", newline="") as stream:
        data = list(csv.DictReader(stream))
    ref = json.loads((HERE / "numeri_onset.json").read_text(encoding="utf-8"))["round_duty"]["reference"]
    fig, (a,b) = plt.subplots(1,2,figsize=(11,4), gridspec_kw={"width_ratios": (1.7,1)})
    groups = [("tr_row0887497", "887497", TEAL), ("pert_c06_s010_0018", "0018", "#e76f51"),
              ("pert_c05_s005_0013", "0013", "#4a6fa5")]
    a.fill_between([0,1], [0,0], [1,1], color=TEAL, alpha=.09, lw=0)
    for i, (group, label, color) in enumerate(groups):
        rows = [r for r in data if r["config"]==group]
        new = [r for r in rows if r["role"]=="new"]
        pairs = [(float(r["S_onset"]),float(r["T"])) for r in new if r["S_onset"] and r["T"]]
        x,y = np.asarray(pairs).T
        a.scatter(x,y,color=color,s=18,label=f"{label} ({len(pairs)}/{len(new)} seeds)")
        a.scatter(np.median(x),np.median(y),marker="*",s=150,color=color,edgecolor="k",zorder=4)
        for r in rows:
            if r["role"]!="new" and r["S_onset"] and r["T"]:
                a.scatter(float(r["S_onset"]),float(r["T"]),marker="D",s=34,edgecolor=color,facecolor="none")
        duty = [float(r["duty_fraction"]) for r in new if r["duty_fraction"]]
        b.scatter(i+np.random.default_rng(i).uniform(-.12,.12,len(duty)),duty,color=color,s=18)
        b.hlines(np.median(duty),i-.25,i+.25,color="k",lw=1.3)
    a.axvline(1,color="k",ls="--",lw=.8)
    a.axhline(1,color="k",ls="--",lw=.8)
    a.scatter([],[],marker="*",s=100,color=GREY,edgecolor="k",label="Median of evaluable seeds")
    a.scatter([],[],marker="D",s=34,edgecolor=GREY,facecolor="none",label="Original seed, when evaluable")
    a.set(xlim=(0,None),ylim=(0,None),xlabel="Shape distance S (onset alignment)",
          ylabel="Maximum temporal error T",title="A. Timing and shape across seeds")
    a.legend(frameon=False,fontsize=7.5,loc="upper left")
    b.axhline(ref,color="k",ls="--",lw=.8,label=f"Recording ({ref:.3f})")
    b.set_xticks(range(3), [k[1] for k in groups])
    b.set(ylim=(0,.83),ylabel="Duty fraction",title="B. Activity outside bursts")
    b.legend(frameon=False,fontsize=7.5)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.size":9})
    estimators(args.out / "morph_estimators_onset.png")
    tradeoff(args.out / "morph_tradeoff_seeds_onset.png")
    with np.load(REMOTE / "tracce_figure.npz", allow_pickle=False) as f:
        labels = ("reference","tr_row0974067","tr_row0155550","tr_row0650358","tr_row0158218")
        loaded = {label:selected(*(f[label+"__"+key] for key in ("t","rate","peaks")), label) for label in labels}
    reference = loaded["reference"]
    npz = sorted(REMOTE.glob("benchmark__*.npz"))
    case = REMOTE / "benchmark__001.npz"
    if not case.is_file():
        case = npz[0] if npz else None
    if case is None:
        sim = loaded["tr_row0974067"]
        sim["label"] = "Illustrative simulation"
    else:
        with np.load(case,allow_pickle=False) as f:
            sim = selected(*(f[k] for k in ("t","rate","peaks")), f"Benchmark candidate {case.stem.split('__')[-1]}")
    align(reference,args.out / "burst_alignment_procedure_onset.png")
    profile_measures(reference,sim,args.out / "burst_profile_measures_onset.png")
    gallery(reference,[loaded[k] for k in labels[1:4]],args.out / "burst_shape_gallery_onset.png")
    event = plateau(loaded[labels[-1]],args.out / "burst_plateau_peak_vs_onset.png")
    info = {"raw_sources": str(REMOTE / "fonti_aries.json"), "labels": labels,
            "profile_comparison": str(case) if case else labels[1], "plateau_peak_s": event["peak_s"],
            "plateau_onset_s": event["onset_s"], "plateau_historical_baseline": event["historical_baseline"],
            "plateau_quiet_baseline": event["quiet_baseline"]}
    (args.out / "fonti_figure.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
