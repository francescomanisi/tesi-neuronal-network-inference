"""Render the alignment-dependent figures of the morphology report."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from esporta_tracce_report import REPRESENTATIVES


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
O = PARENT.parent
ROOT = O.parent
AUDIT = O / "burst_onset_sensitivity_v1/aries_174459/results"
PLOT_DATA = HERE / "aries"
CURVE_SOURCES = PLOT_DATA / "onset_plot_sources.json"
ORIGINAL = O / "audit1b_review_20261003/joint_summary.json"
ROUND_CSV = O / "round_mirato_review_20261003/per_task_new_features.csv"
ARCHIVED = PARENT / "aries_175790"
LOCAL = O / "locale0018_review_20261005"
PROTOCOL = ROOT / "docs/agent-work/burst-onset-sensitivity/PROTOCOLLO.md"
X = "Time from burst onset (s)"
Y = "Normalized rate"
BLUE, GREY, RED, ORANGE, BLACK = "#1f6feb", "#7f7f7f", "#e45756", "#f2a541", "#111111"
COLORS = {
    "Training with subpeaks": BLUE, "Training without subpeaks": GREY,
    "Perturbation (σ = 0.05)": RED, "Perturbation (σ = 0.10)": ORANGE,
}
SOURCE_MAP = {}

sys.path.insert(0, str(PARENT))
from figure_onset import selected, tradeoff


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{**row, "line": i} for i, row in enumerate(csv.DictReader(stream), 2)]


def json_lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [{**json.loads(line), "line": i} for i, line in enumerate(stream, 1)]


def source(path, line):
    return f"{path.as_posix()}:{line}"


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, number, name, sources, notes=None):
    filename = f"figura_{number:02d}_{name}_onset.png"
    path = HERE / filename
    for ax in fig.axes:
        clean(ax)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    SOURCE_MAP[str(number)] = {"file": filename, "sources": sources}
    if notes:
        SOURCE_MAP[str(number)]["notes"] = notes


def raw_data(bank, key, title=None):
    return selected(*(bank[key+"__"+x] for x in ("t", "rate", "peaks")), title or key)


def band(ax, curves, color, label, individual=False):
    q25, median, q75 = np.percentile(curves, (25,50,75), axis=0)
    if individual:
        for curve in curves:
            ax.plot(GRID, curve, color=color, alpha=.13, lw=.55)
    ax.fill_between(GRID, q25, q75, color=color, alpha=.15, lw=0)
    ax.plot(GRID, median, color=color, lw=1.45, label=label)


def profile_axis(ax):
    ax.set(xlim=(-1,3), xlabel=X, ylabel=Y)
    ax.axvline(0, color="#bbbbbb", lw=.65, ls=":")


def training_label(row):
    if row["group"] == "training":
        return "Training with subpeaks" if row["stratum"] == "with_subpeaks" else "Training without subpeaks"
    return f"Perturbation (σ = {float(row['sigma']):.2f})"


def pipeline_figure():
    schemi = O / "report_tesi_sorgenti"
    assert (schemi / "fig").is_dir()
    sys.path.insert(0, str(schemi))
    from schemi import box, arrow
    sys.path.pop(0)
    fig, ax = plt.subplots(figsize=(10.7,4.5),layout="constrained")
    ax.set(xlim=(0,11),ylim=(-.15,5.25))
    ax.axis("off")
    blue, green, orange, grey="#dbe8f7","#dcefdc","#fbe3c8","#eeeeee"
    nodes = [
        (1.2,4.2,1.9,"Prior\n28 AdEx parameters",blue),
        (3.6,4.2,2.1,"Network simulator\n200.1 s per run",blue),
        (6.1,4.2,2.1,"Population rate\nBurst detection",blue),
        (8.7,4.2,2.2,"Summary statistics\nTiming and shape",blue),
        (8.7,2.4,2.2,"Synthetic training set\nSimulated parameter–data pairs",grey),
        (6.1,2.4,2.1,"Neural posterior\nestimator",green),
        (3.6,2.4,2.1,"Parameter samples\nfrom the posterior",green),
        (1.2,2.4,1.9,"MEA reference\n64 channels",orange),
        (3.6,.7,2.1,"Resimulation\nMultiple random seeds",blue),
        (6.9,.7,3.3,"Compare timing and burst shape\nProfiles aligned at onset with quiet baseline",orange),
    ]
    for x,y,width,label,color in nodes:
        box(ax,x,y,width,.9,label,color,fontsize=8.5)
    links = [((2.15,4.2),(2.55,4.2)),((4.65,4.2),(5.05,4.2)),((7.15,4.2),(7.6,4.2)),
             ((8.7,3.75),(8.7,2.85)),((7.6,2.4),(7.15,2.4)),((5.05,2.4),(4.65,2.4)),
             ((2.15,2.4),(2.55,2.4)),((3.6,1.95),(3.6,1.15)),((4.65,.7),(5.25,.7))]
    for start,end in links:
        arrow(ax,start,end)
    ax.plot([1.2,1.2,6.9],[1.95,0,0],color="#b36b00",lw=1)
    arrow(ax,(6.9,0),(6.9,.25),color="#b36b00")
    ax.text(3.9,.05,"Same measurements on the recording and simulations",fontsize=8,
            color="#915700",ha="center",va="bottom")
    ax.text(5.5,5.0,"Simulation-based inference and posterior predictive evaluation",
            ha="center",fontsize=11,weight="bold")
    save(fig,1,"schema_pipeline",[source(schemi/"schemi.py",32),source(PROTOCOL,8)])


def figure_19(bank, reports, audit, ref_metrics):
    manifest = [r["task"] for r in json_file(ORIGINAL)["representatives"]]
    assert manifest == list(REPRESENTATIVES)
    meta = {r["task"]: r for r in table(ROUND_CSV)}
    profiles = []
    panels = []
    for i, task in enumerate(manifest, 1):
        label = training_label(meta[task])
        r, p = audit[("round_mirato",task)], reports["round__"+task]
        b = r["onset_quiet"]
        assert p["state"] == "read" and p["accepted"] == b["epochs_used"]
        assert (p["key"] in bank) == (b["epochs_used"] > 0)
        profile = bank[p["key"]] if p["key"] in bank else None
        if profile is not None:
            for metric in ("occupancy80_first_second","decay_90_10_s"):
                remote, cached = p["shape"][metric], b["shape"][metric]
                assert (remote is None and cached is None) or (
                    remote is not None and cached is not None and
                    np.isclose(remote, cached, rtol=1e-12, atol=1e-12))
        status = "profile_available" if profile is not None else (
            "no estimable onset" if p["onset_count"] == 0 else "no accepted onset-aligned burst")
        reverb = b.get("reverberations")
        panels.append({"panel":i, "task":task, "group":label, "color":COLORS[label],
                       "status":status, "estimated_onsets":p["onset_count"],
                       "accepted_bursts":b["epochs_used"],
                       "occupancy80":b["shape"]["occupancy80_first_second"],
                       "occupancy80_n":b["per_feature_n"]["occupancy80_first_second"],
                       "decay_90_10_s":b["shape"]["decay_90_10_s"],
                       "decay_90_10_n":b["per_feature_n"]["decay_90_10_s"],
                       "reverberations":reverb, "S":b["S"], "T":r["T"],
                       "sources":{"onset_metrics_and_T":source(AUDIT/"tasks.jsonl",r["line"]),
                                  "training_stratum":source(ROUND_CSV,meta[task]["line"]),
                                  "onset_count_and_trace":source(CURVE_SOURCES,p["line"]),
                                  "raw_trace":p["source"],"profile_key":p["key"]}})
        profiles.append(profile)
    fig, axes = plt.subplots(2,5,figsize=(190/25.4,3.65),sharex=True,sharey=True)
    fig.subplots_adjust(left=.066,right=.995,bottom=.143,top=.86,wspace=.22,hspace=.43)
    ref = bank["reference__recording"]
    assert np.allclose(ref, np.load(AUDIT/"reference_profiles.npz", allow_pickle=False)["onset_quiet"], atol=1e-10)
    for i, (ax, panel, profile) in enumerate(zip(axes.flat,panels,profiles)):
        ax.set(xlim=(-1,3),xticks=[-1,0,1,2,3])
        ax.set_title(panel["task"],fontsize=6.2,pad=3)
        ax.axvline(0,color="#bbbbbb",lw=.5,ls=":")
        ax.plot(GRID,ref,color=BLACK,lw=.8)
        if profile is None:
            label = panel["status"].replace("accepted onset", "accepted\nonset")
            ax.text(.96,.87,label,transform=ax.transAxes,ha="right",va="top",fontsize=5.6)
        else:
            ax.plot(GRID,profile,color=panel["color"],lw=.95)
        ax.tick_params(labelsize=6,length=2.5,pad=1.5)
        ax.text(.97,.04,f"n = {panel['accepted_bursts']}",transform=ax.transAxes,
                ha="right",va="bottom",fontsize=5.7,color="#444444")
        ax.grid(axis="y",lw=.35,alpha=.23)
    fig.supxlabel(X,x=.52,y=.04,fontsize=8)
    fig.supylabel(Y,x=.012,fontsize=8)
    fig.legend([Line2D([0],[0],color=c,lw=1.3) for c in (BLACK,*COLORS.values())],
               ["Recording",*COLORS],loc="upper center",ncol=5,fontsize=6.0,
               frameon=False,handlelength=1.45,columnspacing=.8,bbox_to_anchor=(.53,.99))
    save(fig,19,"galleria_rappresentanti",
         [source(ORIGINAL,56),source(AUDIT/"reference.json",176),"figura_19_metriche_onset.json"])
    obj = {"figure":19,"dpi":300,"width_mm":190,"layout":{"rows":2,"columns":5},
           "protocol":source(PROTOCOL,5), "branch":"onset_quiet",
           "notes":{"counts":"One median per panel, using every accepted burst. A panel can have a median with fewer than 3 bursts.",
                    "reverberations":"Detected secondary peaks in the median normalized profile, excluding its main peak.",
                    "T":"Archived temporal distance, independent of morphological alignment."},
           "selection":source(ORIGINAL,56),
           "curve_array":str(PLOT_DATA/"onset_plot_data.npz"),
           "reference":{"n_accepted":ref_metrics["epochs_used"],"source":source(AUDIT/"reference.json",176),
                        "profile_key":"reference__recording"},
           "panels":panels}
    (HERE/"figura_19_metriche_onset.json").write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def for_benchmark(i):
    with np.load(ARCHIVED/f"benchmark__{i:03}.npz",allow_pickle=False) as f:
        return selected(*(f[k] for k in ("t","rate","peaks")), f"Candidate {i:03}")


def benchmark_figures(ref):
    norms = {}
    for number, i in ((5,1),(6,3)):
        sim = for_benchmark(i)
        norms[i] = sim["normalized"]
        fig, axes = plt.subplots(1,2,figsize=(8.8,3.1),layout="constrained")
        for ax,k,title,yl in zip(axes,("raw","normalized"),
                                ("Population rate","Baseline-subtracted profiles"),
                                ("Population rate (native units)",Y)):
            band(ax,ref[k],BLACK,f"Recording (n={len(ref['events'])})")
            band(ax,sim[k],BLUE,f"Candidate {i:03} (n={len(sim['events'])})")
            profile_axis(ax)
            ax.set(ylabel=yl,title=title)
        axes[0].legend(frameon=False,fontsize=8)
        save(fig,number,f"benchmark_{i:03}",[str(ARCHIVED/f"benchmark__{i:03}.npz"),
             source(PARENT/"numeri_onset.json",4026),source(AUDIT/"reference.json",176)])
    sim = norms[1]
    fig, axes = plt.subplots(2,2,figsize=(8.8,5.9),layout="constrained")
    for ax, data, title, color in ((axes[0,0],ref["normalized"],"Recording",BLACK),
                                   (axes[0,1],sim,"Candidate 001",BLUE)):
        band(ax,data,color,f"Median and IQR, n = {len(data)}",individual=True)
        profile_axis(ax)
        ax.set_title(title)
        ax.legend(frameon=False,fontsize=8)
    ax = axes[1,0]
    intervals = [(-.1,0),(0,.1),(.1,.25),(.25,.5),(.5,1),(1,1.5),(1.5,2),(2,3)]
    ref_levels, sim_levels = [
        np.stack([data[:,(GRID>=a)&(GRID<b)].mean(axis=1) for a,b in intervals],axis=1)
        for data in (ref["normalized"],sim)]
    center = np.median(ref_levels,axis=0)
    radius = np.maximum(np.max(np.abs(ref_levels-center),axis=0),.05)
    simulated = np.median(sim_levels,axis=0)
    ax.errorbar(np.arange(8),center,yerr=radius,fmt="o",capthick=.75,capsize=3,
                color=BLACK,label="Recording and empirical bounds",lw=.9,ms=3)
    ax.plot(np.arange(8),simulated,"o-",color=BLUE,label="Candidate 001 median",lw=.9,ms=3)
    ax.set_xticks(range(8),[f"{a:g} to {b:g}" for a,b in intervals],rotation=35,ha="right")
    ax.set(title="Normalized levels by time window",ylabel=Y,xlabel="Window from onset (s)")
    ax.legend(frameon=False,fontsize=7)
    ax = axes[1,1]
    post = GRID>=0
    for data,color,label in ((ref["normalized"],BLACK,"Recording"),(sim,BLUE,"Candidate 001")):
        y = np.maximum(data[:,post],0)
        dt = GRID[1] - GRID[0]
        integral = np.c_[np.zeros(len(y)),np.cumsum((y[:,1:]+y[:,:-1])*(dt/2),axis=1)]
        ax.plot(GRID[post], np.median(integral/integral[:,-1:],axis=0), color=color,label=label,lw=1.3)
    ax.set(xlim=(0,3),ylim=(0,1.03),xlabel=X,ylabel="Fraction of positive area",
           title="Cumulative area from burst onset")
    ax.legend(frameon=False,fontsize=7)
    original_limits = O/"analisi_finale_20260922/report_finale/code/final_core.py"
    save(fig,9,"benchmark_diagnostica", [str(ARCHIVED/"benchmark__001.npz"),
         source(original_limits,7),source(original_limits,86),source(AUDIT/"reference.json",176)],
         {"n_recording":len(ref_levels),"n_candidate":len(sim_levels),
          "windows":[{"from":a,"to":b,"recording_median":float(c),"recording_radius":float(r),
                      "candidate_median":float(s)} for (a,b),c,r,s in zip(intervals,center,radius,simulated)],
          "classification":"Descriptive levels using the historical empirical-bound formula. No joint eligibility decision from these panels alone."})


def case_figure(number, name, title, key, bank, reports, scores=None):
    r = reports[key]
    if key+"__t" not in bank:
        SOURCE_MAP[str(number)] = {"state":"unavailable","sources":[r["source"]]}
        return
    t, rate, peaks = (bank[key+"__"+x] for x in ("t","rate","peaks"))
    fig, axes = plt.subplots(2,2,figsize=(9.2,4.4),layout="constrained")
    fig.suptitle(title)
    a,b,c,d = axes.flat
    a.plot(t,rate,color=BLUE,lw=.5)
    a.set(xlabel="Time (s)",ylabel="Population rate (native units)",title="Full simulation")
    rt, rr = (bank["reference__recording__"+x] for x in ("t","rate"))
    b.plot(rt,rr,color=BLACK,lw=.5)
    b.set(xlabel="Time (s)",ylabel="Population rate (native units)",title="Reference recording")
    c.plot(GRID,bank["reference__recording"],color=BLACK,lw=1.25,label="Recording")
    if key in bank:
        c.plot(GRID,bank[key],color=BLUE,lw=1.15,label=f"Simulation (n={r['accepted']})")
        detail = raw_data(bank,key)
        events = sorted(detail["events"],key=lambda x:x["peak_rate"])
        e = events[len(events)//2]
        d.plot(GRID,np.interp(GRID+e["onset_s"],t,rate),color=BLUE,lw=1)
        d.axhline(e["quiet_baseline"],ls=":",color=GREY,lw=.9,label="Quiet baseline")
        d.plot(e["delay_s"],e["peak_rate"],"v",color=RED,ms=4,label="Saved peak")
        d.legend(frameon=False,fontsize=7.5)
    else:
        reason = "no estimable onset" if r["onset_count"]==0 else "no accepted onset-aligned burst"
        c.text(.52,.76,reason,transform=c.transAxes,ha="center",fontsize=9)
        d.text(.5,.5,reason,transform=d.transAxes,ha="center",fontsize=9)
    profile_axis(c)
    c.set_title("Median normalized profile")
    c.legend(frameon=False,fontsize=7.5)
    d.set(xlim=(-1,3),xlabel=X,ylabel="Population rate (native units)",title="Example accepted burst")
    if scores:
        tscore, sscore = scores.get("T"), scores["onset_quiet"]["S"]
        a.set_title(f"Full simulation   T = {value(tscore)}   S = {value(sscore)}")
    save(fig,number,name,[r["source"],source(CURVE_SOURCES,r["line"]),f"onset_plot_data.npz::{key}",
                          source(AUDIT/"reference.json",176),
                          *([source(AUDIT/"tasks.jsonl",scores["line"])] if scores else [])])


def value(v):
    return "n/a" if v is None else f"{v:.3g}"


def ppc_profiles(number, title, group, aliases, denominator, bank, reports):
    rows = [r for r in reports.values() if r["group"]==group]
    labels = {}
    for prefix, text, color in aliases:
        chosen = [r for r in rows if r["task"].startswith(prefix)]
        assert len(chosen) == denominator, (group, prefix, len(chosen), denominator)
        accepted = [r for r in chosen if r.get("accepted",0)>=3 and r["key"] in bank]
        labels[prefix] = (text,color,len(chosen),accepted)
    if not rows or not all(len(group_data[3]) for group_data in labels.values()):
        SOURCE_MAP[str(number)] = {"state":"unavailable","notes":f"Insufficient source membership or profiles for {group}",
                                   "arm_matching":{k:[v[2],len(v[3])] for k,v in labels.items()}}
        return
    fig, axes = plt.subplots(1,2,figsize=(8.8,3.45),layout="constrained",sharey=True)
    for ax,(text,color,n,ok) in zip(axes,labels.values()):
        band(ax,np.asarray([bank[r["key"]] for r in ok]),color,"Simulation median and IQR",individual=True)
        ax.plot(GRID,bank["reference__recording"],color=BLACK,lw=1.5,label="Recording")
        profile_axis(ax)
        ax.set_title(f"{text}\n{len(ok)}/{denominator} with at least 3 accepted bursts",fontsize=9)
        ax.legend(frameon=False,fontsize=7)
    fig.suptitle(title,fontsize=11)
    save(fig,number,group,[str(CURVE_SOURCES),source(AUDIT/"reference.json",176)],
         {k:{"denominator":v[2],"evaluable":len(v[3]),
             "included_sources":{r["key"]:source(CURVE_SOURCES,r["line"]) for r in v[3]}}
          for k,v in labels.items()})


def gallery_seeds(bank,reports):
    fig,axes = plt.subplots(3,4,figsize=(9.2,5.35),layout="constrained",sharex=True,sharey=True)
    for i,ax in enumerate(axes.flat):
        if i == 11:
            ax.set_axis_off()
            continue
        ax.plot(GRID,bank["reference__recording"],color=BLACK,lw=.8)
        if i == 0:
            ax.set_title(f"Recording (n = {reports['reference__recording']['accepted']})",fontsize=8)
        else:
            key=f"seeds__pert_c06_s010_0018__new{i:02}"
            r=reports[key]
            if key in bank:
                ax.plot(GRID,bank[key],color=RED,lw=1)
            else:
                ax.text(.5,.5,"no estimable onset" if not r.get("onset_count") else "no accepted burst",
                        transform=ax.transAxes,ha="center",fontsize=7)
            ax.set_title(f"Seed {i:02} (n = {r.get('accepted',0)})",fontsize=8)
        ax.set(xlim=(-1,3),xticks=[-1,0,1,2,3])
        ax.axvline(0,color=GREY,lw=.55,ls=":")
    fig.suptitle("Candidate 0018 across ten new seeds",fontsize=11)
    fig.supxlabel(X,fontsize=9)
    fig.supylabel(Y,fontsize=9)
    save(fig,22,"galleria_semi_0018",[str(PLOT_DATA/"onset_plot_sources.json"),
         source(PARENT/"multiseed_per_simulazione.csv",1)])


def plot_15():
    onset_path = PARENT/"aries_175830/ri_osservazione_onset.jsonl"
    original = HERE/"fonti_originali_figura15"
    legacy_path = original/"misure_per_variante.csv"
    ref_path = original/"parte1_misura.json"
    rows = json_lines(onset_path)
    legacy = [r for r in table(legacy_path) if r["source"]=="ppc"]
    def repeat_key(r):
        return (r["task"],r["variant"],int(r["repeat"]))
    assert {repeat_key(r) for r in rows} == {repeat_key(r) for r in legacy}
    tags = ("completa","neuroni64","canali64")
    legacy_reference = json_file(ref_path)["reference"]
    reobs = json_file(PARENT/"numeri_onset.json")["reobservation"]["table"]["onset_quiet"]
    specs = [
        ("burst_mean_fr_mean","Mean-to-peak rate"),
        ("burst_numsubpeaks_mean","Mean subpeak count"),
        ("burst_width_std","Burst width SD (s)"),
        ("burst_mean_fr_std","Mean-to-peak rate SD"),
        ("burst_corr_mean","Mean burst correlation"),
        ("dynamic_range","Dynamic range"),
        ("rise_10_90_s","Rise time 10–90% (s)"),
        ("decay_90_10_s","Decay time 90–10% (s)"),
        ("occupancy80_first_second","Occupancy80"),
        ("width_50_s","Width at 50% (s)"),
    ]
    ledger={}
    fig,axes=plt.subplots(2,5,figsize=(11,4.5),layout="constrained")
    for ax,(key,title) in zip(axes.flat,specs):
        uses_onset=key in reobs
        reference=reobs[key]["reference"] if uses_onset else legacy_reference[key]
        ledger[key]={"file":str(onset_path if uses_onset else legacy_path),"reference":reference}
        vals=[]
        for tag in tags:
            per_task=defaultdict(list)
            used_lines=[]
            for r in rows if uses_onset else legacy:
                if r["variant"]!=tag:
                    continue
                if uses_onset:
                    if r["state"]!="read" or r["onset_quiet"]["epochs_used"]<3:
                        continue
                    branch=r["onset_quiet"]
                    x=asnum(branch["shape"].get(key))
                elif not r["error"]:
                    x=asnum(r[key])
                else:
                    continue
                if np.isfinite(x):
                    per_task[r["task"]].append(x)
                    used_lines.append(r["line"])
            values=[float(np.median(v)) for v in per_task.values()]
            if uses_onset:
                assert len(values)==reobs[key]["variants"][tag]["n"]
            ledger[key][tag]={"n":len(values),"input_lines":used_lines}
            vals.append(values)
        box=ax.boxplot(vals,showfliers=True,patch_artist=True,
                      flierprops={"markersize":2,"alpha":.45})
        for patch,color in zip(box["boxes"],("#9e9e9e",BLUE,"#dd789f")):
            patch.set(facecolor=color,alpha=.55,edgecolor=color)
        ax.axhline(reference,ls="--",color=BLACK,lw=.9)
        ax.set_xticks([1,2,3],[f"{lab}\n(n={len(x)})" for lab,x in zip(("All","64 neurons","64 MUA"),vals)],
                      fontsize=6.5)
        ax.set_title(title,fontsize=9)
    fig.suptitle("Posterior predictive simulations under three observation schemes",fontsize=11)
    save(fig,15,"ri_osservazione",[source(legacy_path,1),source(ref_path,2),source(onset_path,1),
                                  source(PARENT/"numeri_onset.json",4889)],ledger)


def combined_points(audit):
    groups=("round_mirato","multiseed","round_locale","adattamento")
    return [r for (group,_),r in audit.items() if group in groups and r.get("T") is not None
            and r.get("onset_quiet",{}).get("S") is not None]


def distances(audit):
    pairs=combined_points(audit)
    round_pairs=[r for r in pairs if r["dataset"]=="round_mirato"]
    ss=np.asarray([r["onset_quiet"]["S"] for r in round_pairs])
    front,minimum=[],np.inf
    for r in sorted(round_pairs,key=lambda r:(r["onset_quiet"]["S"],r["T"])):
        if r["T"]<minimum:
            front.append(r)
            minimum=r["T"]
    fig,ax=plt.subplots(figsize=(8.3,3.45),layout="constrained")
    ax.hist(ss,bins=30,color=BLUE,alpha=.68)
    ax.axvline(1,ls="--",color=BLACK,lw=.9,label="S = 1")
    ax.set(xlabel="Shape distance S",ylabel="Count",
           title=f"Targeted round, paired temporal and shape scores (n = {len(ss)})")
    for r in front:
        ax.axvline(r["onset_quiet"]["S"],color=RED,alpha=.52,lw=.85)
    ax.legend(frameon=False,loc="upper left",fontsize=7.5)
    inset=ax.inset_axes([.63,.50,.33,.44])
    inset.scatter(ss,[r["T"] for r in round_pairs],s=2,color=GREY,alpha=.25)
    inset.plot([r["onset_quiet"]["S"] for r in front],[r["T"] for r in front],"o-",lw=.7,color=RED,ms=3)
    inset.set(xlabel="S",ylabel="T",title="Onset Pareto front")
    inset.tick_params(labelsize=6)
    save(fig,16,"distanze_round",[source(AUDIT/"tasks.jsonl",1)],
         {"n_joint":len(ss),"front":[{"task":r["task"],"line":r["line"]} for r in front]})

    fig,(a,b)=plt.subplots(1,2,figsize=(9.0,3.6),layout="constrained",gridspec_kw={"width_ratios":(1,1.15)})
    s=np.asarray([r["onset_quiet"]["S"] for r in pairs]); t=np.asarray([r["T"] for r in pairs])
    thresholds=np.linspace(.5,4,141)
    fs=np.asarray([(s<c).mean() for c in thresholds]); ft=np.asarray([(t<c).mean() for c in thresholds])
    fj=np.asarray([((s<c)&(t<c)).mean() for c in thresholds])
    for measure,color,style,lab in ((ft,RED,"-","T"),(fs,BLUE,"-","S"),(fj,BLACK,"-","Both"),
                                    (fs*ft,BLACK,"--","Both under independence")):
        a.plot(thresholds,measure,color=color,ls=style,label=lab,lw=1.45)
    a.axvline(1,color=GREY,ls=":",lw=.9)
    a.set(xlabel="Common threshold (descriptive sweep)",ylabel="Fraction of simulations",title="Threshold sensitivity")
    a.legend(frameon=False,fontsize=7)
    for name,color,label in (("round_mirato","#b8b8b8","Targeted round"),
                              ("multiseed","#2a9d8f","New seeds"),("round_locale",BLUE,"Local search"),
                              ("adattamento",RED,"Adaptation")):
        sel=np.asarray([r["dataset"]==name for r in pairs])
        b.scatter(s[sel],t[sel],color=color,s=7 if name=="round_mirato" else 13,
                  alpha=.6,label=f"{label} ({sum(sel)})")
    b.axhline(1,color=BLACK,ls="--",lw=.8)
    b.axvline(1,color=BLACK,ls="--",lw=.8)
    b.set(xlabel="Shape distance S",ylabel="Temporal error T",title=f"Timing and shape (n = {len(pairs)})")
    b.legend(frameon=False,fontsize=7)
    save(fig,29,"tensione_tempi_forma",[source(AUDIT/"tasks.jsonl",1),source(PARENT/"numeri_onset.json",622)])


def read_local(audit):
    combined={}
    for stage in ("screening","validation"):
        rows=table(LOCAL/f"per_task_{stage}.csv")
        for r in rows:
            r["S"]=audit.get(("round_locale",r["task"]),{}).get("onset_quiet",{}).get("S")
        combined[stage]=rows
    return combined["screening"],combined["validation"]


def asnum(v):
    return float(v) if v not in (None,"","None") else np.nan


def grouped(rows,key):
    pairs=defaultdict(list)
    for r in rows:
        pairs[r[key]].append(r)
    return pairs


def local_figures(audit,ref_duty):
    screen, validation = read_local(audit)
    sc, va = grouped(screen,"config_id"), grouped(validation,"config_id")
    center={r["seed_index"]:r for r in sc["center_0018"]}
    selected_cfg=("oat_d26_minus","oat_d24_minus","oat_d18_minus")
    fig,axes=plt.subplots(1,2,figsize=(8.8,7.1),layout="constrained",sharey=True)
    dims={int(r["dimension_index"]):r["dimension_name"].replace("params_","") for r in screen if r["dimension_index"]}
    levels={d:i for i,d in enumerate(sorted(dims))}
    for ax,field,title in zip(axes,("S","temporal_max"),("Change in shape distance S","Change in temporal error T")):
        ref=np.asarray([asnum(r[field]) for r in va["center_0018"]])
        iqr=np.diff(np.nanpercentile(ref,[25,75]))[0]
        ax.axvspan(-iqr/2,iqr/2,color="#dddddd",label="±½ validation IQR")
        ax.axvline(0,color=GREY,lw=.6)
        for key,rows in sc.items():
            if key=="center_0018":
                continue
            level=levels[int(rows[0]["dimension_index"])]
            delta=np.asarray([asnum(r[field])-asnum(center[r["seed_index"]][field]) for r in rows])
            if np.isfinite(delta).any():
                minus=rows[0]["direction"]=="minus"
                ax.scatter(np.nanmedian(delta),level,s=38 if key in selected_cfg else 19,
                           marker="<" if minus else ">",color=BLUE if minus else RED,
                           edgecolor="k" if key in selected_cfg else "none",lw=.65)
        ax.set(title=title,xlabel="Variant minus matched centre")
        ax.grid(axis="y",alpha=.2,lw=.4)
    axes[0].set_yticks(list(levels.values()),[dims[i] for i in levels],fontsize=6.4)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False,fontsize=7)
    save(fig,24,"sensibilita_locale",[source(LOCAL/"per_task_screening.csv",1),
         source(LOCAL/"per_task_validation.csv",1),source(AUDIT/"tasks.jsonl",1)])

    configs=("center_0018",*selected_cfg)
    labels=("Centre 0018","Ipop.Q_ge −","Epop.tau_gi −","Epop.b −")
    fig,axes=plt.subplots(1,3,figsize=(9,3.4),layout="constrained")
    for ax,(field,title,ref) in zip(axes,(("S","Shape distance S",1),("temporal_max","Temporal error T",1),
                                          ("duty_fraction","Duty fraction",ref_duty))):
        for i,cfg in enumerate(configs):
            v=np.asarray([asnum(r[field]) for r in va[cfg]])
            v=v[np.isfinite(v)]
            color=(GREY,BLUE,ORANGE,RED)[i]
            ax.scatter(i+np.random.default_rng(i).uniform(-.12,.12,len(v)),v,color=color,s=18)
            if len(v):
                ax.hlines(np.median(v),i-.22,i+.22,color=BLACK,lw=1.2)
            if field!="duty_fraction":
                av=np.asarray([asnum(r[field]) for r in sc[cfg]])
                if np.isfinite(av).any():
                    ax.scatter(i+.3,np.nanmedian(av),facecolor="white",edgecolor=color,marker="D",s=27)
        ax.axhline(ref,ls="--",color=BLACK,lw=.8)
        ax.set_xticks(range(len(labels)),labels,rotation=22,ha="right",fontsize=7)
        ax.set_title(title,fontsize=9)
    save(fig,25,"validazione_locale",[source(LOCAL/"per_task_validation.csv",1),
         source(LOCAL/"per_task_screening.csv",1),source(AUDIT/"tasks.jsonl",1)])


def training_figure(ref):
    pilot=O/"posterior4plus3_review_20261006/dataset_rows.json"
    by_task={r["task"]:r for r in json_file(pilot)}
    validity=PARENT/"fattibilita_945_per_riga.csv"
    group=[r for r in table(validity) if r["valid"]=="True" and r["split"]=="train"]
    columns=("rise_10_90_s","decay_90_10_s","late_area_fraction")
    titles=("Mean inter-burst interval (s)","Inter-burst interval CV","Mean burst width (s)",
            "Mean burst offset (s)","Rise 10–90% (s)","Decay 90–10% (s)","Late area fraction")
    values=np.asarray([by_task[r["task"]]["x"][:4]+[float(r[k]) for k in columns] for r in group])
    w=[float(r["weight"]) for r in group]
    targets=[ref["source_temporal"][k] for k in ("burst_interval_mean","burst_interval_cv",
              "burst_width_mean","burst_offset_time_mean")]+[ref["branches"]["onset_quiet"]["shape"][k] for k in columns]
    fig,axes=plt.subplots(3,3,figsize=(9,6.0),layout="constrained")
    for i,ax in enumerate(axes.flat):
        if i>=7:
            ax.axis("off")
            continue
        ax.hist(values[:,i],weights=w,bins=35,density=True,color=BLUE,alpha=.6)
        ax.axvline(targets[i],color=BLACK,lw=1.1)
        ax.set_title(titles[i],fontsize=8)
    fig.suptitle(f"Original training split: {len(group)} onset-eligible configurations",fontsize=11)
    save(fig,27,"supporto_pilota",[source(validity,1),source(pilot,1),source(AUDIT/"reference.json",176)],
         "The original weights are retained. These are eligible rows, not a newly fitted model.")


def draw_dose(ref):
    path=PARENT/"dose_risposta_per_simulazione.csv"
    screen=grouped([r for r in table(path) if r["stage"] in ("screening","screening_center_replay")],"config")
    axes_info=(("T","Temporal error T",1),("S_onset","Shape distance S",1),
               ("duty_fraction","Duty fraction",ref["round_duty"]["reference"]),
               ("decay_90_10_s_onset_quiet","Decay time (s)",ref["reference"]["onset_quiet"]["measures"]["decay_90_10_s"]))
    families=[
        ("b", [(f"dose_b_p{x:02}",x) for x in (5,10,20,40,60)], "#e45756"),
        ("τw", [("dose_tw_p10",10),("dose_tw_p25",25)], "#4c78a8"),
        ("b + τw", [("dose_b20_tw10",20),("dose_b40_tw25",40)], "#8e44ad"),
        ("a (beyond prior)", [("dose_a_p12",12.5),("dose_a_p25",25)], "#f28e2b"),
        ("Vreset", [("dose_vreset_p10",10),("dose_vreset_p20",20)], "#2a9d8f"),
        ("Ipop.Q_gi", [("dose_iqgi_p10",10),("dose_iqgi_p20",20)], "#777777"),
    ]
    fig,axes=plt.subplots(1,4,figsize=(11.5,3.3),layout="constrained")
    for ax,(field,title,ref_value) in zip(axes,axes_info):
        for label,doses,color in families:
            data=[]
            for key,x in [("center_0018",0),*doses]:
                vals=np.asarray([asnum(r[field]) for r in screen[key]])
                vals=vals[np.isfinite(vals)]
                if len(vals):
                    data.append((x,*np.percentile(vals,[25,50,75])))
            if len(data)>1:
                x,lo,mid,hi=np.asarray(data).T
                ax.plot(x,mid,"o-",color=color,ms=3,lw=1,label=label)
                ax.fill_between(x,lo,hi,color=color,alpha=.14)
        ax.axhline(ref_value,color=BLACK,ls="--",lw=.85)
        ax.set(xlabel="Step (% of prior width)",title=title)
    axes[0].legend(frameon=False,fontsize=7)
    save(fig,28,"dose_risposta",[source(path,1),source(PARENT/"numeri_onset.json",2687)])


def main():
    global GRID
    plt.rcParams.update({"font.size":8})
    audit={(r["dataset"],r["task"]):r for r in json_lines(AUDIT/"tasks.jsonl")}
    ref_metrics=json_file(AUDIT/"reference.json")
    numeric=json_file(PARENT/"numeri_onset.json")
    text=CURVE_SOURCES.read_text(encoding="utf-8")
    catalogue=json.loads(text)
    lines={}
    for i,line in enumerate(text.splitlines(),1):
        match=re.fullmatch(r'\s+"key": "([^"]+)",',line)
        if match:
            lines[match[1]]=i
    reports={r["key"]:{**r,"line":lines[r["key"]]} for r in catalogue["curves"]}
    pipeline_figure()
    with np.load(PLOT_DATA/"onset_plot_data.npz",allow_pickle=False) as bank:
        GRID=bank["grid"]
        figure_19(bank,reports,audit,ref_metrics["branches"]["onset_quiet"])
        ref=raw_data(bank,"reference__recording")
        benchmark_figures(ref)
        for n, name, title, key, score_key in (
             (7,"prior_045_attivita_tonica","Prior candidate 045: persistent activity","archive__prior__prior_045",None),
             (8,"ricerca_locale_187","Local candidate prior 187/042, seed 930001","archive__mirata__local_prior_187_042_seed930001",None),
             (12,"esempio_ppc_ufficiale","Official PPC candidate 004, seed 0","ppc_nsf__controllo_ufficiale_c004_s0",("ppc_nsf","controllo_ufficiale_c004_s0")),
             (17,"esempio_0490095","Historical shape-rank leader 490095","round__tr_row0490095",("round_mirato","tr_row0490095")),
             (21,"esempio_0018","Candidate 0018, original example seed 07","seeds__pert_c06_s010_0018__new07",("multiseed","pert_c06_s010_0018__new07")),
             (23,"esempio_0013","Candidate 0013, original example seed 06","seeds__pert_c05_s005_0013__new06",("multiseed","pert_c05_s005_0013__new06")),
        ):
            case_figure(n,name,title,key,bank,reports,audit.get(score_key))
        ppc_profiles(11,"Harmonized posterior predictive comparison","ppc_nsf",
                     [("controllo_ufficiale","Official posterior",BLUE),("nsf6_ricostruito","Reconstructed NSF6",RED)],
                     60,bank,reports)
        ppc_profiles(26,"Shape-conditioned pilot: predictive profiles","ppc_4plus3",
                     [("x4_","Four temporal statistics",BLUE),("x7_","Four temporal + three shape statistics",RED)],
                     48,bank,reports)
        ppc_profiles(10,"Early pilot: four versus six statistics","ppc_maf",
                     [("posterior_temporal_4feat","Four statistics (MAF)",BLUE),
                      ("posterior_temporale_morfologico_6feat","Six statistics (MAF)",RED)],
                     20,bank,reports)
        gallery_seeds(bank,reports)
    plot_15()
    distances(audit)
    path=HERE/"figura_20_compromesso_multiseed_onset.png"
    if not path.is_file():
        tradeoff(path)
    SOURCE_MAP["20"]={"file":path.name,"sources":[source(PARENT/"multiseed_per_simulazione.csv",1)]}
    local_figures(audit,numeric["round_duty"]["reference"])
    training_figure(ref_metrics)
    draw_dose(numeric)
    (HERE/"fonti_figure_report.json").write_text(json.dumps(SOURCE_MAP,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
