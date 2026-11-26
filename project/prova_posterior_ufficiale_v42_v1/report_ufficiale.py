"""Censimento di tutti8task, rate nativo e diagnostica v4.2 distinti."""
import csv
import html
import json
from pathlib import Path
import tarfile
import numpy as np

import cohort_task
import json_safe


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def collect(output,spec):
    output=Path(output);rows=[]
    for task in read(output/"plan.json",[]):
        folder=output/"tasks"/task["task"]
        status=read(folder/"status.json",{})
        native=read(folder/"native_analysis.json",{})
        v42=read(folder/"analysis.json",{})
        ident=read(folder/"identity_report.json",{})
        row={"task":task["task"],"sample_row":task["sample_row"],
            "replicate":task["replicate"],"random_seed":task["random_seed"],
            "batch_seed":task["batch_seed"],"state":status.get("state","not_started"),
            "reason":status.get("reason"),"identity_ok":ident.get("ok"),
            "native_state":native.get("state"),"native_bursts":native.get("detected"),
            "v42_bursts":(v42.get("burst") or {}).get("anchored"),
            "native_frequency_per_min":native.get("frequency_per_min"),
            "v42_frequency_per_min":(v42.get("burst") or {}).get("frequency_per_min")}
        for name in spec["feature_order"]:
            row["target_"+name]=spec["target"]["reference_features"][name]
            row["native_"+name]=(native.get("features") or {}).get(name)
            row["v42_"+name]=(v42.get("features") or {}).get(name)
        rows.append(row)
    return rows


def load_trace(path):
    if not path.is_file():return None
    with np.load(path,allow_pickle=False) as data:
        return {key:np.asarray(data[key],dtype=float) for key in data.files}


def first_normalized(trace):
    if trace is None:return None
    relative=np.arange(-1000,1501)*.001
    for anchor in trace["burst_times"]:
        if anchor-1 < trace["t"][0] or anchor+1.5 > trace["t"][-1]:continue
        y=np.interp(anchor+relative,trace["t"],trace["rate"])
        baseline=np.median(y[(relative>=-1)&(relative<-.6)])
        amplitude=y[1000]-baseline
        if amplitude>0:return relative,(y-baseline)/amplitude,float(anchor)
    return None


def figures(output,spec,rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output=Path(output);folder=output/"FIGURE";folder.mkdir(exist_ok=True)
    real=load_trace(output/"target/rate_trace.npz")
    made=[]
    for row in rows:
        task_folder=output/"tasks"/row["task"]
        native=load_trace(task_folder/"native_rate_trace.npz")
        proxy=load_trace(task_folder/"rate_trace.npz")
        fig,axes=plt.subplots(4,1,figsize=(13,12),constrained_layout=True)
        for axis,trace,title in zip(axes[:3],[real,native,proxy],[
            "Sara CGP: finestra reale, eventi v4.2/MK1 (ingresso)",
            "AutoMIND nativo: popolazione e rilevatore originali",
            "Diagnostica separata: simulazione vistaMEA60 e v4.2/MK1"]):
            if trace is None:
                axis.text(.5,.5,"Traccia non disponibile; esito: "+row["state"],ha="center",transform=axis.transAxes)
            else:
                t=trace["t"]-trace["t"][0]
                axis.plot(t,trace["rate"],color="#333333",lw=.7)
                axis.scatter(trace["burst_times"],trace["burst_heights"],s=11,color="#ca711b")
            axis.set_title(title,fontsize=10)
            axis.set_xlim(0,spec["target"]["duration_s"])
            axis.set_ylabel("Rate (scala propria)")
            axis.set_xlabel("Secondi dall'inizio della finestra")
        for trace,color,label in [(real,"#1868a0","Sara"),(native,"#d66a16","AutoMIND nativo"),
                                  (proxy,"#258458","Simulato proxyMEA60")]:
            normalized=first_normalized(trace)
            if normalized:
                x,y,anchor=normalized
                axes[3].plot(x,y,lw=1,color=color,label=label+"; primo evento completo %.3f s"%anchor)
        axes[3].set_xlim(-1,1.5)
        axes[3].set_title("Primo evento completo di ciascuna traccia; forma normalizzata, tempo invariato",fontsize=10)
        axes[3].set_xlabel("Tempo dalla propria ancora (s)");axes[3].set_ylabel("Altezza normalizzata")
        if axes[3].lines:axes[3].legend(fontsize=8)
        else:axes[3].text(.5,.5,"Nessun evento normalizzabile",ha="center",transform=axes[3].transAxes)
        fig.suptitle(row["task"]+" | "+row["state"]+"\nCheckpoint ufficiale; ingresso v4.2 esplorativo; ampiezza MEA non calibrata",fontsize=12)
        name=row["task"]+".png";fig.savefig(folder/name,dpi=145);plt.close(fig)
        made.append("FIGURE/"+name)
    # Nessun ordinamento per accordo: tutti i casi restano nel loro ordine di campionamento.
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for axis,name in zip(axes.flat,spec["feature_order"]):
        axis.axhline(1,color="black",ls="--",label="Target reale")
        for i,row in enumerate(rows):
            target=row["target_"+name]
            for prefix,color,marker in [("native_","#d66a16","o"),("v42_","#258458","x")]:
                value=row[prefix+name]
                if value is not None and np.isfinite(value) and value>0:
                    axis.scatter(i+(.08 if prefix=="native_" else -.08),value/target,color=color,marker=marker,
                        label=("Nativo" if prefix=="native_" else "v4.2 proxy") if i==0 else None)
        axis.set_yscale("log");axis.set_title(name);axis.set_ylabel("Simulato / target v4.2")
        axis.set_xticks(range(len(rows)),[r["task"] for r in rows],rotation=60,ha="right",fontsize=7)
        axis.grid(alpha=.2)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    if handles:axes.flat[0].legend(handles,labels,fontsize=8)
    fig.suptitle("Misure native e proxy distinte; campioni ad alta densita, non campioni imparziali",fontsize=12)
    fig.savefig(folder/"confronto_statistiche.png",dpi=145);plt.close(fig)
    made.insert(0,"FIGURE/confronto_statistiche.png")
    return made


def generate(output,spec):
    output=Path(output);rows=collect(output,spec)
    if rows:
        with (output/"RISULTATI.csv").open("w",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    counts={}
    for row in rows:counts[row["state"]]=counts.get(row["state"],0)+1
    json_safe.write_json(output/"summary.json",{"planned":spec["n_simulations"],"counts":counts,
        "rows":rows,"official_checkpoint":spec["inputs"]["posterior"],"retraining":False,
        "measurement_shift_validated":False,"samples_high_density_not_unbiased":True})
    try:images=figures(output,spec,rows);plot_error=None
    except Exception as exc:images=[];plot_error=type(exc).__name__+": "+str(exc)
    json_safe.write_json(output/"figures_status.json",{"images":images,"error":plot_error})
    state=read(output/"run_status.json",{})
    if state.get("state")=="complete" and (plot_error or len(images)!=spec["n_simulations"]+1
            or any(not (output/name).is_file() for name in images)):
        state.update(state="science_complete_report_incomplete",science_exit_code=0,exit_code=2,
            report_error=plot_error or "Confronto visivo incompleto: attese9figure")
        json_safe.write_json(output/"run_status.json",state)
    intro=("Prova esplorativa richiesta: eventi reali Sara-CGP trovati con v4.2, quattro statistiche MK1, "
        "checkpoint ufficiale5065886 e suo scaler salvato. Nessun riaddestramento. L'ingresso usa "
        "una misura diversa da quella del training ufficiale: compatibilita NON dimostrata. "
        "Una API riuscita o una singola traccia simile non validano l'inferenza.")
    recipe=("Ricetta Demo2:20campioni selezionati ad alta densita fra4000proposte (fattore200), "
        "primi4circuiti nell'ordine del helper ufficiale,2semi ciascuno. Non sono estrazioni "
        "imparziali dal posterior. Tutte8le simulazioni sono riportate, senza scegliere la migliore. "
        "Il rate nativo usa popolazione e analisi degli autori; la vistaMEA60/v4.2 e una diagnostica "
        "separata. Assi di ampiezza indipendenti, normalizzazione della forma senza timewarp.")
    md="# Posterior ufficiale con ingresso v4.2\n\n"+intro+"\n\n"+recipe+"\n\n"
    md+="Stato: "+state.get("state","unknown")+". Esiti: "+json.dumps(counts)+"\n\n"
    md+="Target: SaraCGP,800.4--1000.5s. I file RISULTATI.csv e summary.json mantengono il censimento completo.\n"
    if state.get("reason"):md+="\nErrore:\n```\n"+str(state["reason"])+"\n```\n"
    if plot_error:md+="\nErrore figure: "+plot_error+"\n"
    (output/"RAPPORTO.md").write_text(md,encoding="utf-8",newline="\n")
    body="<h1>Posterior ufficiale: ingresso reale con v4.2</h1><p>"+html.escape(intro)+"</p><p>"+html.escape(recipe)+"</p>"
    body+="<pre>"+html.escape(md)+"</pre><p><a href=\"RISULTATI.csv\">Tutti i risultati CSV</a></p>"
    body+="<table><tr><th>Task</th><th>Stato</th><th>Burst nativi</th><th>Burst v4.2</th></tr>"
    for row in rows:
        body+="<tr>"+"".join("<td>"+html.escape(str(row[key]))+"</td>" for key in
            ("task","state","native_bursts","v42_bursts"))+"</tr>"
    body+="</table>"
    for image in images:body+='<img alt="Confronto" src="'+image+'">'
    (output/"APRI_QUI.html").write_text('<!doctype html><html lang="it"><meta charset="utf-8">'
        '<title>Prova posterior ufficiale</title><style>body{font:16px sans-serif;margin:28px}'
        'img{max-width:100%}pre{white-space:pre-wrap}td,th{border:1px solid #ddd;padding:6px}'
        'table{border-collapse:collapse}</style>'+body+'</html>\n',encoding="utf-8",newline="\n")
    return rows


def archive(output):
    output=Path(output).resolve();target=output/"report_posterior_ufficiale_v42.tar.gz"
    temp=output/(target.name+".tmp")
    with tarfile.open(temp,"w:gz") as tar:
        for path in sorted(output.rglob('*')):
            relative=path.relative_to(output)
            if not path.is_file() or path.is_symlink() or path in (target,temp):continue
            if path.name=="execution.lock" or path.name.endswith('.tmp'):continue
            if any(x in relative.parts for x in ('cython_cache','matplotlib_cache','__pycache__')):continue
            if path.suffix in ('.pickle','.pyc'):continue
            tar.add(path,arcname=str(Path("prova_posterior_ufficiale_v42_v1")/relative),recursive=False)
    temp.replace(target);return target
