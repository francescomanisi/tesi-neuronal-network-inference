"""Paired published/recomputed/v43 audit, never a detection-accuracy score."""
from collections import Counter
import html
from pathlib import Path
import numpy as np
import contratto5 as c5
import json_safe
import native_core as core


def paired(rows,left,right,name):
    pairs=[]
    for row in rows:
        try: a,b=float(row[left+name]),float(row[right+name])
        except (TypeError,ValueError,KeyError): continue
        if np.isfinite([a,b]).all() and a>0 and b>0: pairs.append([a,b])
    return np.asarray(pairs,float).reshape(-1,2)


def pair_stats(values):
    if not len(values): return {'n':0}
    logs=np.log10(values); delta=logs[:,1]-logs[:,0]
    correlation=float(np.corrcoef(logs.T)[0,1]) if len(values)>1 and np.std(logs,axis=0).min()>0 else None
    return {'n':len(values),'median_abs_log10_difference':float(np.median(np.abs(delta))),
            'median_ratio':float(np.median(values[:,1]/values[:,0])),
            'fraction_within_factor1_25':float(np.mean(np.abs(delta)<=np.log10(1.25))),
            'correlation_log10':correlation,'not_accuracy':True}


def generate(output,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    output=Path(output)
    summary={'comparisons':{},'states':dict(Counter(r['state'] for r in rows)),
             'meaning':'Agreement only. Published->recomputed includes reproduction differences; recomputed->v43 isolates analysis on one rate.',
             'statistics':'unweighted descriptive agreement on paired positive finite values; no threshold for permitting fine tuning'}
    fig,axes=plt.subplots(2,4,figsize=(17,8),squeeze=False)
    for i,(left,right,label) in enumerate([('published_','originale_','CSV pubblicato / ufficiale ricalcolato'),
                                          ('originale_','v43_','Ufficiale ricalcolato / v4.3, stessa traccia')]):
        for ax,name in zip(axes[i],c5.FEATURES_4):
            values=paired(rows,left,right,name)
            summary['comparisons'][left+'to_'+right+name]=pair_stats(values)
            if len(values):
                ax.scatter(values[:,0],values[:,1],s=7,alpha=.25)
                low,high=float(values.min()),float(values.max())
                if high==low: low*=.8; high*=1.2
                ax.plot([low,high],[low,high],color='black',lw=1)
                ax.set_xscale('log'); ax.set_yscale('log')
                ticks=np.geomspace(low,high,3)
                ax.set_xticks(ticks); ax.set_yticks(ticks)
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:format(v,'.3g')))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:format(v,'.3g')))
                ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
            else: ax.text(.5,.5,'Nessuna coppia misurabile',ha='center',transform=ax.transAxes)
            ax.set_title(name.replace('burst_','')+' | n='+str(len(values)),fontsize=10)
            ax.set_xlabel(left.rstrip('_')); ax.set_ylabel(right.rstrip('_'))
            if ax is axes[i,0]: ax.text(0,1.15,label,transform=ax.transAxes,fontsize=10)
    note=' | QA ARTIFICIALE, NON RISULTATO HPC' if core.read(output/'run_status.json',{}).get('state')=='technical_fixture_only' else ''
    fig.suptitle('Confronto delle statistiche: accordo numerico, non verita biologica'+note)
    fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(output/'CONFRONTO_CSV.png',dpi=135); plt.close(fig)
    summary['audit_figures']=audit_gallery(output)
    json_safe.write_json(output/'CONFRONTO_CSV.json',summary)
    return summary


def audit_gallery(output):
    import matplotlib.pyplot as plt
    output=Path(output); gallery=output/'AUDIT_RILEVATORE'; gallery.mkdir(exist_ok=True)
    plan=core.read(output/'raw_plan.json',[]); pages=[]
    for item in plan:
        if not item.get('keep_audit_trace'): continue
        folder=output/'remeasured'/item['task']/'measurements'
        files=[folder/m/'rate_trace.npz' for m in c5.MEASUREMENT_METHODS]
        if not all(p.is_file() for p in files): continue
        arrays=[]
        for path in files:
            with np.load(path,allow_pickle=False) as z: arrays.append({k:np.asarray(z[k]) for k in z.files})
        fig,axes=plt.subplots(3,1,figsize=(15,8),gridspec_kw={'height_ratios':[3,3,1]})
        for ax,window in zip(axes[:2],[(0,200.1),(60,80)]):
            a=arrays[0]; mask=(a['t']>=window[0])&(a['t']<=window[1])
            ax.plot(a['t'][mask],a['rate'][mask],color='black',lw=.5)
            ax.set_xlim(*window); ax.set_ylabel('Rate per unita nativa')
            low,high=float(np.min(a['rate'])),float(np.max(a['rate']))
            span=max(high-low,1e-3)
            ax.set_ylim(min(low,0.)-.02*span,max(high,1e-3)+.05*span)
            for tr,method,color in zip(arrays,c5.MEASUREMENT_METHODS,['#b45309','#0369a1']):
                t=tr['burst_times']; h=tr['burst_heights']; keep=(t>=window[0])&(t<=window[1])
                ax.scatter(t[keep],h[keep],s=20,marker='o' if method=='v43' else 'x',color=color,label=method)
            ax.legend(loc='upper right')
        for y,tr,method,color in zip([0,1],arrays,c5.MEASUREMENT_METHODS,['#b45309','#0369a1']):
            axes[2].scatter(tr['burst_times'],np.full(len(tr['burst_times']),y),s=18,color=color,label=method)
        axes[2].set_yticks([0,1],['originale','v4.3']); axes[2].set_xlim(0,200.1)
        axes[2].set_xlabel('Tempo (s)'); axes[2].set_ylim(-.5,1.5)
        fig.suptitle(item['task']+' | campione predichiarato; stesso rate; nessuna verita annotata')
        fig.tight_layout(rect=(0,0,1,.95)); name=item['task']+'.png'; fig.savefig(gallery/name,dpi=120); plt.close(fig)
        pages.append('<article><h2>'+html.escape(item['task'])+'</h2><img loading="lazy" style="width:100%" src="'+name+'"></article>')
    (gallery/'APRI_QUI.html').write_text('<!doctype html><meta charset="utf-8"><a href="../APRI_QUI.html">Indice</a><h1>Audit v4.3 / originale</h1><p>Tracce scelte prima delle misure. Nessuna annotazione indipendente: i marcatori non sono verita biologica.</p>'+''.join(pages),encoding='utf-8')
    return len(pages)


def body(output):
    output=Path(output)
    selection=core.read(output/'SELEZIONE.json',{})
    index=core.read(output/'INDICE_DATASET.json',{})
    summary=core.read(output/'CONFRONTO_CSV.json',{})
    text='<h2>Dataset e confronto degli estrattori</h2><p>Righe CSV lette: '+html.escape(str(index.get('counts',{}).get('rows_read')))
    text+='; raw riusati: '+str(selection.get('reused'))+'; nuove simulazioni pianificate: '+str(selection.get('new'))+'.</p>'
    text+='<p class="notice">Il CSV originale e letto interamente, ma solo il campione selezionato e rimisurato. '
    text+='Selezione stratificata indipendente dai reali; pesi inversi delle probabilita di inclusione in training/validation/test. '
    text+='La numerosita effettiva e riportata in staged/stage_report.json. Similarita dei CSV non dimostra accuratezza del detector.</p>'
    text+='<p><a href="CONFRONTO_CSV.csv">Tre serie di statistiche e parametri</a> | <a href="TRAINING_V43.csv">CSV usato per l adattamento</a> | '
    text+='<a href="SELEZIONE.json">Selezione e probabilita</a> | <a href="INVENTARIO_RAW.json">Inventario raw</a> | <a href="AUDIT_RILEVATORE/APRI_QUI.html">Audit tracce predichiarate</a></p>'
    if (output/'CONFRONTO_CSV.png').is_file(): text+='<img src="CONFRONTO_CSV.png">'
    else: text+='<p>Confronto CSV non ancora disponibile: consultare lo stato del job.</p>'
    return text
