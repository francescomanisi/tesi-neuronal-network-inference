"""Readable report with unsorted PPC and all ten nearest draws, explicitly exploratory."""
from pathlib import Path
import html,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import write_json,to_unit
from features import extract,NAMES

def line(ax,a,c,label,color):
    s,info,(t,y,x)=extract(a,c);ax.plot(t,x,color=color,lw=.8,label=label)
    for e in info['events']:ax.axvspan(e['onset_s'],e['end_s'],color=color,alpha=.12)
    ax.set(xlabel='Tempo dopo il burn-in (s)',ylabel='Rate miscela E/I (Hz)');ax.legend(fontsize=8)

def render(c,out,model=None,numerical=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);blocks=[];figs=[]
    vr=out/'validation.json'
    if vr.exists():
        r=json.loads(vr.read_text());obs=np.load(out/'synthetic_observation.npz')['a']
        fig,axs=plt.subplots(3,1,figsize=(14,8),sharex=True)
        line(axs[0],obs,c,'Osservazione SINTETICA, theta noto','#2166ac')
        for ax,arm in zip(axs[1:],['posterior','prior']):
            rows=[p for p in r['ppc'] if p['arm']==arm]
            for p in rows[:3]:line(ax,np.load(out/p['trace'])['a'],c,f'{arm}, estrazione {p["index"]}', '#238b45' if arm=='posterior' else '#d95f0e')
        fig.suptitle('Prime estrazioni senza selezione; nessuna corrispondenza di fase')
        fig.tight_layout();fig.savefig(out/'ppc_non_selezionate.png',dpi=130);plt.close(fig);figs.append('ppc_non_selezionate.png')
        rows=sorted((p for p in r['ppc'] if p['arm']=='posterior'),key=lambda p:p['distance_standardized_features'])[:10]
        fig,axs=plt.subplots(len(rows)+1,1,figsize=(14,2*(len(rows)+1)),sharex=True)
        line(axs[0],obs,c,'Osservazione sintetica','#2166ac')
        for ax,p in zip(axs[1:],rows):line(ax,np.load(out/p['trace'])['a'],c,f'PPC {p["index"]}: distanza={p["distance_standardized_features"]:.3g}','#238b45')
        fig.suptitle('Dieci più vicine nel piccolo campione PPC: selezione descrittiva, non misura di accuratezza')
        fig.tight_layout();fig.savefig(out/'top10.png',dpi=110);plt.close(fig);figs.append('top10.png')
        first=[p for p in r['ppc'] if p['arm']=='posterior'][:2]
        shape_inputs=[('Osservazione sintetica',obs)]+[(f'Estrazione non selezionata {p["index"]}',np.load(out/p['trace'])['a']) for p in first]
        if rows:shape_inputs.append(('Più vicina per statistiche',np.load(out/rows[0]['trace'])['a']))
        fig,axs=plt.subplots(len(shape_inputs),2,figsize=(12,2.4*len(shape_inputs)),squeeze=False)
        for pair,(label,a) in zip(axs,shape_inputs):
            _,info,(t,y,x)=extract(a,c);ev=[e for e in info['events'] if not e['left_censored'] and not e['right_censored']]
            if not ev:
                for ax in pair:ax.text(.05,.5,label+': nessun episodio completo',transform=ax.transAxes)
                continue
            ev=sorted(ev,key=lambda e:e['duration_s']);e=ev[len(ev)//2];center=e['peak_s'];keep=(t>=center-.5)&(t<=center+2.5)
            pair[0].plot(t[keep]-center,x[keep]);pair[0].set(title=label,ylabel='Rate (Hz)',xlabel='Tempo dal proprio picco (s)')
            pair[1].plot(t[keep]-center,(x[keep]-info['baseline_hz'])/e['height_hz']);pair[1].set(title='Forma normalizzata: scala rimossa',ylabel='(rate - fondo) / altezza',xlabel='Tempo dal proprio picco (s)')
        fig.suptitle('Episodio di durata mediana: tempi invariati, ogni traccia allineata al proprio picco')
        fig.tight_layout();fig.savefig(out/'morphology.png',dpi=140);plt.close(fig);figs.append('morphology.png')
        samples=np.load(out/'posterior_samples.npz');u=samples['unit_samples'][r['ppc_target_position']]
        fig,axs=plt.subplots(1,u.shape[1],figsize=(14,3))
        true_unit=to_unit(c,np.asarray(r['true_theta']))
        for j,(ax,name) in enumerate(zip(axs,r['names'])):
            ax.hist(u[:,j],bins=20,density=True);ax.axhline(1,color='grey',ls='--');ax.axvline(true_unit[j],color='red');ax.set(title=name,xlim=(0,1),xlabel='Coordinata nel prior; rosso = vero')
        fig.suptitle('Posterior marginali; linea tratteggiata = prior uniforme');fig.tight_layout();fig.savefig(out/'posterior.png',dpi=130);plt.close(fig);figs.append('posterior.png')
        fig,axs=plt.subplots(1,2,figsize=(12,4));nominal=np.array([.5,.8,.9])
        for j,name in enumerate(r['names']):
            measured=np.array([r['marginal_coverage'][str(v)][j] for v in nominal])
            axs[0].plot(nominal,measured,'o-',label=name)
        axs[0].plot([0,1],[0,1],'k--');axs[0].set(xlabel='Copertura nominale',ylabel='Frazione di verità coperte',xlim=(.4,1),ylim=(.3,1),title=f'Copertura marginale: {r["n_cases"]} casi');axs[0].legend(fontsize=8)
        rank=samples['ranks']/(r['n_posterior_draws']+1)
        for j,name in enumerate(r['names']):axs[1].hist(rank[:,j],bins=np.linspace(0,1,9),histtype='step',label=name)
        axs[1].axhline(len(rank)/8,color='grey',ls='--');axs[1].set(xlabel='Rank normalizzato',ylabel='Conteggi',title='SBC esplorativa: un istogramma uniforme non basta');axs[1].legend(fontsize=8)
        fig.tight_layout();fig.savefig(out/'calibration.png',dpi=130);plt.close(fig);figs.append('calibration.png')
        blocks.append(f'<p>Test sintetici indipendenti: {r["n_cases"]}. Non è una validazione biologica.</p>')
        blocks.append('<p>Target PPC: '+html.escape(r['target_selection'])+'</p>')
        blocks.append('<table><tr><th>Parametro</th><th>Copertura 90%</th><th>Larghezza 90% / prior</th><th>Errore punto posterior</th><th>Errore punto prior</th></tr>')
        for j,k in enumerate(r['names']):blocks.append('<tr><td>'+html.escape(k)+'</td>'+''.join(f'<td>{v[j]:.3f}</td>' for v in [r['marginal_coverage']['0.9'],r['mean_90pct_width_prior_units'],r['median_point_abs_error_prior_units'],r['prior_median_abs_error_prior_units']])+'</tr>')
        blocks.append('</table><ul>'+''.join('<li>'+html.escape(s)+'</li>' for s in r['limitations'])+'</ul>')
    if model and (Path(model)/'training.json').exists():
        tr=json.loads((Path(model)/'training.json').read_text());hh=tr.pop('history');fig,ax=plt.subplots(figsize=(8,3))
        ax.plot([h['train_nll_logit'] for h in hh],label='Train');ax.plot([h['validation_nll_logit'] for h in hh],label='Validation');ax.legend();ax.set(xlabel='Epoca',ylabel='NLL nello spazio logit');fig.tight_layout();fig.savefig(out/'training.png',dpi=130);plt.close(fig);figs.append('training.png')
        blocks.append('<pre>'+html.escape(json.dumps(tr,indent=2))+'</pre>')
        curve=[]
        for f in sorted(Path(model).parent.glob('curve*/training.json')):
            p=json.loads(f.read_text());curve.append(p)
        if curve:
            curve.append(tr);curve=sorted(curve,key=lambda p:p['n_train'])
            fig,axs=plt.subplots(1,2,figsize=(11,3.5))
            axs[0].plot([p['n_train'] for p in curve],[p['test_nll_logit'] for p in curve],'o-')
            if 'prior_test_nll_logit' in tr:axs[0].axhline(tr['prior_test_nll_logit'],color='grey',ls='--',label='Prior');axs[0].legend()
            axs[0].set(xlabel='Circuiti train',ylabel='NLL test (minore è migliore)',title='Stesso test, quantità di dati crescente')
            axs[1].plot([p['n_train'] for p in curve],[p['training_wall_s'] for p in curve],'o-');axs[1].set(xlabel='Circuiti train',ylabel='Tempo fit misurato (s)',title='Esclude import, simulazione e diagnostiche')
            fig.tight_layout();fig.savefig(out/'learning_curve.png',dpi=130);plt.close(fig);figs.append('learning_curve.png')
    if numerical:
        r=json.loads((Path(numerical)/'numerics.json').read_text());blocks.append('<h2>Controllo numerico</h2><p>'+html.escape(r['conclusion'])+'</p><table><tr><th>dt ms</th><th>Fast</th><th>Deterministico</th><th>Seed</th><th>Eventi completi</th><th>IBI s</th><th>CV</th><th>Durata s</th></tr>')
        for p in r['rows']:
            f=p['features'];blocks.append(f'<tr><td>{p["dt_ms"]}</td><td>{p["fast"]}</td><td>{p["deterministic"]}</td><td>{p["seed"]}</td><td>{f[3]:g}</td><td>{f[6]:.3g}</td><td>{f[7]:.3g}</td><td>{f[8]:.3g}</td></tr>')
        blocks.append('</table><p>Uno zero per IBI/CV può indicare indisponibilità: leggere has_ibi/has_cv nel CSV.</p>')
        chosen=[p for p in r['rows'] if not p['deterministic'] and p['seed']==102]
        fig,axs=plt.subplots(len(chosen),2,figsize=(15,2.3*len(chosen)),squeeze=False)
        for pair,p in zip(axs,chosen):
            a=np.load(Path(numerical)/p['trace'])['a'];s,info,(t,y,x)=extract(a,c)
            line(pair[0],a,c,f'dt={p["dt_ms"]} ms, fast={p["fast"]}, seed102','#2166ac')
            ev=[e for e in info['events'] if not e['left_censored'] and not e['right_censored']]
            center=ev[0]['peak_s'] if ev else float(t[int(np.argmax(x))])
            keep=(t>=center-1)&(t<=center+3)
            pair[1].plot(t[keep]-center,x[keep],lw=1);pair[1].set(xlabel='Tempo dal proprio picco (s)',ylabel='Rate miscela E/I (Hz)')
        fig.suptitle('Passi numerici e transfer: realizzazioni indipendenti, zoom sul primo episodio completo')
        fig.tight_layout();fig.savefig(out/'numerical_waveforms.png',dpi=125);plt.close(fig);figs.append('numerical_waveforms.png')
        fig,ax=plt.subplots(figsize=(10,4));c0=dict(c);c0['burn_s']=0.
        for p in r['rows']:
            if not p['deterministic']:continue
            a=np.load(Path(numerical)/p['trace'])['a'];_,_,(t,y,x)=extract(a[a[:,0]<=2500],c0)
            ax.plot(t,x,lw=.8,label=f'dt={p["dt_ms"]}, fast={p["fast"]}')
        ax.set(xlabel='Tempo da inizializzazione (s)',ylabel='Rate miscela E/I (Hz)',title='Transitorio deterministico: confronto numerico, escluso dal training')
        ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'deterministic_transient.png',dpi=140);plt.close(fig);figs.append('deterministic_transient.png')
    title='Gigante SBI — '+c['name']
    content='<!doctype html><html lang="it"><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>body{font:17px system-ui;max-width:1400px;margin:30px auto;padding:20px}img{max-width:100%;border:1px solid #ddd}td,th{border:1px solid #ddd;padding:8px}table{border-collapse:collapse}pre{white-space:pre-wrap}</style><h1>'+html.escape(title)+'</h1><p>Esperimento pilota, non confronto con registrazioni MEA. C e osservazione identificati nel manifest. Estensioni diverse dal paper sono esplicite nella configurazione.</p>'+''.join(blocks)+''.join(f'<h2>{html.escape(f)}</h2><a href="{f}"><img src="{f}"></a>' for f in figs)+'</html>'
    (out/'APRI_QUI.html').write_text(content,encoding='utf-8')
