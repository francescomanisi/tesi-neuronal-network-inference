"""Predeclared motivating parameter point, independent synthetic observation and PPC.
This one point is not SBC and is not chosen for good posterior performance.
"""
from pathlib import Path
import html
import numpy as np
from core import base_params,simulate,physical,write_json,identity
from features import extract,transform,NAMES

def run(c,model,out,n=12):
    if not 1<=n<=64:raise ValueError('Reference PPC budget: 1..64 draws')
    from posterior import load,sample
    from report import plt,line
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    p=base_params(c);theta=np.array([p[k] for k in c['free']])
    observed,meta=simulate(c,theta,600022)
    s,info,_=extract(observed,c);np.savez_compressed(out/'observation.npz',a=observed)
    net,ck=load(c,model);units=sample(net,ck,s,256,700022);thetas=physical(c,units)
    np.savetxt(out/'posterior_theta.csv',thetas,delimiter=',',header=','.join(c['free']),comments='')
    rows=[]
    for i,t in enumerate(thetas[:n]):
        a,m=simulate(c,t,800022+i);v,_,_=extract(a,c)
        np.savez_compressed(out/f'ppc_{i:03d}.npz',a=a)
        rows.append({'draw':i,'theta':t.tolist(),'seed':800022+i,'features':v.tolist(),'distance':float(np.sqrt(np.mean(((transform(v)-transform(s))/np.array(ck['std']))**2)))})
    fig,axs=plt.subplots(4,2,figsize=(14,10))
    examples=[('Punto della figura, seed indipendente',observed)]+[(f'Prima estrazione {i}',np.load(out/f'ppc_{i:03d}.npz')['a']) for i in range(min(3,n))]
    for pair,(label,a) in zip(axs,examples):
        line(pair[0],a,c,label,'#2166ac')
        _,inf,(tt,y,x)=extract(a,c);events=[e for e in inf['events'] if not e['left_censored'] and not e['right_censored']]
        if events:
            ev=sorted(events,key=lambda e:e['duration_s'])[len(events)//2];center=ev['peak_s'];keep=(tt>=center-.5)&(tt<=center+2.5)
            pair[1].plot(tt[keep]-center,x[keep]);pair[1].set(xlabel='Tempo dal proprio picco (s)',ylabel='Rate miscela E/I (Hz)',title='Episodio di durata mediana; tempo invariato')
        else:pair[1].text(.1,.5,'Nessun episodio completo',transform=pair[1].transAxes)
    fig.suptitle('Prova separata sul punto motivante: primi campioni, non i migliori')
    fig.tight_layout();fig.savefig(out/'reference_ppc.png',dpi=130);plt.close(fig)
    r={'identity':identity(c),'type':'single known-parameter synthetic test; not calibration','selection':'Exact base point supplied in ringing_rare.txt (or defaults for paper4), chosen before fitting, new seed600022','true_theta':theta.tolist(),'observation':meta,'features':s.tolist(),'events':info,'ppc':rows}
    write_json(out/'reference.json',r)
    table=f'<table><tr><th>Caratteristica</th><th>Osservazione sintetica</th><th>Mediana dei {len(rows)} PPC</th></tr>'
    for j,name in enumerate(NAMES):table+=f'<tr><td>{html.escape(name)}</td><td>{s[j]:.4g}</td><td>{np.median([p["features"][j] for p in rows]):.4g}</td></tr>'
    (out/'APRI_QUI.html').write_text('<meta charset="utf-8"><style>body{font:17px system-ui;max-width:1400px;margin:auto}img{max-width:100%}td,th{padding:7px;border:1px solid #ccc}</style><h1>Punto della figura: prova sintetica indipendente</h1><p>Parametri del punto fornito, seed diverso, posterior già addestrato. Non sono dati MEA e una sola osservazione non valida la calibrazione. Nessun campione è scelto per somiglianza nelle prime tre righe simulate.</p><a href="reference_ppc.png"><img src="reference_ppc.png"></a>'+table+'</table>',encoding='utf-8')
    return r
