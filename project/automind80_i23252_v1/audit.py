import argparse,json,tarfile,traceback,html
from pathlib import Path
import numpy as np
from core import write,digest
from spiq_io import read_meta,read_spikes
from inventario import fingerprint
from backend import Backend,count

ROOT=Path(__file__).resolve().parent
ARCHIVE='report_automind80_i23252_da_condividere.tar.gz'

def verify_prior(prior):
    prior=Path(prior)
    for name,sha in json.loads((ROOT/'EXPECTED_PRIOR.json').read_text()).items():
        if digest(prior/name)!=sha:raise ValueError('Previous job145153 changed: '+name)

def plot(path,t,rate,trains,groups,a,b,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,1,figsize=(14,7),sharex=True)
    m=(t>=a)&(t<b);ax[0].plot(t[m],rate[m],color='black',lw=.65)
    for label,color,level in [('AutoMIND 0.8','green',.97),('v4','blue',.92),('v4.1','crimson',.87)]:
        ax[0].plot([],[],color=color,label=label)
        for e in groups[label]:
            if a<=e['peak_s']<b:ax[0].axvline(e['peak_s'],ymin=level-.07,ymax=level,color=color,lw=1.5)
    ax[0].set_ylabel('Rate autore (spike/s/canale)');ax[0].legend(loc='upper right')
    if b-a>20.01:
        edges=np.arange(a,b+.05,.1)
        occ=np.array([np.histogram(tr,edges)[0]>0 for tr in trains])
        ax[1].imshow(occ,origin='lower',aspect='auto',interpolation='nearest',extent=(a,b,-.5,len(trains)-.5),cmap='Greys')
        ax[1].set_ylabel('Occupazione canali / bin 100 ms')
    else:
        for ch,tr in enumerate(trains):
            i,j=np.searchsorted(tr,[a,b]);ax[1].vlines(tr[i:j],ch-.35,ch+.35,color='black',lw=.35)
        ax[1].set_ylabel('Canale (ordine SPK)')
    ax[1].set(xlim=(a,b),xlabel='Tempo (s)')
    fig.suptitle(title);fig.tight_layout()
    fig.savefig(str(path)+'.png',dpi=140);fig.savefig(str(path)+'.svg');plt.close(fig)

def analyze(prior,options,out):
    prior=Path(prior).resolve();out=Path(out).resolve()
    if out==prior or out in prior.parents or prior in out.parents:raise ValueError('Output not disjoint')
    out.mkdir(parents=True,exist_ok=True);write(out/'run_status.json',{'state':'running'})
    verify_prior(prior)
    backend=Backend(options);write(out/'method.json',backend.provenance)
    mapping=json.loads((prior/'SIGILLATO_aprire_dopo_annotazione/verification_mapping.json').read_text())
    annotations={w['window_id']:w for w in json.loads((ROOT/'ANNOTAZIONI.json').read_text())['windows']}
    rows=[];errors=[];rec_results=[];figures=out/'FIGURE';figures.mkdir(exist_ok=True)
    for rid in sorted({w['rid'] for w in mapping}):
        previous=prior/'SIGILLATO_aprire_dopo_annotazione/recordings'/rid
        try:
            info=json.loads((previous/'input.json').read_text());source=Path(info['folder'])
            if fingerprint(source)!=info['hashes']:raise ValueError('Changed SPK/meta inputs')
            meta=read_meta(source);trains,qc=read_spikes(source,meta)
            if qc['problems'] or meta['duration_consistent'] is False:raise ValueError('QC differs')
            print('AutoMIND 0.8',rid,source.name,flush=True)
            t,rate,official=backend.analyze(trains,meta['fs'],meta['duration_s'])
            dest=out/'recordings'/rid;dest.mkdir(parents=True)
            write(dest/'official_events.json',official);write(dest/'input.json',info)
            np.savez_compressed(dest/'official_rate.npz',t=t,rate=rate)
            v4=json.loads((previous/'v4_events.json').read_text());v41=json.loads((previous/'v41_events.json').read_text())
            groups={'AutoMIND 0.8':official,'v4':v4,'v4.1':v41}
            for w in [w for w in mapping if w['rid']==rid]:
                lo,hi=w['start_s'],w['end_s'];code=w['window_id']
                row=dict(window_id=code,manual=annotations[code],start_s=lo,end_s=hi,
                    counts={k:count(e,lo,hi) for k,e in groups.items()},
                    official_peaks=[e['peak_s'] for e in official if lo<=e['peak_s']<hi])
                rows.append(row)
                plot(figures/code,t,rate,trains,groups,lo,hi,code+' | stesse finestre job145153')
            plot(dest/'traccia_completa',t,rate,trains,groups,0,meta['duration_s'],rid+' | '+source.name)
            if fingerprint(source)!=info['hashes']:raise ValueError('Inputs changed during analysis')
            rec_results.append(dict(rid=rid,recording=source.name,duration_s=meta['duration_s'],
                official_events=len(official),v4_events=len(v4),v41_events=len(v41)))
        except Exception:errors.append(dict(rid=rid,traceback=traceback.format_exc()))
        write(out/'failures.json',errors);write(out/'counts.json',sorted(rows,key=lambda x:x['window_id']))
        write(out/'recording_results.json',rec_results)
    cards=['<h2>'+p.stem+'</h2><img loading="lazy" src="'+html.escape(p.name)+'" style="width:100%">' for p in sorted(figures.glob('N*.png'))]
    (figures/'APRI_QUI.html').write_text('<!doctype html><meta charset="utf-8"><h1>AutoMIND 0.8, v4, v4.1</h1><p>Marcatori su tre righe in alto. Verde AutoMIND, blu v4, rosso v4.1. Posizioni dei massimi misurate su segnali diversi.</p>'+''.join(cards),encoding='utf-8')
    lines=['# AutoMIND ufficiale 0.8 su i23252','',
        'Stessi input e finestre del job145153. Rilevazione sull’intera registrazione con parametri MK1 e rapporto richiesto 0.8; nessuna soglia locale ricalibrata sulle finestre annotate. Il massimo usato segue burst_max_window degli autori. Preprocessing originale con dt e dt_bin separati, smoothing autore, tutti i canali.','',
        '| Finestra | Manuale | AutoMIND: picchi / supporti | v4: picchi / supporti | v4.1: picchi / supporti |',
        '|---|---|---|---|---|']
    for r in sorted(rows,key=lambda x:x['window_id']):
        man=str(r['manual']['count'])+(' + 3 incerti' if r['manual']['uncertain_additional'] else '')
        cells=['%d / %d'%(r['counts'][k]['peaks'],r['counts'][k]['support']) for k in ['AutoMIND 0.8','v4','v4.1']]
        lines.append('| '+r['window_id']+' | '+man+' | '+' | '.join(cells)+' |')
    lines+=['','Picchi: massimo dentro [inizio,fine); supporti: intervallo che interseca la finestra. Le larghezze AutoMIND (rel_height originale) non sono quelle v4/v4.1, quindi supporti al bordo da ispezionare, non equiparati automaticamente. N07/N17 hanno eventi al bordo; N11 e N13 restano ambigui. Conteggi senza tempi manuali non dimostrano precisione/recall. Nessun training o inferenza. Nessuna nuova annotazione indotta dai marcatori.','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    state='complete' if len(rec_results)==6 and len(rows)==18 and not errors else 'partial_or_failed'
    write(out/'run_status.json',dict(state=state,recordings=len(rec_results),windows=len(rows),errors=len(errors)))
    return 0 if state=='complete' else 3

def archive(out):
    out=Path(out);target=out/ARCHIVE;temp=out/(ARCHIVE+'.tmp')
    with tarfile.open(temp,'w:gz') as tar:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p not in (target,temp) and not {'matplotlib_cache','__pycache__'}&set(p.relative_to(out).parts):tar.add(p,arcname=p.relative_to(out).as_posix(),recursive=False)
    temp.replace(target)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prior',required=True);ap.add_argument('--options',required=True);ap.add_argument('--out',required=True)
    a=ap.parse_args();rc=1
    try:rc=analyze(a.prior,a.options,a.out)
    except Exception:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True);write(out/'fatal_error.json',{'traceback':traceback.format_exc()});write(out/'run_status.json',{'state':'failed'})
    raise SystemExit(rc)
