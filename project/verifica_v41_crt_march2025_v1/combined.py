"""Frozen v4.1: existing Cr1395-CrtCrt control and additional March recordings."""
import argparse
import html
import json
from pathlib import Path
import traceback
import numpy as np
import check_cached
from core import write, digest
import run

ARCHIVE = 'report_v41_crt_march2025_da_condividere.tar.gz'

def gallery(folder):
    files = sorted(folder.glob('*.png'))
    cards = ['<h2>'+html.escape(p.stem)+'</h2><img loading="lazy" src="'+html.escape(p.name, quote=True)+'" style="width:100%">' for p in files]
    (folder/'APRI_QUI.html').write_text('<!doctype html><meta charset="utf-8"><title>Verifica v4.1</title><h1>Verifica v4.1</h1><p>March: annotare senza aprire SIGILLATO. Segnalare immagini gia viste, eventi incerti e tagliati.</p>'+'\n'.join(cards),encoding='utf-8')

def control_plots(out, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = out/'FIGURE_CONTROLLO'
    folder.mkdir(exist_ok=True)
    for i, row in enumerate(rows,1):
        p = out/'recordings'/row['recording']
        events = json.loads((p/'v41_events.json').read_text())
        with np.load(p/'v41_traces.npz',allow_pickle=False) as z:
            t,occ = z['t'],z['occ']
        fig,ax = plt.subplots(3,1,figsize=(15,8))
        for a,(lo,hi) in zip(ax,[(0,float(t[-1])+.05),(300,320),(1200,1220)]):
            mask = (t>=lo)&(t<=hi)
            a.plot(t[mask],occ[mask],lw=.8,color='black')
            for e in events:
                if lo<=e['peak_s']<=hi:
                    a.axvspan(e['start_s'],e['end_s'],alpha=.15,color='tab:blue')
                    a.axvline(e['peak_s'],color='tab:red',lw=.8)
            a.set(xlim=(lo,hi),ylabel='Canali attivi / 100 ms',xlabel='Tempo (s)')
        fig.suptitle(row['recording']+' | v4.1: '+str(row['new_events'])+' eventi')
        fig.tight_layout()
        fig.savefig(folder/('C%02d.png'%i),dpi=130)
        plt.close(fig)
    gallery(folder)

def analyze(cached,dev,roots,out):
    out = Path(out); out.mkdir(parents=True,exist_ok=True)
    write(out/'run_status.json',{'state':'running'})
    write(out/'method.json',{'detector':'v4.1 frozen','config':check_cached.d.CONFIG,
        'detector_sha256':digest(Path(__file__).parent/'detector_v41.py'),
        'crt_source':str(cached),'development_hash_source':str(dev),'march_roots':list(map(str,roots)),
        'note':'Crt: same 8 development recordings, cached occupancy. March: additional data; identity/conditions require Sara.'})
    results={}; failures=[]
    ctrl=out/'CONTROLLO_CRT';ctrl.mkdir(exist_ok=True)
    try:
        rows=check_cached.analyze(cached,ctrl)
        if len(rows)!=8: raise ValueError('Attese esattamente 8 registrazioni Crt-Crt')
        results['crt_recordings']=len(rows)
        control_plots(ctrl,rows)
    except Exception:
        failures.append({'phase':'crt','traceback':traceback.format_exc()})
    march=out/'MARCH2025';march.mkdir(exist_ok=True)
    try:
        rc=run.analyze(list(map(Path,roots)),Path(dev),march)
        gallery(march/run.BLIND_DIR)
        results['march']=json.loads((march/'run_status.json').read_text())
        if rc: failures.append({'phase':'march','exit_code':rc})
    except Exception:
        failures.append({'phase':'march','traceback':traceback.format_exc()})
    write(out/'failures.json',failures)
    write(out/'run_status.json',{'state':'complete' if not failures else 'partial_or_failed',**results})
    (out/'LEGGIMI.md').write_text('# Crt-Crt + March2025, rilevatore v4.1 congelato\n\n'
        'CONTROLLO_CRT/FIGURE_CONTROLLO/APRI_QUI.html: otto registrazioni Cr1395 gia usate; controllo di regressione, non validazione indipendente. Occupancy, non raster raw.\n\n'
        'MARCH2025/DA_ANNOTARE_MARCH2025/APRI_QUI.html: rate, raster spike e canali attivi. Compilare RISPOSTE_MARCH2025.csv (numero, tempi, incerti, bordi). Non aprire SIGILLATO prima. Segnalare pannelli gia visti.\n\n'
        'Il campione March e scelto senza usare i risultati del rilevatore. Duplicati degli otto dati di sviluppo esclusi tramite hash SPK. I nomi non certificano condizioni o organoidi indipendenti.\n\n'
        'Altri organoidi Crt-Crt non inclusi: dati non disponibili. Nessun training, posterior o simulazione.\n',encoding='utf-8')
    return 3 if failures else 0

def archive(out):
    import tarfile
    out=Path(out);target=out/ARCHIVE;temp=out/(ARCHIVE+'.tmp')
    with tarfile.open(temp,'w:gz') as tar:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p not in (target,temp) and not {'estratti','matplotlib_cache','__pycache__'} & set(p.relative_to(out).parts):
                tar.add(p,arcname=p.relative_to(out).as_posix(),recursive=False)
    temp.replace(target)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--cached',required=True);ap.add_argument('--dev-source',required=True);ap.add_argument('--out',required=True);ap.add_argument('roots',nargs='+')
    a=ap.parse_args();raise SystemExit(analyze(Path(a.cached),Path(a.dev_source),a.roots,Path(a.out)))
