"""Read-only inventory + frozen v4/v4.1 comparison, independent blind windows."""
import argparse, json, traceback, tarfile, html
from pathlib import Path
import numpy as np
import detector_v4, detector_v41, detector_v2, inventario, run
from core import write,digest
from spiq_io import read_meta,read_spikes

ROOT=Path(__file__).resolve().parent
ARCHIVE='report_i23252_v4_v41_da_condividere.tar.gz'
SEED=20261014

def load_record(path):
    meta=read_meta(path);trains,qc=read_spikes(path,meta)
    if meta['duration_consistent'] is False or qc['problems']:
        raise ValueError('Metadata/QC: '+str(qc))
    if meta['duration_s']<120:raise ValueError('Durata inferiore a 120 s')
    if qc['n_spikes']==0:raise ValueError('Nessuno spike')
    return meta,trains,qc

def gallery(folder):
    items=['<h2>'+html.escape(p.stem)+'</h2><img loading="lazy" src="'+html.escape(p.name)+'" style="width:100%">' for p in sorted(folder.glob('*.png'))]
    (folder/'APRI_QUI.html').write_text('<!doctype html><meta charset="utf-8"><title>i23252 - annotazione</title><h1>Finestre da annotare</h1><p>Indicare burst di rete, tempi, incerti e bordi. Un picco su un solo canale non basta. Non aprire SIGILLATO prima di annotare.</p>'+''.join(items),encoding='utf-8')

def analyze(source,out,render=True):
    source=Path(source).resolve();out=Path(out).resolve()
    if out==source or source in out.parents or out in source.parents:raise ValueError('Output non disgiunto dalla sorgente')
    out.mkdir(parents=True,exist_ok=True)
    write(out/'run_status.json',{'state':'running'})
    known={r['content_id'] for r in json.loads((ROOT/'KNOWN_CONTENTS.json').read_text())}
    found=inventario.walk([source],out)
    records=inventario.classify(sorted(found['spiq'],key=lambda r:r['path']),{})
    for r in records:
        if r.get('content_id') in known:r.update(status='escluso',reason='contenuto gia presente in inventari precedenti')
    write(out/'inventario.json',records)
    eligible=[r for r in records if r['status']=='candidato']
    if len(records)>6:raise ValueError('Attese al massimo le sei registrazioni inventariate; trovate '+str(len(records)))
    blind=out/'DA_ANNOTARE';blind.mkdir()
    sealed=out/'SIGILLATO_aprire_dopo_annotazione';sealed.mkdir()
    rng=np.random.default_rng(SEED)
    codes=list(rng.permutation(np.arange(1,len(eligible)*3+1)))
    mapping=[];errors=[];results=[];nextcode=0
    for k,r in enumerate(eligible,1):
        p=Path(r['path']);rid='R%02d'%k;dest=sealed/'recordings'/rid;dest.mkdir(parents=True)
        try:
            before=inventario.fingerprint(p)
            meta,trains,qc=load_record(p)
            r.update(duration_s=meta['duration_s'],fs=meta['fs'],nchans_meta=meta['nchans'],
                active_channels=sum(bool(len(t)) for t in trains),spikes=qc['n_spikes'],mea=meta.get('mea'))
            write(dest/'input.json',{'folder':str(p),'hashes':before,'meta':meta,'qc':qc})
            windows=run.choose_windows(meta['duration_s'],rng,count=3)
            if len(windows)!=3:raise ValueError('Impossibile scegliere tre finestre separate')
            for lo,hi in windows:
                code='N%02d'%codes[nextcode];nextcode+=1
                mapping.append(dict(window_id=code,rid=rid,path=str(p),start_s=lo,end_s=hi))
                if render:
                    t,rate=run.population_rate(trains,lo,hi,len(trains))
                    import plots
                    plots.blind_panel(blind/code,t,rate,trains,lo,hi,code+' | annotare senza marcatori')
            counts=detector_v2.bin_counts(trains,meta['duration_s'],.1)
            row=dict(rid=rid,path=str(p))
            for label,detector in [('v4',detector_v4),('v41',detector_v41)]:
                print('Analisi',rid,label,p.name,flush=True)
                res=detector.detect_counts(counts,meta['duration_s'])
                write(dest/(label+'_events.json'),res['events']);write(dest/(label+'_summary.json'),res['summary'])
                if label=='v41':write(dest/'v41_rejected.json',res['rejected'])
                np.savez_compressed(dest/(label+'_traces.npz'),t=res['t'],occ=res['occ'],z=res['z'],noise=res['noise'])
                row[label]=res['summary']
            if before!=inventario.fingerprint(p):raise ValueError('Sorgente cambiata durante analisi')
            r.update(status='elaborato',reason='')
            results.append(row)
        except Exception:
            r.update(status='errore',reason='QC, rendering o rilevazione: vedere failures.json')
            errors.append(dict(rid=rid,path=str(p),traceback=traceback.format_exc()))
        write(out/'inventario.json',records);write(sealed/'results.json',results);write(out/'failures.json',errors)
    write(sealed/'verification_mapping.json',mapping)
    run.csvwrite(blind/'RISPOSTE.csv',[dict(window_id=w['window_id']) for w in sorted(mapping,key=lambda x:x['window_id'])],
        ['window_id','network_burst_count','approximate_peaks_s','uncertain','notes'])
    gallery(blind)
    write(out/'method.json',dict(seed=SEED,window_s=20,windows_per_recording=3,selection='random without detector output',
        configs={'v4':detector_v4.CONFIG,'v41':detector_v41.CONFIG},source=str(source)))
    state='complete' if len(records)==6 and len(results)==len(eligible)==6 and not errors and len(mapping)==18 else 'partial_or_failed'
    write(out/'run_status.json',dict(state=state,found=len(records),processed=len(results),windows=len(mapping),errors=len(errors)))
    (out/'REPORT.md').write_text('# Prova i23252: inventario e figure\n\n'
        +f'Registrazioni trovate: {len(records)}; elaborate: {len(results)}; finestre: {len(mapping)}; errori: {len(errors)}. Stato: {state}.\n\n'
        +'Aprire DA_ANNOTARE/APRI_QUI.html e annotare N01-N18 prima di SIGILLATO. Risultati di entrambi i rilevatori sulle stesse tracce, versioni congelate.\n\n'
        +'Nomi baseline/DIV non certificano identita o indipendenza biologica. Nessun confronto farmacologico. Nessun training, posterior, spike sorting o nuova simulazione. Eventi incerti restano separati.\n',encoding='utf-8')
    return 0 if state=='complete' else 3

def archive(out):
    out=Path(out);target=out/ARCHIVE;temp=out/(ARCHIVE+'.tmp')
    with tarfile.open(temp,'w:gz') as t:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p not in (target,temp) and not {'matplotlib_cache','__pycache__'}&set(p.relative_to(out).parts):
                t.add(p,arcname=p.relative_to(out).as_posix(),recursive=False)
    temp.replace(target)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args();rc=1
    try:rc=analyze(args.source,args.out)
    except Exception:
        out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
        write(out/'fatal_error.json',{'traceback':traceback.format_exc()});write(out/'run_status.json',{'state':'failed'})
    raise SystemExit(rc)
