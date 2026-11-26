"""A common panel description drives vector SVG and HPC PNG rendering."""
import html
from pathlib import Path
import numpy as np

WIDTH, HEIGHT = 1680, 960
BOXES = [(100, 150, 690, 245), (925, 150, 690, 245),
         (100, 505, 690, 275), (925, 505, 690, 275)]


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k], dtype=float) for k in z.files}


def selected_rows(n, maximum=200):
    return np.unique(np.linspace(0, n - 1, min(n, maximum), dtype=int)) if n else np.array([], int)


def minmax(t, y, maximum=2400):
    """Display-only reduction retaining extrema in chronological order, not averaging."""
    t, y = np.asarray(t), np.asarray(y)
    if len(t) <= maximum:
        return t, y
    chunks = np.array_split(np.arange(len(t)), max(1, maximum // 2))
    indices = sorted({0, len(t) - 1} | {int(c[k]) for c in chunks
                     for k in (np.argmin(y[c]), np.argmax(y[c]))})
    return t[indices], y[indices]


def first_anchor(trace, after=60., duration=200.1):
    anchors = np.asarray(trace.get('burst_times', []), float)
    valid = anchors[(anchors >= after) & (anchors >= 1.) & (anchors + 1.5 <= duration)]
    return float(valid[0]) if len(valid) else None


def windows(mode, real, simulated, duration):
    if mode == 'intera':
        return [(0., duration, 0.), (0., duration, 0.)]
    if mode == 'dettaglio':
        return [(60., 80., 60.), (60., 80., 60.)]
    if mode == 'burst':
        result = []
        for trace in (simulated, real):
            anchor = first_anchor(trace, duration=duration)
            result.append(None if anchor is None else (anchor - 1., anchor + 1.5, anchor))
        return result
    raise ValueError('Unknown fixed view: ' + mode)


def build_panels(real, simulated, real_spikes, sim_spikes, mode, duration=200.1, shared=True, max_rows=200):
    ws = windows(mode, real, simulated, duration)
    raster, rates = [], []
    for side, (trace, spikes) in enumerate(((simulated, sim_spikes), (real, real_spikes))):
        window = ws[side]
        n = len(spikes)
        indices = selected_rows(n, max_rows)
        if window is None:
            xlim = (-1., 1.5)
            rate_t, rate_y = np.array([]), np.array([])
            lines = []
        else:
            lo, hi, origin = window
            xlim = (lo - origin, hi - origin)
            mask = (trace['t'] >= lo) & (trace['t'] <= hi)
            rate_t, rate_y = minmax(trace['t'][mask] - origin, trace['rate'][mask])
            lines = []
            for i in indices:
                values = np.asarray(spikes[i], float)
                values = values[(values >= lo) & (values < hi)] - origin
                if len(values):
                    lines.append((int(i), values))
        raster.append({'kind': 'raster', 'xlim': xlim, 'ylim': (-1., max(n, 1)), 'lines': lines,
                       'displayed_rows': len(indices), 'total_rows': n, 'available': window is not None,
                       'ylabel': 'Neurone eccitatorio' if side == 0 else 'Canale registrato',
                       'time_origin_s': None if window is None else window[2]})
        rates.append({'kind': 'rate', 'xlim': xlim, 't': rate_t, 'y': rate_y,
                      'peaks': np.array([]) if window is None else np.asarray([
                          a-window[2] for a in trace.get('burst_times', []) if window[0] <= a < window[1]]),
                      'peak_y': np.array([]) if window is None else np.asarray([
                          trace['rate'][min(len(trace['t'])-1, int(np.searchsorted(trace['t'],a)))]
                          for a in trace.get('burst_times', []) if window[0] <= a < window[1]]),
                      'available': window is not None,
                      'ylabel': 'Spike/s per neurone registrato' if side == 0 else 'Spike/s per canale',
                      'time_origin_s': None if window is None else window[2]})
    def limits(values):
        merged = np.concatenate([a for a in values if len(a)]) if any(len(a) for a in values) else np.array([0., 1.])
        low, high = min(0., float(np.min(merged))), max(1e-6, float(np.max(merged)))
        pad = max((high - low) * .06, 1e-8)
        # Tiny negative FFT roundoff does not require a negative axis range.
        # Arrays and statistics remain untouched.
        if abs(low) < 1e-10 * max(1., high):
            low = 0.
        return low * 1.06, high + pad
    common = limits([r['y'] for r in rates])
    for rate in rates:
        rate['ylim'] = common if shared else limits([rate['y']])
    return [raster[0], raster[1], rates[0], rates[1]]


def title_lines(meta, mode, shared):
    labels = {'official':'UFFICIALE INVARIATO, ANALISI ORIGINALE',
              'official_v42':'PESI UFFICIALI INVARIATI + V4.2 (ESPERIMENTALE)',
              'official_v43':'PESI UFFICIALI INVARIATI + V4.3 (ESPERIMENTALE)',
              'fresh_v42':'V4.2, RETE ADDESTRATA DA ZERO',
              'finetuned_v42':'V4.2, FINE TUNING DELLA RETE UFFICIALE',
              'finetuned_v43':'V4.3 COMPLETA, FINE TUNING DELLA RETE UFFICIALE',
              'originale': 'AUTOMIND CLASSICO', 'v42': 'AUTOMIND + INGRESSO V4.2',
              'nsf4': 'ORIGINALE: NUOVO POSTERIOR, 4 STATISTICHE',
              'nsf5': 'ORIGINALE: NUOVO POSTERIOR, 4 + ALTEZZA',
              'v42_4': 'V4.2: NUOVO POSTERIOR, 4 STATISTICHE',
              'v42_5': 'V4.2: NUOVO POSTERIOR, 4 + ALTEZZA'}
    view = {'intera': 'finestra completa', 'dettaglio': 'finestra fissa60-80s',
            'burst': 'primo evento completo dopo60s; ogni traccia allineata al proprio picco'}[mode]
    return [meta['label'] + ' | ' + labels[meta['arm']] + ' | ' + view,
            'Rango fit %02d | candidato %02d/20 (ordine di densita) | seme %s | distanza4D %.4g' %
            (meta['rank'], meta['candidate'], meta['random_seed'], meta['score']),
            ('Stessa scala numerica del rate' if shared else 'SCALE PROPRIE: confrontare i numeri sugli assi') +
            ' | Nessuna riscalatura di ampiezza o deformazione del tempo']


def svg(path, panels, meta, mode, shared=True):
    def esc(value):
        return html.escape(str(value))
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1680" height="960" viewBox="0 0 1680 960">',
           '<rect width="1680" height="960" fill="white"/>',
           '<g font-family="Arial, sans-serif" fill="#151515">']
    for i, text in enumerate(title_lines(meta, mode, shared)):
        out.append('<text x="840" y="%d" text-anchor="middle" font-size="%d">%s</text>' %
                   (32 + i * 28, 23 if i == 0 else 18, esc(text)))
    for i, (p, box) in enumerate(zip(panels, BOXES)):
        x, y, w, h = box
        xmin, xmax = p['xlim']; ymin, ymax = p['ylim']
        X = lambda a: x + (np.asarray(a) - xmin) / (xmax - xmin) * w
        Y = lambda a: y + h - (np.asarray(a) - ymin) / (ymax - ymin) * h
        out.append('<defs><clipPath id="c%d"><rect x="%s" y="%s" width="%s" height="%s"/></clipPath></defs>' % (i,x,y,w,h))
        out.append('<rect x="%s" y="%s" width="%s" height="%s" fill="white" stroke="#333"/>' % box)
        for tick in np.linspace(xmin, xmax, 5):
            pos = float(X(tick))
            out.append('<text x="%.2f" y="%s" text-anchor="middle" font-size="17">%.3g</text>' % (pos,y+h+26,tick))
        for tick in np.linspace(ymin, ymax, 5):
            pos = float(Y(tick))
            out.append('<text x="%s" y="%.2f" text-anchor="end" font-size="17">%.3g</text>' % (x-12,pos+5,tick))
        out.append('<text transform="translate(%s %s) rotate(-90)" text-anchor="middle" font-size="18">%s</text>' % (x-67,y+h/2,esc(p['ylabel'])))
        if i >= 2:
            xlabel = 'Tempo dal proprio picco (s)' if mode == 'burst' else 'Tempo nella finestra reale/simulata (s)'
            if mode == 'dettaglio': xlabel += ' - origine60s'
            out.append('<text x="%s" y="%s" text-anchor="middle" font-size="18">%s</text>' % (x+w/2,y+h+58,esc(xlabel)))
        else:
            label = ('SIMULATO' if i == 0 else 'REALE') + ' | raster %d/%d serie' % (p['displayed_rows'],p['total_rows'])
            out.append('<text x="%s" y="%s" font-size="20" font-weight="bold">%s</text>' % (x,y-15,esc(label)))
        if not p['available']:
            out.append('<text x="%s" y="%s" font-size="18" text-anchor="middle">Nessun evento completo dopo60s</text>' % (x+w/2,y+h/2))
        elif p['kind'] == 'rate':
            points = ' '.join(('M' if j == 0 else 'L') + '%.2f,%.2f' % (float(a),float(b)) for j,(a,b) in enumerate(zip(X(p['t']),Y(p['y']))))
            out.append('<path d="%s" fill="none" stroke="black" stroke-width="1.2" clip-path="url(#c%d)"/>' % (points,i))
        else:
            commands = []
            for row, values in p['lines']:
                for a in X(values):
                    commands.append('M%.2f,%.2f v%.2f' % (float(a),float(Y(row+.4)),float(Y(row-.4)-Y(row+.4))))
            out.append('<path d="%s" fill="none" stroke="black" stroke-width="0.65" clip-path="url(#c%d)"/>' % (' '.join(commands),i))
    foot = ['Rate di popolazione, non voltaggi. Canale MEA e neurone non sono unita fisicamente equivalenti.',
            'Rate calcolato su tutte le serie; solo il raster e sottocampionato. Ampiezza e forma non entrano nel ranking.',
            'Finestra reale originale: %.1f - %.1f s. Rango interno al proprio ingresso; non e una percentuale di accuratezza.' %
            (meta['real_start_s'], meta['real_start_s']+meta['duration_s'])]
    for i,text in enumerate(foot):
        out.append('<text x="840" y="%d" text-anchor="middle" font-size="17">%s</text>' % (866+i*28,esc(text)))
    out.append('</g></svg>')
    Path(path).write_text('\n'.join(out)+'\n', encoding='utf-8')


def png(path, panels, meta, mode, shared=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16.8,9.6), dpi=150)
    try:
        for i,text in enumerate(title_lines(meta, mode, shared)):
            fig.text(.5,1-(32+i*28)/HEIGHT,text,ha='center',va='center',fontsize=13 if i==0 else 10)
        for i,(p,box) in enumerate(zip(panels,BOXES)):
            x,y,w,h=box
            ax=fig.add_axes([x/WIDTH,1-(y+h)/HEIGHT,w/WIDTH,h/HEIGHT])
            ax.set_xlim(*p['xlim']);ax.set_ylim(*p['ylim'])
            ax.set_ylabel(p['ylabel'],fontsize=10)
            ax.tick_params(labelsize=9)
            if i<2:
                ax.set_title(('SIMULATO' if i==0 else 'REALE')+' | raster %d/%d serie' %
                             (p['displayed_rows'],p['total_rows']),loc='left',fontsize=12)
            else:
                ax.set_xlabel('Tempo dal proprio picco (s)' if mode=='burst' else
                              ('Tempo nella finestra (s)' if mode=='intera' else 'Tempo da60s (s)'),fontsize=10)
            if not p['available']:
                ax.text(.5,.5,'Nessun evento completo dopo60s',transform=ax.transAxes,ha='center')
            elif p['kind']=='rate':
                ax.plot(p['t'],p['y'],color='black',lw=.65)
                if len(p.get('peaks', [])):
                    ax.scatter(p['peaks'], p['peak_y'], s=9, color='#c45a12', zorder=4)
                if mode == 'intera':
                    ax.axvspan(0,20,color='#748395',alpha=.13)
            else:
                for row,values in p['lines']:
                    ax.vlines(values,row-.4,row+.4,color='black',lw=.3,rasterized=True)
        footer=['Rate di popolazione, non voltaggi. Canale MEA e neurone non sono unita fisicamente equivalenti.',
                'Rate su tutte le serie; raster sottocampionato. Ampiezza e morfologia non incluse nel ranking.',
                'Finestra reale %.1f-%.1fs; rango interno al proprio ingresso.' %
                (meta['real_start_s'],meta['real_start_s']+meta['duration_s'])]
        for i,text in enumerate(footer):
            fig.text(.5,1-(866+i*28)/HEIGHT,text,ha='center',va='center',fontsize=10)
        fig.savefig(path,dpi=150,facecolor='white')
    finally:
        plt.close(fig)


def smoke(output):
    """Runs in the actual HPC scientific environment before any simulations."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    t=np.arange(0,200.1,.01)
    trace={'t':t,'rate':np.exp(-((t-65)/.3)**2),'burst_times':np.array([65.])}
    panels=build_panels(trace,trace,[np.array([65.]),np.array([])],
                        [np.array([65.]),np.array([])],'burst')
    meta={'label':'CONTROLLO TECNICO - dati artificiali, non risultati','arm':'originale','rank':1,
          'candidate':1,'random_seed':1,'score':0.,'real_start_s':0.,'duration_s':200.1}
    svg(output/'smoke.svg',panels,meta,'burst')
    png(output/'smoke.png',panels,meta,'burst')
    if (output/'smoke.png').stat().st_size < 1000:
        raise ValueError('PNG rendering check failed')
