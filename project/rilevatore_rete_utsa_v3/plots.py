"""Pannelli PNG (130 dpi) e SVG. Matplotlib solo sull'HPC; errori espliciti."""
import numpy as np

TRACKS = [('annotazione', 'black'), ('v3 ibrido', 'darkorange'), ('regime burst', 'moccasin'),
          ('v2 accettati', 'green'), ('v2 respinti', 'lightgray'),
          ('v1', 'purple'), ('global_official', 'blue'), ('local_official', 'navy'),
          ('global_r05', 'teal'), ('local_r05', 'darkcyan')]


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _raster(ax, trains, a, b, engaged=None, dt=0.1):
    for ch, train in enumerate(trains):
        lo, hi = np.searchsorted(train, [a, b])
        x = np.asarray(train[lo:hi])
        if engaged is None or not len(x):
            ax.vlines(x, ch - .35, ch + .35, color='black', lw=.45)
            continue
        idx = np.minimum((x / dt).astype(int), engaged.shape[1] - 1)
        hot = engaged[ch, idx]
        ax.vlines(x[~hot], ch - .35, ch + .35, color='0.55', lw=.45)
        ax.vlines(x[hot], ch - .35, ch + .35, color='crimson', lw=.6)
    ax.set_ylabel('Canale (ordine SPK)')
    ax.set_ylim(-1, len(trains))


def blind_panel(path, t, rate, trains, occ_t, occ, a, b, title):
    """Come i pannelli W di v1: nessuna uscita dei rilevatori, nessuna soglia."""
    plt = _plt()
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True,
                             gridspec_kw={'height_ratios': [2, 3, 1.5]})
    ix = (t >= a) & (t < b)
    axes[0].plot(t[ix], rate[ix], color='black', lw=.65)
    axes[0].set_ylabel('Rate AutoMIND\nscala locale')
    _raster(axes[1], trains, a, b)
    m = (occ_t >= a) & (occ_t < b)
    axes[2].step(occ_t[m], occ[m], where='mid', color='black')
    axes[2].set_ylabel('Canali attivi\nin bin di 100 ms')
    axes[2].set_xlabel('Tempo assoluto (s)')
    axes[2].set_xlim(a, b)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(str(path) + '.png', dpi=130)
    fig.savefig(str(path) + '.svg')
    plt.close(fig)


def dev_panel(path, t, rate, trains, hy, v1, controls, window, title):
    plt = _plt()
    v2, sens = hy['strict'], hy['sensitive']
    a, b = window['start_s'], window['end_s']
    fig, axes = plt.subplots(5, 1, figsize=(14, 12.5), sharex=True,
                             gridspec_kw={'height_ratios': [1.6, 3, 1.6, 1.4, 2]})
    ix = (t >= a) & (t < b)
    axes[0].plot(t[ix], rate[ix], color='black', lw=.65)
    axes[0].set_ylabel('Rate AutoMIND\nscala locale')
    _raster(axes[1], trains, a, b, v2['engaged'], v2['config']['bin_s'])
    axes[1].set_title('rosso: spike in bin elevati rispetto al fondo del canale', fontsize=8, loc='left')
    m = (v2['t'] >= a) & (v2['t'] < b)
    axes[2].step(v2['t'][m], v2['E'][m], where='mid', color='black', label='canali elevati E')
    axes[2].plot(v2['t'][m], v2['threshold'][m], color='red', label='soglia nulla q0.95')
    axes[2].plot(v2['t'][m], v2['null_median'][m], color='orange', label='mediana nulla')
    axes[2].step(sens['t'][m], sens['R'][m], where='mid', color='darkorange', lw=.8,
                 label='reclutati entro 300 ms')
    axes[2].plot(sens['t'][m], sens['threshold'][m], color='darkorange', ls='--', lw=.8,
                 label='soglia nulla 300 ms')
    axes[2].set_ylabel('canali\nelevati')
    axes[2].legend(loc='upper right', fontsize=7)
    m1 = (v1['t'] >= a) & (v1['t'] < b)
    axes[3].step(v1['t'][m1], v1['occupancy'][m1], where='mid', color='black', label='occupazione')
    axes[3].plot(v1['t'][m1], v1['onset'][m1], color='red', label='inizio v1')
    axes[3].plot(v1['t'][m1], v1['offset'][m1], color='orange', label='prosecuzione v1')
    axes[3].set_ylabel('v1: canali\nattivi')
    axes[3].legend(loc='upper right', fontsize=7)
    ax = axes[4]
    for y, (name, color) in enumerate(TRACKS):
        ax.axhline(y, color='0.9', lw=.5)
        if name == 'annotazione':
            for e in window.get('events', []):
                if e.get('peak_s') is not None:
                    ax.plot([e['peak_s']], [y], marker='v', color=color, ms=7)
                elif e.get('visible_interval_s'):
                    lo, hi = e['visible_interval_s']
                    ax.plot([lo, hi], [y, y], color=color, lw=3, alpha=.4)
            for lo, hi in window.get('uncertain_regions', []):
                ax.axvspan(lo, hi, ymin=0, ymax=1. / len(TRACKS), color='gold', alpha=.4)
        elif name == 'regime burst':
            grid = np.arange(np.floor(a), np.ceil(b), .1)
            on = hy['regime'](grid)
            for x, flag in zip(grid, on):
                if flag:
                    ax.plot([x, x + .1], [y, y], color=color, lw=6, solid_capstyle='butt')
        elif name in ('v3 ibrido', 'v2 accettati', 'v2 respinti', 'v1'):
            src = {'v3 ibrido': hy['events'], 'v2 accettati': v2['events'], 'v2 respinti': v2['rejected'],
                   'v1': v1['events']}[name]
            for e in src:
                if e['start_s'] < b and e['end_s'] > a:
                    ax.plot([max(a, e['start_s']), min(b, e['end_s'])], [y, y], color=color, lw=6,
                            solid_capstyle='butt')
                    ax.plot([e['peak_s']], [y], marker='|', color='black', ms=10)
        else:
            peaks = [float(e['peak_s']) for e in controls if e['method'] == name and a <= float(e['peak_s']) < b]
            ax.plot(peaks, [y] * len(peaks), linestyle='none', marker='|', color=color, ms=12, mew=2)
    ax.set_yticks(range(len(TRACKS)))
    ax.set_yticklabels([n for n, _ in TRACKS], fontsize=8)
    ax.set_ylim(len(TRACKS) - .5, -.5)
    ax.set_xlabel('Tempo assoluto (s)')
    ax.set_xlim(a, b)
    fig.suptitle(title + ' | sviluppo, annotazioni non cieche', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(str(path) + '.png', dpi=130)
    fig.savefig(str(path) + '.svg')
    plt.close(fig)


def recording_summary(path, hy, v1, controls, duration, title):
    plt = _plt()
    v2 = hy['strict']
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    real = np.array([e['excess_area'] for e in v2['events'] + v2['rejected']])
    null = np.asarray(v2['null_areas'])
    pos = np.r_[real[real > 0], null[null > 0]]
    bins = np.logspace(np.log10(pos.min()), np.log10(pos.max()) + 1e-9, 40) if len(pos) else 10
    n_sur = v2['config']['surrogates']
    if len(null):
        axes[0].hist(null[null > 0], bins=bins, weights=np.full((null > 0).sum(), 1. / n_sur),
                     histtype='step', color='gray', label='surrogate (media per surrogata)')
    if len(real):
        axes[0].hist(real[real > 0], bins=bins, histtype='step', color='black', lw=1.5, label='osservati')
    if v2['summary']['area_threshold'] > 0:
        axes[0].axvline(v2['summary']['area_threshold'], color='red', label='soglia area (0.1 falsi/min)')
    axes[0].set_xscale('log')
    axes[0].set_xlabel('Area in eccesso dell\'episodio (canali x s)')
    axes[0].set_ylabel('Episodi')
    axes[0].legend(fontsize=8)
    edges = np.arange(0, duration + 60, 60)
    for label, peaks, color in [('v3 ibrido', [e['peak_s'] for e in hy['events']], 'darkorange'),
                                ('v2', [e['peak_s'] for e in v2['events']], 'green'),
                                ('v1', [e['peak_s'] for e in v1['events']], 'purple'),
                                ('global_official', [float(e['peak_s']) for e in controls if e['method'] == 'global_official'], 'blue')]:
        h, _ = np.histogram(peaks, edges)
        axes[1].step(edges[:-1] / 60., h, where='post', color=color, label=label)
    axes[1].set_xlabel('Minuto di registrazione')
    axes[1].set_ylabel('Eventi per minuto')
    axes[1].legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(str(path) + '.png', dpi=130)
    fig.savefig(str(path) + '.svg')
    plt.close(fig)
