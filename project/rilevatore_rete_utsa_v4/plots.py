"""Pannelli PNG (130 dpi) e SVG. Matplotlib solo sull'HPC; errori espliciti."""
import numpy as np

TRACKS = [('annotazione', 'black'), ('v4', 'crimson'), ('v4_union_v2', 'salmon'), ('v3', 'darkorange'),
          ('v2', 'green'), ('v1', 'purple'), ('global_official', 'blue'), ('local_official', 'navy'),
          ('global_r05', 'teal'), ('local_r05', 'darkcyan')]
INTERVAL_METHODS = ('v4', 'v4_union_v2', 'v3', 'v2', 'v1')


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _raster(ax, trains, a, b):
    for ch, train in enumerate(trains):
        lo, hi = np.searchsorted(train, [a, b])
        ax.vlines(train[lo:hi], ch - .35, ch + .35, color='black', lw=.45)
    ax.set_ylabel('Canale (ordine SPK)')
    ax.set_ylim(-1, len(trains))


def blind_panel(path, t, rate, trains, occ_t, occ, a, b, title):
    """Come i pannelli W/V/T: nessuna uscita dei rilevatori, nessuna soglia."""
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


def dev_panel(path, t, rate, trains, v4, by_method, controls, window, title):
    plt = _plt()
    a, b = window['start_s'], window['end_s']
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True,
                             gridspec_kw={'height_ratios': [1.5, 3, 2, 2.4]})
    ix = (t >= a) & (t < b)
    axes[0].plot(t[ix], rate[ix], color='black', lw=.65)
    axes[0].set_ylabel('Rate AutoMIND\nscala locale')
    _raster(axes[1], trains, a, b)
    m = (v4['t'] >= a) & (v4['t'] < b)
    ax = axes[2]
    ax.step(v4['t'][m], v4['occ'][m], where='mid', color='0.6', lw=.7, label='canali attivi')
    zt = v4['z'][m] + np.median(v4['occ'][m])
    ax.plot(v4['t'][m], zt, color='crimson', lw=1.4, label='inviluppo (0.3 s, senza fondo lento)')
    thr = v4['summary']['P_threshold'] * v4['noise'][m]
    ax.fill_between(v4['t'][m], np.median(v4['occ'][m]), np.median(v4['occ'][m]) + thr, color='crimson', alpha=.12,
                    label='prominenza richiesta (P* x rumore)')
    for e in v4['events']:
        if a <= e['peak_s'] < b:
            ax.axvline(e['peak_s'], color='crimson', lw=.6, ls=':')
    ax.set_ylabel('v4: canali attivi\ne inviluppo')
    ax.legend(loc='upper right', fontsize=7)
    ax = axes[3]
    for y, (name, color) in enumerate(TRACKS):
        ax.axhline(y, color='0.9', lw=.5)
        if name == 'annotazione':
            for e in window.get('events', []):
                if e.get('peak_s') is not None:
                    ax.plot([e['peak_s']], [y], marker='v', color=color, ms=7)
            for lo, hi in window.get('uncertain_regions', []):
                ax.axvspan(lo, hi, ymin=1 - 1. / len(TRACKS), ymax=1, color='gold', alpha=.4)
        elif name in INTERVAL_METHODS:
            for e in by_method[name]:
                if e['start_s'] < b and e['end_s'] > a:
                    ax.plot([max(a, e['start_s']), min(b, max(e['end_s'], e['start_s'] + .1))], [y, y], color=color,
                            lw=6, solid_capstyle='butt')
                    ax.plot([e['peak_s']], [y], marker='|', color='black', ms=10)
        else:
            peaks = [float(e['peak_s']) for e in controls if e['method'] == name and a <= float(e['peak_s']) < b]
            ax.plot(peaks, [y] * len(peaks), linestyle='none', marker='|', color=color, ms=12, mew=2)
    ax.set_yticks(range(len(TRACKS)))
    ax.set_yticklabels([n for n, _ in TRACKS], fontsize=8)
    ax.set_ylim(len(TRACKS) - .5, -.5)
    ax.set_xlabel('Tempo assoluto (s)')
    ax.set_xlim(a, b)
    fig.suptitle(title + ' | sviluppo, annotazioni non cieche per v4', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(str(path) + '.png', dpi=130)
    fig.savefig(str(path) + '.svg')
    plt.close(fig)


def recording_summary(path, v4, by_method, controls, duration, title):
    plt = _plt()
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    null = np.asarray(v4['null_P'])
    real = np.array([e['P'] for e in v4['events'] + v4['rejected']])
    hi = max([1.] + list(null) + list(real))
    bins = np.linspace(0, hi, 50)
    n_sur = v4['config']['surrogates']
    if len(null):
        axes[0].hist(null, bins=bins, weights=np.full(len(null), 1. / n_sur), histtype='step', color='gray',
                     label='surrogate (media per surrogata)')
    if len(real):
        axes[0].hist(real, bins=bins, histtype='step', color='black', lw=1.5, label='osservati (P > 1)')
    axes[0].axvline(v4['summary']['P_threshold'], color='crimson', label='soglia P* (0.1 falsi/min)')
    axes[0].set_yscale('log')
    axes[0].set_xlabel('Prominenza normalizzata P')
    axes[0].set_ylabel('Picchi')
    axes[0].legend(fontsize=8)
    edges = np.arange(0, duration + 60, 60)
    series = [(m, [e['peak_s'] for e in by_method[m]], c) for m, c in
              [('v4', 'crimson'), ('v3', 'darkorange'), ('v2', 'green'), ('v1', 'purple')]]
    series.append(('global_official', [float(e['peak_s']) for e in controls if e['method'] == 'global_official'], 'blue'))
    for label, peaks, color in series:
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
