"""Pannelli ciechi PNG (130 dpi) e SVG, come W/V/T/U: nessuna uscita dei rilevatori."""
import numpy as np


def blind_panel(path, t, rate, trains, a, b, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True, gridspec_kw={'height_ratios': [2, 3, 1.5]})
    ix = (t >= a) & (t < b)
    axes[0].plot(t[ix], rate[ix], color='black', lw=.65)
    axes[0].set_ylabel('Rate di popolazione\n(spike/s per canale)')
    for ch, train in enumerate(trains):
        lo, hi = np.searchsorted(train, [a, b])
        axes[1].vlines(train[lo:hi], ch - .35, ch + .35, color='black', lw=.45)
    axes[1].set_ylabel('Canale (ordine SPK)')
    axes[1].set_ylim(-1, len(trains))
    edges = np.arange(a, b + 1e-9, .1)
    occ = np.zeros(len(edges) - 1)
    for train in trains:
        lo, hi = np.searchsorted(train, [a, b])
        occ += np.histogram(train[lo:hi], edges)[0] > 0
    axes[2].step(edges[:-1] + .05, occ, where='mid', color='black')
    axes[2].set_ylabel('Canali attivi\nin bin di 100 ms')
    axes[2].set_xlabel('Tempo (s)')
    axes[2].set_xlim(a, b)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(str(path) + '.png', dpi=130)
    fig.savefig(str(path) + '.svg')
    plt.close(fig)
