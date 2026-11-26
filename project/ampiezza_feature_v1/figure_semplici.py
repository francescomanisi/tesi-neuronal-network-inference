"""Immagini leggibili per il controllo delle misure di ampiezza (job 146873).

A. dove_cade_il_dato_reale.png: per ogni misura, i punti grigi sono le simulazioni del training, le linee rosse
   le registrazioni UTSA. Nessun dato nuovo: legge risultati.json e reali_utsa.json.
B. raster_reali/*.png: raster dei 60 canali e rate di ciascuna registrazione UTSA nel blocco [800.4, 1000.5) s,
   eventi v4.2 e reclutamento, nello stile delle figure della Demo 2.
Uso: python figure_semplici.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVIEW = ROOT / 'outputs' / 'review_ampiezza_feature'
OUT = REVIEW / 'immagini'
OUT.mkdir(parents=True, exist_ok=True)
REC = ROOT / 'outputs' / 'review_rilevatore_rete_utsa_v4' / 'recordings'
sys.path.insert(0, str(HERE))
import detector_v42  # noqa: E402
import features  # noqa: E402
from reali_utsa_locale import label  # noqa: E402

BIN = 0.1
BLOCK = (800.4, 1000.5)
NOMI = dict(reclutamento='Quanti elettrodi si accendono nel burst',
            contrasto='Quanto il burst "spicca" sul fondo',
            frazione_in_burst='Quanta attività sta dentro i burst',
            occupazione_fondo='Quanti elettrodi sono attivi fuori dai burst')
SPIEGA = dict(reclutamento='frazione dei canali attivi che sparano nel picco (1 = tutti)',
              contrasto='log10 di (spike al picco + 1) / (spike di fondo + 1); 0 = nessuna differenza, 1 = 10 volte, 2 = 100 volte',
              frazione_in_burst='spike dentro i burst / tutti gli spike (1 = tutta l\'attività è nei burst)',
              occupazione_fondo='frazione di canali con almeno uno spike in un bin da 100 ms fuori dai burst')


def carica():
    r = json.loads((REVIEW / 'risultati.json').read_text())
    sims = [x for x in r if x['gruppo'] == 'training' and x.get('riassunto') and x['eventi_v42'] >= 3]
    real = json.loads((HERE / 'reali_utsa.json').read_text())
    real = {k: v for k, v in real.items() if v['riassunto'] and v['eventi_v42'] >= 10}
    return sims, real


def figura_dove_cade(sims, real):
    ev = json.loads((REVIEW / 'valutazione.json').read_text())
    fig, axs = plt.subplots(4, 1, figsize=(11, 15))
    rng = np.random.default_rng(0)
    verdetti = dict(
        reclutamento=('PROBLEMA', '#c0392b', 'Nel 94% delle simulazioni il burst accende TUTTI gli elettrodi (valore 1).\n'
                      'Nei dati se ne accendono solo 14-43 su 100. Solo 5 simulazioni su 238 sono così.'),
        contrasto=('OK', '#2f855a', 'I dati reali cadono in mezzo alle simulazioni:\nil modello sa fare burst che spiccano sul fondo quanto quelli veri.'),
        frazione_in_burst=('AL LIMITE', '#d97706', 'I dati stanno nella parte bassa delle simulazioni (P0-P15):\n'
                           'nei dati c\'è più attività FUORI dai burst che nel modello.'),
        occupazione_fondo=('OK', '#2f855a', 'I dati reali cadono dentro le simulazioni (P18-P42).'))
    for ax, f in zip(axs, features.FEATURES):
        x = np.array([s['riassunto'][f] for s in sims], float)
        y = rng.uniform(-1, 1, len(x))
        lo, hi = np.percentile(x, [1, 99])
        ax.axvspan(lo, hi, color='#eef2f7', zorder=0, lw=0)
        ax.scatter(x, y, s=12, color='#6b7280', alpha=.55, zorder=2,
                   label=f'simulazioni del training (n = {len(x)}); fascia = 98% centrale')
        ordered = sorted(real.items(), key=lambda kv: kv[1]['riassunto'][f])
        for i, (name, v) in enumerate(ordered):
            val = v['riassunto'][f]
            ax.axvline(val, color='#dc2626', lw=1.6, zorder=3)
            p = ev['feature'][f]['registrazioni'][name]['percentile']
            ax.text(val, 1.15, f'{name} (P{p:.0f})', color='#dc2626', fontsize=7.2, rotation=55, ha='left', va='bottom')
        if f == 'reclutamento':
            n1 = int((x >= .999).sum())
            ax.annotate(f'{n1} simulazioni\ntutte qui (=1)', (1.0, 0), (.80, -.75), fontsize=8.5, ha='center',
                        arrowprops=dict(arrowstyle='->', color='k'))
        ax.set_ylim(-1.3, 1.1); ax.set_yticks([])
        for sp in ('left', 'right', 'top'):
            ax.spines[sp].set_visible(False)
        tit, col, msg = verdetti[f]
        ax.text(0, 2.05, NOMI[f], transform=ax.transAxes, fontsize=11, fontweight='bold', va='top')
        ax.text(1.0, 2.05, tit, transform=ax.transAxes, ha='right', va='top', fontsize=13, fontweight='bold', color=col)
        ax.set_xlabel(SPIEGA[f] + '\n' + msg, fontsize=8, loc='left', color='#111')
    axs[0].legend(loc='lower left', fontsize=7.5, frameon=False, bbox_to_anchor=(0, -.02))
    fig.suptitle('Dove cadono i dati reali (linee rosse) rispetto alle simulazioni del training (punti grigi)\n'
                 'P = percentile: P2 vuol dire che il 98% delle simulazioni ha un valore più alto del dato reale',
                 fontsize=11)
    fig.subplots_adjust(left=.04, right=.98, top=.86, bottom=.07, hspace=2.1)
    fig.savefig(OUT / 'A_dove_cade_il_dato_reale.png', dpi=160)
    plt.close(fig)


def figura_quattro_neuroni():
    """Perche' con 4 neuroni per canale il reclutamento dei canali e' quasi sempre 1."""
    f = np.linspace(0, 1, 200)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for k, col in ((1, '#2b6cb0'), (2, '#7c3aed'), (4, '#c0392b'), (8, '#6b7280')):
        ax.plot(f * 100, (1 - (1 - f) ** k) * 100, color=col, lw=2, label=('1 neurone' if k == 1 else f'{k} neuroni') + ' per canale')
    ax.axhspan(14, 43, color='#fde8e8', lw=0)
    ax.text(2, 28, 'dati UTSA: si accendono 14-43% dei canali', ha='left', va='center', fontsize=9, color='#c0392b')
    ax.annotate('con 4 neuroni per canale basta che il 50%\ndei neuroni spari per accendere il 94% dei canali',
                (50, 93.75), (35, 62), fontsize=8.5, arrowprops=dict(arrowstyle='->'))
    ax.set_xlabel('% di neuroni della rete che sparano nel burst'); ax.set_ylabel('% di canali che si accendono')
    ax.set_title('Perché nelle simulazioni quasi tutti i canali si accendono\n(simulazione didattica: canali = gruppi di neuroni scelti a caso)',
                 fontsize=10)
    ax.legend(frameon=False, loc='center right'); ax.set_xlim(0, 100); ax.set_ylim(0, 102)
    for sp in ('right', 'top'):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / 'B_perche_tutti_i_canali.png', dpi=160); plt.close(fig)

def pannello(ax_r, ax_t, counts, events, titolo, t0=0.0, ymax=None, s=.6):
    """Raster a 100 ms (trattino = canale con >=1 spike nel bin) e rate per canale (spike/s, bin 100 ms)."""
    n_ch, n = counts.shape
    t = t0 + (np.arange(n) + .5) * BIN
    order = np.argsort(-(counts > 0).sum(1))
    cc, kk = np.nonzero(counts[order] > 0)
    ax_r.scatter(t[kk], cc, s=s, marker='|', color='k', lw=.5)
    ax_r.set_ylim(n_ch, -1); ax_r.set_yticks([]); ax_r.set_ylabel('Raster (60 canali)', fontsize=8)
    ax_r.set_title(titolo, fontsize=10, fontweight='bold')
    ax_t.plot(t, counts.sum(0) / n_ch / BIN, color='k', lw=.7)
    for e in events:
        ax_t.axvspan(t0 + e['start_s'], t0 + e['end_s'], color='#f59e0b', alpha=.25, lw=0)
    ax_t.set_xlim(t[0] - BIN / 2, t[-1] + BIN / 2); ax_r.set_xlim(t[0] - BIN / 2, t[-1] + BIN / 2)
    if ymax:
        ax_t.set_ylim(0, ymax)
    ax_t.set_ylabel('rate per canale\n(spike/s, bin 100 ms)', fontsize=8)
    ax_t.set_xlabel('Tempo (s)')


def raster_reali(real):
    out = OUT / 'raster_reali'; out.mkdir(exist_ok=True)
    folders = {label(p.name): p for p in REC.iterdir() if p.is_dir()}
    nb = int(round(200.1 / BIN))
    for name in sorted(real):
        with np.load(folders[name] / 'v4_traces.npz') as z:
            full = z['counts_uint8'].astype(np.int64)
        best = None
        for i in range(full.shape[1] // nb):  # blocco da 200.1 s con piu' eventi (solo per la figura)
            c = full[:, i * nb:(i + 1) * nb]
            d = detector_v42.detect_counts(c, nb * BIN)
            if best is None or len(d['events']) > len(best[2]['events']):
                best = (i, c, d)
        i, counts, det = best
        t0 = i * nb * BIN
        fig = plt.figure(figsize=(12, 7))
        gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1], height_ratios=[1.1, 1], wspace=.12, hspace=.12)
        ax_r, ax_t = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
        pannello(ax_r, ax_t, counts, det['events'], f'DATO REALE UTSA: {name} — blocco {t0:.0f}-{t0 + 200.1:.0f} s', t0=0)
        ev = det['events']
        if ev:
            c0 = ev[len(ev) // 2]['peak_s']
            a, b = max(0, int((c0 - 8) / BIN)), min(nb, int((c0 + 8) / BIN))
            zr, zt = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
            sub = [dict(e, start_s=e['start_s'] - a * BIN, end_s=e['end_s'] - a * BIN) for e in ev
                   if a * BIN <= e['peak_s'] < b * BIN]
            pannello(zr, zt, counts[:, a:b], sub, 'ingrandimento (16 s)', t0=a * BIN, s=8)
            zr.set_ylabel(''); zt.set_ylabel('')
            occ = (counts[:, int(c0 / BIN)] > 0).sum()
            zt.text(.02, .97, f'al picco si accendono\n{occ} canali su {det["summary"]["active_channels"]}',
                    transform=zt.transAxes, va='top', fontsize=8.5, color='#c0392b')
        r = real[name]['riassunto']
        ax_t.text(.99, .97, f"eventi v4.2 nel blocco: {len(ev)}\n"
                  f"30 min: reclutamento {r['reclutamento']:.2f}, contrasto {r['contrasto']:.2f}",
                  transform=ax_t.transAxes, ha='right', va='top', fontsize=8, bbox=dict(fc='white', ec='#d1d5db'))
        fig.savefig(out / f'reale_{name.replace("+", "_")}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print('figura reale', name, 'blocco', i, len(ev))

if __name__ == '__main__':
    s, r = carica()
    figura_dove_cade(s, r)
    figura_quattro_neuroni()
    raster_reali(r)
