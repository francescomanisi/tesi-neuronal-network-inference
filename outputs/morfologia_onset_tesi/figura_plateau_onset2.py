"""Figura plateau semplificata: solo picco, inizio e baseline quieta (A) + allineamento all'inizio (B)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from figure_onset import selected, REMOTE, GRID, RED, TEAL, RATE_LABEL, TIME_LABEL

with np.load(REMOTE / "tracce_figure.npz", allow_pickle=False) as f:
    d = selected(*(f["tr_row0158218__" + k] for k in ("t", "rate", "peaks")), "tr_row0158218")
t, rate = d["t"], d["rate"]
e = next(e for e in d["events"] if abs(e["peak_s"] - 158.454) < 1e-8)
onset, peak = e["onset_s"], e["peak_s"]
plt.rcParams.update({"font.size": 9})
fig, (a, c) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"width_ratios": (1.25, 1)}, sharey=True)
lo, hi = onset - 1.15, onset + 3.4
k = (t >= lo) & (t <= hi)
a.plot(t[k], rate[k], "k", lw=1.0)
a.axvspan(e["quiet_start_s"], e["quiet_end_s"], color=TEAL, alpha=.25, label="Quiet baseline")
a.axvline(onset, color=TEAL, ls="--", lw=1, label="Estimated onset")
a.axvline(peak, color=RED, ls="--", lw=1, label="Detected peak")
a.set(xlim=(lo, hi), xlabel="Time (s)", ylabel=RATE_LABEL, title="A. Simulated plateau-like burst", ylim=(-3, 75))
a.legend(frameon=False, loc="upper left", fontsize=7.5, ncol=3)
y = np.interp(onset + GRID, t, rate)
c.plot(GRID, y, color=TEAL, lw=1.1)
c.axvline(0, color=TEAL, ls=":", lw=1)
c.plot(peak - onset, e["peak_rate"], "v", ms=5, color=RED)
c.set(xlim=(-1, 3), xlabel=TIME_LABEL, title="B. Aligned to the onset")
for ax in (a, c):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=300, facecolor="white")
print(dict(onset=onset, peak=peak, delay=peak - onset, base=e["quiet_baseline"], peak_rate=e["peak_rate"]))
