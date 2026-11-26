"""Schemi del workflow per il report di tesi (pipeline scientifica e ciclo HPC)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent / "fig"
OUT.mkdir(exist_ok=True)


def box(ax, x, y, w, h, text, color, fontsize=9.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec="#333333", lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            weight=weight, wrap=True)


def arrow(ax, a, b, text=None, rad=0.0, color="#333333", offset=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14,
                                 lw=1.2, color=color,
                                 connectionstyle="arc3,rad=%s" % rad))
    if text:
        ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1],
                text, ha="center", va="bottom", fontsize=8, color="#444444",
                style="italic")


def pipeline():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(-0.2, 5.2)
    ax.axis("off")
    blue, green, orange, grey = "#dbe8f7", "#dcefdc", "#fbe3c8", "#eeeeee"
    box(ax, 1.2, 4.2, 1.9, 0.9, "Prior\n28 parametri\n(AdEx, Brian2)", blue)
    box(ax, 3.6, 4.2, 2.1, 0.9, "Simulatore\nrete 200,1 s\n(semi random/batch)", blue)
    box(ax, 6.1, 4.2, 2.1, 0.9, "Rate di popolazione\nrilevazione burst", blue)
    box(ax, 8.7, 4.2, 2.2, 0.9, "Feature di sintesi\n4 temporali (+2 forma)", blue)
    box(ax, 8.7, 2.4, 2.2, 0.9, "Training set\n1.000.000 simulazioni\n(QC: 102.526)", grey)
    box(ax, 6.1, 2.4, 2.1, 0.9, "Stima neurale\nNSF (sbi)\np(θ | x)", green)
    box(ax, 3.6, 2.4, 2.1, 0.9, "Campioni dal\nposterior θ ~ p(θ|x₀)", green)
    box(ax, 1.2, 2.4, 1.9, 0.9, "Riferimento x₀\norganoide MEA\n64 canali", orange)
    box(ax, 3.6, 0.7, 2.1, 0.9, "Risimulazione\n(PPC, più semi)", blue)
    box(ax, 6.9, 0.7, 3.3, 0.9, "Confronto con x₀\ntempi: 4 statistiche  |  forma: profilo\nallineato al picco, coda, riverberazioni",
        orange, fontsize=8.8)
    arrow(ax, (2.15, 4.2), (2.55, 4.2), "θ")
    arrow(ax, (4.65, 4.2), (5.05, 4.2))
    arrow(ax, (7.15, 4.2), (7.6, 4.2))
    arrow(ax, (8.7, 3.75), (8.7, 2.85))
    arrow(ax, (7.6, 2.4), (7.15, 2.4))
    arrow(ax, (5.05, 2.4), (4.65, 2.4))
    arrow(ax, (2.15, 2.4), (2.55, 2.4), "x₀")
    arrow(ax, (3.6, 1.95), (3.6, 1.15))
    arrow(ax, (4.65, 0.7), (5.25, 0.7))
    ax.plot([1.2, 1.2, 6.9], [1.95, 0.0, 0.0], color="#b36b00", lw=1.2)
    arrow(ax, (6.9, 0.0), (6.9, 0.25), color="#b36b00")
    ax.text(3.9, 0.05, "stesse metriche su riferimento e simulazioni", fontsize=8,
            color="#b36b00", style="italic", ha="center", va="bottom")
    ax.text(5.5, 5.0, "Pipeline di inferenza simulation-based (AutoMIND Demo 2)",
            ha="center", fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "S1_pipeline_sbi.png", dpi=200)
    plt.close(fig)


def ciclo_hpc():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    loc, hpc, rev = "#dbe8f7", "#dcefdc", "#fbe3c8"
    steps = [
        (1.0, "Domanda\nscientifica", rev),
        (3.15, "Pacchetto locale\nprotocollo dichiarato\n+ unittest + SHA256", loc),
        (5.3, "ZIP → HPC\n(MobaXterm)\nlancio 1 riga", loc),
        (7.45, "Job Slurm\npreflight test →\nsimulazioni → analisi", hpc),
        (9.6, "Archivio tar.gz\nreport, figure,\nstato, manifest", hpc),
    ]
    for x, text, color in steps:
        box(ax, x, 3.0, 1.6, 1.15, text, color, fontsize=8.8)
    for (x1, _, _), (x2, _, _) in zip(steps[:-1], steps[1:]):
        arrow(ax, (x1 + 0.82, 3.0), (x2 - 0.82, 3.0))
    box(ax, 5.0, 0.9, 3.4, 0.95,
        "Revisione verificata\nnumeri ricontrollati, limiti, errori di presentazione", rev,
        fontsize=8.8)
    arrow(ax, (9.6, 2.4), (6.75, 1.0), rad=-0.2)
    arrow(ax, (3.25, 0.95), (1.0, 2.4), "nuova domanda", rad=-0.2, offset=(-0.4, -0.1))
    ax.text(7.45, 1.95, "fallimento al preflight:\nnessuna simulazione sprecata",
            ha="center", fontsize=8, color="#666666", style="italic")
    ax.text(5.5, 4.35, "Ciclo di lavoro: preparazione locale, esecuzione HPC, revisione",
            ha="center", fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "S2_ciclo_hpc.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    pipeline()
    ciclo_hpc()
    print("ok")
