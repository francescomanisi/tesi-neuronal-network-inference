#!/usr/bin/env python3
"""Rendering delle figure dalla specifica di `figure_spec.py`.

Due backend:

- matplotlib (Agg) quando disponibile: e il backend dell'HPC e produce PNG+PDF;
- rasterizzatore minimo (Pillow) usato SOLO quando matplotlib manca, per poter
  comunque ispezionare le figure della fixture locale. Il backend usato e
  registrato per ogni figura in `figures_index.json`: nessuna figura viene
  presentata come matplotlib se non lo e.

Il contenuto delle figure non cambia fra i backend: cambia solo il disegno.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

import figure_spec


class RenderUnavailable(RuntimeError):
    pass


def matplotlib_available():
    try:
        import matplotlib  # noqa: F401
        return True
    except ImportError:
        return False


def _write_json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _panel_grid(spec):
    kind = spec.get("kind")
    panels = spec.get("panels", [])
    if kind == "lines_multi":
        return 1, max(1, len(panels))
    if kind == "panels":
        rows, cols = spec.get("grid", [1, len(panels)])
        return max(1, rows), max(1, cols)
    if kind == "grid":
        columns = max(1, int(spec.get("columns", 4)))
        return max(1, int(math.ceil(len(spec.get("cells", [])) / float(columns)))), columns
    return 2, 2


def _spec_panels(spec):
    kind = spec.get("kind")
    if kind == "grid":
        panels = []
        for cell in spec.get("cells", []):
            panels.append({"type": "lines", "title": cell.get("title", ""),
                           "x": cell.get("x", []), "series": cell.get("series", []),
                           "bands": cell.get("bands", []), "hlines": [],
                           "xlabel": spec.get("xlabel", ""),
                           "ylabel": spec.get("ylabel", "")})
        return panels
    return spec.get("panels", [])


# --------------------------------------------------------------------------- #
# matplotlib
# --------------------------------------------------------------------------- #
def draw_matplotlib(fig, spec):
    rows, cols = _panel_grid(spec)
    panels = _spec_panels(spec)
    axes = fig.subplots(rows, cols, squeeze=False)
    for index, ax in enumerate(axes.reshape(-1)):
        panel = panels[index] if index < len(panels) else None
        if panel is None:
            ax.axis("off")
            continue
        _draw_panel_matplotlib(ax, panel)
    fig.suptitle(spec.get("title", ""), fontsize=12)
    subtitle = spec.get("subtitle")
    if subtitle:
        fig.text(0.01, 0.965, subtitle, fontsize=8, va="top")
    notes = spec.get("notes") or []
    if notes:
        fig.text(0.01, 0.005, " | ".join(str(note) for note in notes), fontsize=7,
                 va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    return fig


def _draw_panel_matplotlib(ax, panel):
    x = np.asarray(panel.get("x", []), dtype=float)
    for band in panel.get("bands", []) or []:
        q25 = np.asarray(band.get("q25", []), dtype=float)
        q75 = np.asarray(band.get("q75", []), dtype=float)
        if len(q25) == len(x) and len(q75) == len(x):
            ax.fill_between(x, q25, q75, color=band.get("color", "#888888"),
                            alpha=0.15, label=band.get("label"))
    for series in panel.get("series", []) or []:
        y = np.asarray(series.get("y", []), dtype=float)
        if len(y) != len(x):
            xs = np.asarray(series.get("x", []), dtype=float)
            if len(xs) == len(y) and len(y):
                ax.plot(xs, y, color=series.get("color"), lw=series.get("lw", 1.0),
                        label=series.get("label"))
            continue
        if not len(y):
            continue
        ax.plot(x, y, color=series.get("color"), lw=series.get("lw", 1.0),
                label=series.get("label"))
    for line in panel.get("hlines", []) or []:
        if line.get("y") is not None:
            ax.axhline(float(line["y"]), color="#555555", lw=0.8,
                       label=line.get("label"))
    if panel.get("type") == "bars":
        labels = panel.get("labels", [])
        values = panel.get("values", [])
        ax.bar(range(len(values)), values, color="#4c78a8")
        ax.set_xticks(range(len(labels)), [str(label) for label in labels], rotation=30,
                      ha="right", fontsize=7)
    elif x.size:
        finite = x[np.isfinite(x)]
        if finite.size:
            ax.set_xlim(float(finite.min()), float(finite.max()))
    ax.set_title(panel.get("title", ""), fontsize=9)
    if panel.get("xlabel"):
        ax.set_xlabel(panel.get("xlabel"), fontsize=8)
    if panel.get("ylabel"):
        ax.set_ylabel(panel.get("ylabel"), fontsize=8)
    ax.tick_params(labelsize=7)
    if panel.get("note"):
        ax.text(0.99, 0.02, panel["note"], transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6, color="#444444")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=6, loc="upper right")


def render_matplotlib(spec, png_path, pdf_path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, cols = _panel_grid(spec)
    fig = plt.figure(figsize=(max(6.0, 4.2 * cols), max(3.2, 2.6 * rows)))
    draw_matplotlib(fig, spec)
    Path(png_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=145, bbox_inches="tight")
    if pdf_path:
        fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"renderer": "matplotlib", "png": str(png_path),
            "pdf": str(pdf_path) if pdf_path else None}


# --------------------------------------------------------------------------- #
# Rasterizzatore minimo (solo QA locale, backend dichiarato)
# --------------------------------------------------------------------------- #
def _font(size=11):
    from PIL import ImageFont
    for candidate in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_pillow(spec, png_path, panel_px=(620, 470), scale=1.0):
    """Backend di riserva: solo 'candidate' e 'grid', con assi e etichette reali."""
    from PIL import Image, ImageDraw
    kind = spec.get("kind")
    if kind not in ("candidate", "grid", "lines_multi"):
        raise RenderUnavailable(
            "Il backend di riserva disegna solo le figure a pannelli di linee "
            "(candidate/grid/lines_multi): ricevuto '" + str(kind) + "'.")
    rows, cols = _panel_grid(spec)
    panels = _spec_panels(spec)
    width = int(cols * panel_px[0] * scale)
    height = int(rows * panel_px[1] * scale + 118 * scale)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font_title = _font(max(11, int(14 * scale)))
    font = _font(max(9, int(11 * scale)))
    font_small = _font(max(8, int(9 * scale)))
    draw.text((16, 10), _fit_text(spec.get("title", ""), width - 32, 14 * scale),
              fill="#111111", font=font_title)
    subtitle = spec.get("subtitle")
    if subtitle:
        draw.text((16, 34), _fit_text(subtitle, width - 32, 9 * scale), fill="#333333",
                  font=font_small)
    for index in range(rows * cols):
        row, col = divmod(index, cols)
        box = (int(col * panel_px[0] * scale + 8 * scale),
               int(96 * scale + row * panel_px[1] * scale),
               int((col + 1) * panel_px[0] * scale - 22),
               int(96 * scale + (row + 1) * panel_px[1] * scale - 16))
        panel = panels[index] if index < len(panels) else None
        if panel is None:
            continue
        _draw_panel_pillow(image, draw, box, panel, font, font_small, scale)
    notes = spec.get("notes") or []
    if notes:
        draw.text((16, height - int(20 * scale)),
                  _fit_text(" | ".join(str(n) for n in notes), width - 32, 9 * scale),
                  fill="#444444", font=font_small)
    Path(png_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(png_path)
    return {"renderer": "pillow_fallback", "png": str(png_path), "pdf": None,
            "note": ("matplotlib non disponibile in questo ambiente: figura resa dal "
                     "backend di riserva, stessa specifica di dati")}


def _fit_text(text, width_px, size_px):
    """Tronca una stringa alla larghezza disponibile (stima prudente)."""
    text = str(text)
    per_char = max(4.0, 0.58 * float(size_px))
    limit = max(4, int(width_px / per_char))
    return text if len(text) <= limit else text[:max(1, limit - 1)] + "."


def _draw_panel_pillow(image, draw, box, panel, font, font_small, scale):
    """Pannello con intestazione, area di disegno e riga di note separate."""
    left, top, right, bottom = box
    size_px = max(9, int(11 * scale))
    header = int(30 * scale)
    footer = int(30 * scale)
    draw.rectangle([left, top, right, bottom], outline="#cccccc")
    draw.text((left + 4, top + 3),
              _fit_text(panel.get("title", ""), right - left - 8, size_px),
              fill="#111111", font=font)
    draw.text((left + 4, top + header - int(13 * scale)),
              _fit_text(panel.get("ylabel", ""), right - left - 8, size_px),
              fill="#333333", font=font_small)
    plot_top = top + header
    plot_bottom = bottom - footer
    ax_left = left + int(46 * scale)
    ax_right = right - int(8 * scale)
    plot_top += int(6 * scale)
    if ax_right <= ax_left or plot_bottom <= plot_top:
        return
    x = np.asarray(panel.get("x", []), dtype=float)
    series = [s for s in (panel.get("series") or []) if len(np.asarray(s.get("y", [])))]
    if x.size == 0 or not series:
        draw.text((left + 6, plot_top + 4), "nessun dato", fill="#777777",
                  font=font_small)
        draw.text((left + 4, plot_bottom + int(4 * scale)),
                  _fit_text(panel.get("xlabel", ""), right - left - 8, size_px),
                  fill="#333333", font=font_small)
        return
    ys = [np.asarray(s.get("y", []), dtype=float) for s in series]
    lengths = [len(value) for value in ys]
    y_all = np.concatenate([value[np.isfinite(value)] for value in ys
                            if np.isfinite(value).any()]) if any(
        np.isfinite(value).any() for value in ys) else np.array([0.0, 1.0])
    x_min, x_max = float(np.nanmin(x)), float(np.nanmax(x))
    y_min, y_max = float(np.nanmin(y_all)), float(np.nanmax(y_all))
    if y_max <= y_min:
        y_max = y_min + 1.0
    if x_max <= x_min:
        x_max = x_min + 1.0

    def px(value):
        return ax_left + (float(value) - x_min) / (x_max - x_min) * (ax_right - ax_left)

    def py(value):
        return plot_bottom - (float(value) - y_min) / (y_max - y_min) * (
            plot_bottom - plot_top)

    draw.line([ax_left, plot_bottom, ax_right, plot_bottom], fill="#666666")
    draw.line([ax_left, plot_top, ax_left, plot_bottom], fill="#666666")
    ticks = 4
    for step in range(ticks + 1):
        value = y_min + (y_max - y_min) * step / ticks
        y_px = py(value)
        draw.line([ax_left - 3, y_px, ax_left, y_px], fill="#666666")
        draw.text((left + 2, y_px - size_px / 2.0), "%.3g" % value, fill="#555555",
                  font=font_small)
    for step in range(3):
        value = x_min + (x_max - x_min) * step / 2.0
        x_px = px(value)
        draw.line([x_px, plot_bottom, x_px, plot_bottom + 3], fill="#666666")
        draw.text((x_px + 2, plot_bottom + 3), "%.4g" % value, fill="#555555",
                  font=font_small)
    for series_item, values in zip(series, ys):
        if len(values) != len(x):
            continue
        points = [(px(x[i]), py(values[i])) for i in range(len(x))
                  if np.isfinite(values[i])]
        if len(points) > 1:
            draw.line(points, fill=series_item.get("color", "#1f6feb"),
                      width=max(1, int(scale)))
    legend_y = plot_top - int(14 * scale)
    legend_x = ax_right - int(120 * scale)
    if legend_x < ax_left:
        legend_x = ax_left
    for series_item in series:
        draw.line([legend_x, legend_y + 5, legend_x + int(16 * scale), legend_y + 5],
                  fill=series_item.get("color", "#1f6feb"), width=2)
        draw.text((legend_x + int(20 * scale), legend_y),
                  _fit_text(series_item.get("label", ""), right - legend_x - 24, size_px),
                  fill="#333333", font=font_small)
        legend_y += int(12 * scale)
    draw.text((left + 4, plot_bottom + int(4 * scale)),
              _fit_text(panel.get("xlabel", ""), right - left - 8, size_px),
              fill="#333333", font=font_small)
    if panel.get("note"):
        draw.text((left + 4, plot_bottom + int(16 * scale)),
                  _fit_text(panel["note"], right - left - 8, size_px),
                  fill="#666666", font=font_small)


def render(spec, png_path, pdf_path=None, prefer="auto"):
    """Renderizza con il miglior backend disponibile e DICHIARA quale ha usato."""
    if prefer in ("auto", "matplotlib") and matplotlib_available():
        return render_matplotlib(spec, png_path, pdf_path)
    if prefer == "matplotlib":
        raise RenderUnavailable("matplotlib richiesto ma non disponibile")
    return render_pillow(spec, png_path)


def generate_all(output_dir, plan, records, target_dir):
    """Tutte le figure: una per circuito+seme con dati, piu gallerie e riepiloghi."""
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    reference = figure_spec.reference_artifacts(target_dir)
    index = {"renderer_available": "matplotlib" if matplotlib_available()
             else "pillow_fallback",
             "figures": [], "skipped": []}

    enriched = []
    for record in records:
        folder = output_dir / "candidates" / record["task"]
        candidate = figure_spec.candidate_artifacts(folder)
        item = {**record, "candidate": candidate}
        enriched.append(item)
        if candidate.get("t") is None or len(candidate.get("t", [])) == 0:
            index["skipped"].append({"task": record["task"], "state": record["state"],
                                     "reason": "nessuna traccia di rate disponibile"})
            continue
        spec = figure_spec.candidate_spec(record, reference, candidate)
        png = figures_dir / "candidati" / (record["task"] + ".png")
        pdf = figures_dir / "candidati" / (record["task"] + ".pdf")
        info = render(spec, png, pdf)
        info.update({"kind": "candidate", "task": record["task"],
                     "arm": record["arm"]})
        index["figures"].append(info)

    for arm in ("controllo_ufficiale", "nsf6_ricostruito"):
        spec = figure_spec.gallery_spec([item for item in enriched if item["arm"] == arm],
                                        reference, arm)
        info = render(spec, figures_dir / (arm + "_galleria.png"),
                      figures_dir / (arm + "_galleria.pdf"))
        info.update({"kind": "gallery", "arm": arm})
        index["figures"].append(info)

    for spec in (figure_spec.compare_spec(enriched, reference),
                 figure_spec.features_spec(enriched, reference),
                 figure_spec.metrics_spec(enriched),
                 figure_spec.states_spec(enriched, plan)):
        png = figures_dir / (spec["key"] + ".png")
        pdf = figures_dir / (spec["key"] + ".pdf")
        try:
            info = render(spec, png, pdf)
        except RenderUnavailable as exc:
            index["skipped"].append({"kind": spec["kind"], "key": spec["key"],
                                     "reason": str(exc)})
            continue
        info.update({"kind": spec["kind"], "key": spec["key"]})
        index["figures"].append(info)

    _write_json(output_dir / "figures_index.json", index)
    return {"index": str(output_dir / "figures_index.json"),
            "rendered": len(index["figures"]), "skipped": len(index["skipped"]),
            "backend": index["renderer_available"]}
