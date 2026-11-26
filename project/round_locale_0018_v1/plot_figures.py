#!/usr/bin/env python3
"""Rendering delle figure dalla specifica di `figure_spec.py`.

Due backend:

- matplotlib (Agg) quando disponibile: e il backend dell'HPC e produce PNG+PDF;
- rasterizzatore minimo (Pillow) usato SOLO quando matplotlib manca, per poter
  comunque ispezionare le figure della fixture locale. Il backend usato e
  registrato per ogni figura in `figures_index.json`: nessuna figura viene
  presentata come matplotlib se non lo e.

Il contenuto delle figure non cambia fra i backend: cambia solo il disegno.

Correzioni di `nsf_recupero_v1` (dettagli in MODIFICHE.md):

- `validate_spec`: una serie o una banda con lunghezza diversa dall'asse x e un
  PROBLEMA DICHIARATO (scritto sul pannello e in `figures_index.json`), non una
  curva scartata in silenzio come in v1;
- ogni figura registra quali pannelli hanno dati e, per quelli vuoti, il motivo
  (`panels`): e la base del controllo `controllo_figure.csv`;
- impaginazione calcolata: titolo e sottotitolo a capo su piu righe, note dei
  pannelli sopra l'area di disegno (non sovrapposte agli assi), legende solo
  quando servono, galleria con assi condivisi.
"""
import json
import math
import textwrap
from pathlib import Path

import numpy as np

import figure_spec
import json_safe


class RenderUnavailable(RuntimeError):
    pass


def matplotlib_available():
    try:
        import matplotlib  # noqa: F401
        return True
    except ImportError:
        return False


def _write_json(path, payload):
    json_safe.write_json(path, payload)


def _as_float_array(values):
    return np.asarray([np.nan if value is None else value for value in (values or [])],
                      dtype=float)


# --------------------------------------------------------------------------- #
# Validazione della specifica
# --------------------------------------------------------------------------- #
def _spec_panels(spec):
    if spec.get("kind") == "grid":
        return [{"type": "lines", "id": "cell_%d" % index, "title": cell.get("title", ""),
                 "x": cell.get("x", []), "series": cell.get("series", []),
                 "bands": cell.get("bands", []), "subtitle": cell.get("subtitle"),
                 "has_data": cell.get("has_data")}
                for index, cell in enumerate(spec.get("cells", []))]
    return spec.get("panels", [])


def validate_spec(spec):
    """Elenco dei problemi di forma: serie/bande con lunghezza diversa dall'asse."""
    problems = []
    for panel in _spec_panels(spec):
        if panel.get("type") != "lines":
            continue
        n = len(panel.get("x") or [])
        for series in panel.get("series") or []:
            own_x = series.get("x")
            length = len(series.get("y") or [])
            if own_x is not None and len(own_x) == length:
                continue
            if length != n:
                problems.append({"panel": panel.get("id"), "item": series.get("label"),
                                 "length": length, "axis_length": n})
        for band in panel.get("bands") or []:
            for key in ("q25", "q75"):
                length = len(band.get(key) or [])
                if length != n:
                    problems.append({"panel": panel.get("id"), "item": "banda " + key,
                                     "length": length, "axis_length": n})
    return problems


def panel_inventory(spec):
    """Per ogni pannello: ha dati? se no, perche."""
    inventory = []
    for panel in _spec_panels(spec):
        kind = panel.get("type")
        if kind == "lines":
            has = any(len(item.get("y") or []) and
                      np.isfinite(_as_float_array(item.get("y"))).any()
                      for item in panel.get("series") or [])
        elif kind == "points":
            has = any(len(item.get("y") or []) for item in panel.get("series") or [])
        elif kind in ("bars",):
            has = bool(panel.get("values"))
        elif kind == "table":
            has = True
        else:
            has = bool(panel.get("series") or panel.get("categories"))
        inventory.append({"panel": panel.get("id"), "title": panel.get("title"),
                          "has_data": bool(has),
                          "empty_reason": None if has else (
                              panel.get("empty_reason") or panel.get("subtitle") or
                              "nessun dato")})
    return inventory


# --------------------------------------------------------------------------- #
# matplotlib
# --------------------------------------------------------------------------- #
def _grid_shape(spec):
    kind = spec.get("kind")
    panels = spec.get("panels", [])
    if kind == "lines_multi":
        return 1, max(1, len(panels))
    if kind in ("panels", "candidate"):
        rows, cols = spec.get("grid", [1, max(1, len(panels))])
        return max(1, rows), max(1, cols)
    if kind == "grid":
        columns = max(1, int(spec.get("columns", 4)))
        return max(1, int(math.ceil(len(spec.get("cells", [])) / float(columns)))), columns
    return 2, 2


def _layout(spec):
    """Dimensioni in pollici calcolate dal contenuto (nessuna sovrapposizione).

    Altezza = intestazione + righe x (asse + spazio sopra per titolo/nota del
    pannello + spazio sotto per tacche ed etichetta x) + piede con le note.
    """
    rows, cols = _grid_shape(spec)
    kind = spec.get("kind")
    above, below = 0.55, 0.55          # titolo+nota del pannello / tacche+etichetta x
    if kind == "grid":
        panel_w, axes_h, above, below = 2.75, 1.55, 0.42, 0.42
    elif kind == "candidate":
        panel_w, axes_h = 6.6, 2.5
    elif kind == "lines_multi":
        panel_w, axes_h = 6.4, 3.6
    elif spec.get("key") == "valutazione_congiunta":
        panel_w, axes_h, below = 12.5, 2.5, 0.75
    elif spec.get("key") in ("sei_caratteristiche", "metriche_morfologiche"):
        panel_w, axes_h, below = 6.6, 2.4, 0.8
    else:
        panel_w, axes_h = 6.6, 2.6
    width = max(8.0, panel_w * cols)
    chars = max(60, int(width * 13))
    title_lines = textwrap.wrap(spec.get("title", ""), width=max(40, int(width * 8))) or [""]
    sub = spec.get("subtitle_lines") or ([spec["subtitle"]] if spec.get("subtitle") else [])
    sub_lines = [piece for line in sub for piece in (textwrap.wrap(line, width=chars) or [""])]
    note_lines = [piece for note in (spec.get("notes") or [])
                  for piece in (textwrap.wrap(str(note), width=chars + 20) or [""])]
    header = 0.18 + 0.26 * len(title_lines) + 0.18 * len(sub_lines)
    footer = 0.10 + 0.16 * len(note_lines)
    height = header + footer + rows * (above + axes_h + below)
    return {"rows": rows, "cols": cols, "width": width, "height": height,
            "header": header, "footer": footer, "above": above, "below": below,
            "axes_h": axes_h, "title_lines": title_lines, "sub_lines": sub_lines,
            "note_lines": note_lines}


def draw_matplotlib(fig, spec, layout):
    rows, cols = layout["rows"], layout["cols"]
    height, width = layout["height"], layout["width"]
    grid_kind = spec.get("kind") == "grid"
    top = 1.0 - (layout["header"] + layout["above"]) / height
    bottom = (layout["footer"] + layout["below"]) / height
    left = (0.75 if not grid_kind else 0.55) / width
    fig.subplots_adjust(left=left, right=1.0 - 0.2 / width, top=top, bottom=bottom,
                        hspace=(layout["above"] + layout["below"]) / layout["axes_h"],
                        wspace=(0.85 if not grid_kind else 0.25) /
                        ((width - 1.0) / cols - 0.5))
    axes = fig.subplots(rows, cols, squeeze=False, sharex=grid_kind, sharey=grid_kind)
    problems = validate_spec(spec)
    panels = _spec_panels(spec)
    for index, ax in enumerate(axes.reshape(-1)):
        panel = panels[index] if index < len(panels) else None
        if panel is None:
            ax.axis("off")
            continue
        row, col = divmod(index, cols)
        if grid_kind:
            _draw_cell(ax, panel, spec, row == rows - 1 or index + cols >= len(panels),
                       col == 0)
        else:
            _draw_panel(ax, panel, [p for p in problems if p["panel"] == panel.get("id")])
    y = 1.0 - 0.12 / height
    for line in layout["title_lines"]:
        fig.text(0.5, y, line, ha="center", va="top", fontsize=13, weight="bold")
        y -= 0.24 / height
    for line in layout["sub_lines"]:
        fig.text(0.01, y, line, ha="left", va="top", fontsize=8.5, color="#333333")
        y -= 0.17 / height
    y = 0.06 / height
    for line in reversed(layout["note_lines"]):
        fig.text(0.01, y, line, ha="left", va="bottom", fontsize=7.5, color="#444444")
        y += 0.15 / height
    return problems


def _note_above(ax, text, fontsize=6.8, width=95):
    if not text:
        return 0
    lines = textwrap.wrap(str(text), width=width)
    ax.text(0.0, 1.02, "\n".join(lines), transform=ax.transAxes, ha="left",
            va="bottom", fontsize=fontsize, color="#555555")
    return len(lines)


def _draw_lines(ax, panel, problems):
    x = _as_float_array(panel.get("x"))
    drawn = 0
    for band in panel.get("bands", []) or []:
        q25, q75 = _as_float_array(band.get("q25")), _as_float_array(band.get("q75"))
        if len(q25) == len(x) == len(q75) and len(x):
            ax.fill_between(x, q25, q75, color=band.get("color", "#888888"), alpha=0.15,
                            lw=0, label=band.get("label"))
    for series in panel.get("series", []) or []:
        y = _as_float_array(series.get("y"))
        xs = _as_float_array(series.get("x")) if series.get("x") is not None else x
        if len(y) and len(xs) == len(y):
            ax.plot(xs, y, color=series.get("color"), lw=series.get("lw", 1.0),
                    label=series.get("label"))
            drawn += 1
    for value in panel.get("hlines_light", []) or []:
        ax.axhline(value, color="#bbbbbb", lw=0.6, ls=":")
    for value in panel.get("vlines", []) or []:
        ax.axvline(value, color="#bbbbbb", lw=0.6, ls=":")
    if panel.get("xlim"):
        ax.set_xlim(*panel["xlim"])
    elif len(x) and np.isfinite(x).any():
        ax.set_xlim(float(np.nanmin(x)), float(np.nanmax(x)))
    if panel.get("hlines_light") == [0.0, 1.0] and drawn:
        # Profilo normalizzato: 0 = baseline, 1 = picco; margine fisso intorno.
        values = [v for item in list(panel.get("series") or []) + [
            {"y": band.get(key)} for band in panel.get("bands") or [] for key in ("q25", "q75")]
            for v in _as_float_array(item.get("y")) if np.isfinite(v)]
        if values:
            ax.set_ylim(min(-0.1, min(values) - 0.05), max(1.1, max(values) + 0.05))
    if problems:
        ax.text(0.5, 0.5, "SERIE NON DISEGNATE (lunghezza incompatibile con l'asse):\n" +
                "\n".join("%s: %d punti, asse %d" % (p["item"], p["length"],
                                                     p["axis_length"]) for p in problems),
                transform=ax.transAxes, ha="center", va="center", fontsize=7,
                color="#b00020", bbox={"facecolor": "white", "edgecolor": "#b00020"})
    elif not drawn:
        ax.text(0.5, 0.5, "DATI NON DISPONIBILI\n" + "\n".join(textwrap.wrap(
            str(panel.get("empty_reason") or "nessun dato"), 48)),
                transform=ax.transAxes, ha="center", va="center", fontsize=8,
                color="#777777")
        ax.set_facecolor("#f4f4f4")


def _draw_points(ax, panel):
    for series in panel.get("series", []) or []:
        if series.get("y"):
            ax.scatter(series.get("x", []), series["y"], s=14, color=series.get("color"),
                       label=series.get("label"), alpha=0.85, edgecolors="none")
        else:
            ax.scatter([], [], s=14, color=series.get("color"), label=series.get("label"))
    for line in panel.get("hlines", []) or []:
        if line.get("y") is not None:
            ax.axhline(float(line["y"]), color="#111111", lw=0.9, label=line.get("label"))
    if panel.get("yscale") == "log":
        values = [v for s in panel.get("series", []) for v in s.get("y", []) if v > 0]
        values += [line["y"] for line in panel.get("hlines", []) if line.get("y")]
        if values and min(values) > 0:
            from matplotlib.ticker import FuncFormatter
            ax.set_yscale("log")
            plain = FuncFormatter(lambda value, _: "%g" % value)
            ax.yaxis.set_major_formatter(plain)
            narrow = math.log10(max(values) / min(values)) < 1.5
            ax.yaxis.set_minor_formatter(plain if narrow else FuncFormatter(
                lambda value, _: ""))
    if panel.get("xticks"):
        ax.set_xticks(panel["xticks"])
        ax.set_xticklabels(panel.get("xticklabels", []), fontsize=6, rotation=90)
        for edge in np.arange(-0.5, (panel.get("xlim") or [0, 0])[1] + 0.5, 3.0):
            ax.axvline(edge, color="#eeeeee", lw=0.6, zorder=0)
    if panel.get("xlim"):
        ax.set_xlim(*panel["xlim"])


def _draw_bars(ax, panel):
    labels = panel.get("labels", [])
    values = panel.get("values", [])
    bars = ax.bar(range(len(values)), values, color=panel.get("color", "#4c78a8"))
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), str(value),
                ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([str(label) for label in labels], rotation=25, ha="right",
                       fontsize=7)


def _draw_bars_grouped(ax, panel):
    categories = panel.get("categories", [])
    series = panel.get("series", [])
    width = 0.8 / max(1, len(series))
    for index, item in enumerate(series):
        xs = np.arange(len(categories)) + (index - (len(series) - 1) / 2.0) * width
        bars = ax.bar(xs, item["values"], width=width, color=item.get("color"),
                      label=item.get("label"))
        for bar, value in zip(bars, item["values"]):
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), str(value),
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, fontsize=7.5)


def _draw_dots_iqr(ax, panel):
    categories = panel.get("categories", [])
    xs = np.arange(len(categories))
    for item in panel.get("series", []):
        med = _as_float_array(item["median"])
        q25 = _as_float_array(item["q25"])
        q75 = _as_float_array(item["q75"])
        pos = xs + item.get("offset", 0.0)
        ok = np.isfinite(med)
        ax.errorbar(pos[ok], med[ok], yerr=[med[ok] - q25[ok], q75[ok] - med[ok]],
                    fmt="o", color=item.get("color"), ms=5, capsize=3, lw=1.2,
                    label=item.get("label"))
    counts = list(zip(*[item.get("n", []) for item in panel.get("series", [])]))
    labels = []
    for index, label in enumerate(panel.get("category_labels", categories)):
        if index < len(counts):
            label += "\nn = " + " | ".join(str(n) for n in counts[index])
        labels.append(label)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.5)
    for edge in xs[:-1] + 0.5:
        ax.axvline(edge, color="#eeeeee", lw=0.6, zorder=0)
    ax.set_ylim(bottom=0)


def _draw_table(ax, panel):
    ax.axis("off")
    rows, rows2 = panel.get("rows", []), panel.get("rows2", [])
    if rows:
        table = ax.table(cellText=rows[1:], colLabels=rows[0], loc="upper left",
                         bbox=[0.0, 0.44, 1.0, 0.56], cellLoc="left",
                         colWidths=[0.43, 0.17, 0.17, 0.23])
        table.auto_set_font_size(False)
        table.set_fontsize(6.8)
    if rows2:
        table = ax.table(cellText=rows2[1:], colLabels=rows2[0], loc="lower left",
                         bbox=[0.0, 0.0, 0.6, 0.39], cellLoc="left",
                         colWidths=[0.68, 0.32])
        table.auto_set_font_size(False)
        table.set_fontsize(6.8)
    ax.text(0.63, 0.39, "\n".join(textwrap.fill(line, 36)
                                  for line in panel.get("lines", [])),
            transform=ax.transAxes, ha="left", va="top", fontsize=6.8)


def _draw_panel(ax, panel, problems):
    kind = panel.get("type")
    if kind == "lines":
        _draw_lines(ax, panel, problems)
    elif kind == "points":
        _draw_points(ax, panel)
    elif kind == "bars":
        _draw_bars(ax, panel)
    elif kind == "bars_grouped":
        _draw_bars_grouped(ax, panel)
    elif kind == "dots_iqr":
        _draw_dots_iqr(ax, panel)
    elif kind == "table":
        _draw_table(ax, panel)
    note_lines = _note_above(ax, panel.get("note"))
    ax.set_title(panel.get("title", ""), fontsize=9.5, loc="left",
                 pad=6 + 9 * note_lines)
    if kind != "table":
        if panel.get("xlabel"):
            ax.set_xlabel(panel.get("xlabel"), fontsize=8)
        if panel.get("ylabel"):
            ax.set_ylabel(panel.get("ylabel"), fontsize=8)
        ax.tick_params(labelsize=7)
    handles, labels = ax.get_legend_handles_labels()
    if handles and any(labels):
        ax.legend(fontsize=6.5, loc="best", framealpha=0.85)


def _draw_cell(ax, panel, spec, show_x, show_y):
    x = _as_float_array(panel.get("x"))
    drawn = 0
    for series in panel.get("series", []) or []:
        y = _as_float_array(series.get("y"))
        if len(y) == len(x) and len(y):
            ax.plot(x, y, color=series.get("color"), lw=series.get("lw", 1.0))
            drawn += 1
    if spec.get("xlim"):
        ax.set_xlim(*spec["xlim"])
    ax.axhline(0.0, color="#cccccc", lw=0.5, ls=":")
    ax.axvline(0.0, color="#cccccc", lw=0.5, ls=":")
    if not panel.get("has_data"):
        ax.set_facecolor("#f0f0f0")
    ax.set_title(panel.get("title", ""), fontsize=8, pad=11)
    ax.text(0.5, 1.02, "\n".join(textwrap.wrap(str(panel.get("subtitle") or ""), 40)),
            transform=ax.transAxes, ha="center", va="bottom", fontsize=5.8,
            color="#555555" if panel.get("has_data") else "#b05000")
    ax.tick_params(labelsize=6)
    if show_x:
        ax.set_xlabel(spec.get("xlabel", ""), fontsize=7)
    if show_y:
        ax.set_ylabel(spec.get("ylabel", ""), fontsize=7)


def render_matplotlib(spec, png_path, pdf_path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    layout = _layout(spec)
    fig = plt.figure(figsize=(layout["width"], layout["height"]))
    problems = draw_matplotlib(fig, spec, layout)
    Path(png_path).parent.mkdir(parents=True, exist_ok=True)
    dpi = 110 if spec.get("kind") == "grid" else 140
    fig.savefig(png_path, dpi=dpi)
    if pdf_path:
        fig.savefig(pdf_path)
    plt.close(fig)
    return {"renderer": "matplotlib", "png": str(png_path),
            "pdf": str(pdf_path) if pdf_path else None, "spec_problems": problems,
            "panels": panel_inventory(spec)}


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


def render_pillow(spec, png_path, panel_px=(620, 420)):
    """Backend di riserva: disegna solo i pannelli di linee; gli altri sono dichiarati."""
    from PIL import Image, ImageDraw
    if spec.get("kind") not in ("candidate", "grid", "lines_multi"):
        raise RenderUnavailable(
            "Il backend di riserva disegna solo le figure a pannelli di linee "
            "(candidate/grid/lines_multi): ricevuto '" + str(spec.get("kind")) + "'.")
    rows, cols = _grid_shape(spec)
    panels = _spec_panels(spec)
    width, height = cols * panel_px[0], rows * panel_px[1] + 110
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((16, 10), spec.get("title", "")[:160], fill="#111111", font=_font(14))
    for index, panel in enumerate(panels[:rows * cols]):
        row, col = divmod(index, cols)
        box = (col * panel_px[0] + 8, 90 + row * panel_px[1],
               (col + 1) * panel_px[0] - 16, 90 + (row + 1) * panel_px[1] - 16)
        _draw_panel_pillow(draw, box, panel)
    Path(png_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(png_path)
    return {"renderer": "pillow_fallback", "png": str(png_path), "pdf": None,
            "spec_problems": validate_spec(spec), "panels": panel_inventory(spec),
            "note": ("matplotlib non disponibile in questo ambiente: figura resa dal "
                     "backend di riserva, stessa specifica di dati")}


def _draw_panel_pillow(draw, box, panel):
    left, top, right, bottom = box
    font = _font(11)
    draw.rectangle([left, top, right, bottom], outline="#cccccc")
    draw.text((left + 4, top + 3), str(panel.get("title", ""))[:80], fill="#111111",
              font=font)
    x = _as_float_array(panel.get("x"))
    series = [s for s in (panel.get("series") or [])
              if len(s.get("y") or []) == len(x) and len(x)]
    if panel.get("type") != "lines" or not series:
        draw.text((left + 6, top + 30), "nessun dato disegnabile: " +
                  str(panel.get("empty_reason") or panel.get("type"))[:70],
                  fill="#777777", font=font)
        return
    ys = [_as_float_array(s["y"]) for s in series]
    finite = np.concatenate([y[np.isfinite(y)] for y in ys])
    y_min, y_max = float(finite.min()), float(finite.max())
    y_max = y_max if y_max > y_min else y_min + 1.0
    x_min, x_max = float(np.nanmin(x)), float(np.nanmax(x))
    ax_l, ax_r, ax_t, ax_b = left + 40, right - 8, top + 28, bottom - 24

    def point(xv, yv):
        return (ax_l + (xv - x_min) / (x_max - x_min) * (ax_r - ax_l),
                ax_b - (yv - y_min) / (y_max - y_min) * (ax_b - ax_t))

    draw.line([ax_l, ax_b, ax_r, ax_b], fill="#666666")
    draw.line([ax_l, ax_t, ax_l, ax_b], fill="#666666")
    draw.text((ax_l, ax_b + 4), "%.3g" % x_min, fill="#555555", font=font)
    draw.text((ax_r - 30, ax_b + 4), "%.3g" % x_max, fill="#555555", font=font)
    for item, y in zip(series, ys):
        points = [point(x[i], y[i]) for i in range(len(x)) if np.isfinite(y[i])]
        if len(points) > 1:
            draw.line(points, fill=item.get("color") or "#1f6feb", width=1)


def render(spec, png_path, pdf_path=None, prefer="auto"):
    """Renderizza con il miglior backend disponibile e DICHIARA quale ha usato."""
    if prefer in ("auto", "matplotlib") and matplotlib_available():
        return render_matplotlib(spec, png_path, pdf_path)
    if prefer == "matplotlib":
        raise RenderUnavailable("matplotlib richiesto ma non disponibile")
    return render_pillow(spec, png_path)


def _render_into(index, spec, png, pdf, extra):
    try:
        info = render(spec, png, pdf)
    except RenderUnavailable as exc:
        index["skipped"].append({**extra, "reason": str(exc)})
        return None
    info.update(extra)
    index["figures"].append(info)
    return info


def generate_all(output_dir, plan, records, target_dir, candidates_dir=None,
                 fallback_candidates_dir=None, evaluation=None):
    """Tutte le figure: una per OGNI task del piano, piu gallerie e riepiloghi.

    `candidates_dir`: cartelle dei candidati da leggere per prime (es. recupero);
    `fallback_candidates_dir`: cartelle originali del run, usate per i file che
    il recupero non ha riscritto.
    """
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir = Path(candidates_dir) if candidates_dir else output_dir / "candidates"
    reference = figure_spec.reference_artifacts(target_dir)
    index = {"renderer_available": "matplotlib" if matplotlib_available()
             else "pillow_fallback", "figures": [], "skipped": []}

    enriched = enrich(records, candidates_dir, fallback_candidates_dir)
    for item in enriched:
        spec = figure_spec.candidate_spec(item, reference, item["candidate"])
        _render_into(index, spec, figures_dir / "candidati" / (item["task"] + ".png"),
                     figures_dir / "candidati" / (item["task"] + ".pdf"),
                     {"kind": "candidate", "task": item["task"], "arm": item["arm"],
                      "state": item["state"], "sources": item["candidate"]["sources"]})

    for arm in figure_spec.ARMS:
        spec = figure_spec.gallery_spec([item for item in enriched if item["arm"] == arm],
                                        reference, arm)
        _render_into(index, spec, figures_dir / (arm + "_galleria.png"),
                     figures_dir / (arm + "_galleria.pdf"), {"kind": "gallery", "arm": arm})

    group_specs = [figure_spec.compare_spec(enriched, reference),
                   figure_spec.features_spec(enriched, reference, plan),
                   figure_spec.metrics_spec(enriched, plan),
                   figure_spec.states_spec(enriched, plan)]
    if evaluation is not None:
        group_specs.append(figure_spec.joint_spec(evaluation))
    for spec in group_specs:
        _render_into(index, spec, figures_dir / (spec["key"] + ".png"),
                     figures_dir / (spec["key"] + ".pdf"),
                     {"kind": spec["kind"], "key": spec["key"]})

    _write_json(output_dir / "figures_index.json", index)
    problems = sum(len(item.get("spec_problems") or []) for item in index["figures"])
    return {"index": str(output_dir / "figures_index.json"),
            "rendered": len(index["figures"]), "skipped": len(index["skipped"]),
            "spec_problems": problems, "backend": index["renderer_available"]}


def enrich(records, candidates_dir, fallback_candidates_dir=None):
    """Record del piano + artefatti del candidato (recuperati prima, poi originali)."""
    enriched = []
    for record in records:
        fallback = (Path(fallback_candidates_dir) / record["task"]
                    if fallback_candidates_dir else None)
        candidate = figure_spec.candidate_artifacts(Path(candidates_dir) / record["task"],
                                                    fallback)
        enriched.append({**record, "candidate": candidate})
    return enriched
