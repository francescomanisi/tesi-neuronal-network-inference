"""Pillow-only Italian gallery for the detector comparison pilot."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import rumore_plot as style

from benchmark_core import (
    COMMON_START,
    COMMON_STOP,
    METHOD_LABELS,
    METHODS,
)


COLORS = {
    "v42": style.BLUE,
    "hybrid_drop80": style.RED,
    "poisson_baseline": style.GREEN,
    "poisson_broad": "#8a5b12",
    "variance_hac": "#5b4a8a",
    "official80": style.GRAY,
}
SHORT_LABELS = {
    "v42": "v4.2",
    "hybrid_drop80": "Ibrido80",
    "poisson_baseline": "Pois. base",
    "poisson_broad": "Pois. allarg.",
    "variance_hac": "HAC",
    "official80": "Ufficiale80",
}

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/local/share/fonts/DejaVuSans.ttf",
    "/usr/local/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
)


def _matplotlib_font_paths():
    try:
        import matplotlib
        root = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        return [str(root / "DejaVuSans.ttf")]
    except Exception:
        try:
            import matplotlib
            root = (Path(matplotlib.__file__).parent / "mpl-data"
                    / "fonts" / "ttf")
            return [str(root / "DejaVuSans.ttf")]
        except Exception:
            return []


@lru_cache(maxsize=32)
def _font(size):
    """Scalable font on both Windows and Linux; never rely on PIL default.

    On HPC, DejaVu Sans is normally present either in the system font
    directories or in matplotlib's bundled mpl-data. We never copy or install
    fonts and never modify the frozen rumore_plot source.
    """
    for candidate in list(FONT_CANDIDATES) + _matplotlib_font_paths():
        path = Path(candidate)
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), int(size))
            except OSError:
                continue
    return ImageFont.load_default()


def _axes(draw, box, xlim, ylim, title, xlabel, ylabel=None, x_ticks=True):
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill="white", outline="#aeb9c1", width=1)
    for fraction in np.linspace(0.0, 1.0, 5):
        yvalue = ylim[0] + fraction * (ylim[1] - ylim[0])
        y = y1 - fraction * (y1 - y0)
        draw.line((x0, y, x1, y), fill=style.GRID, width=1)
        draw.text((x0 - 58, y - 9), f"{yvalue:.3g}", font=_font(14),
                  fill=style.MUTED)
    if x_ticks:
        for fraction in np.linspace(0.0, 1.0, 7):
            xvalue = xlim[0] + fraction * (xlim[1] - xlim[0])
            x = x0 + fraction * (x1 - x0)
            draw.line((x, y1, x, y1 + 5), fill=style.MUTED, width=1)
            draw.text((x - 20, y1 + 8), f"{xvalue:.1f}", font=_font(14),
                      fill=style.MUTED)
    if ylabel:
        draw.text((max(5, x0 - 125), y0 - 25), ylabel, font=_font(12),
                  fill=style.MUTED)
    draw.text((x0, y0 - 27), title, font=_font(18), fill=style.INK)
    draw.text(((x0 + x1) / 2 - 40, y1 + 29), xlabel, font=_font(14),
              fill=style.MUTED)


def _xy(box, xlim, ylim, x, y):
    x0, y0, x1, y1 = box
    px = x0 + (np.asarray(x) - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)
    py = y1 - (np.asarray(y) - ylim[0]) / (ylim[1] - ylim[0]) * (y1 - y0)
    return np.column_stack([px, py])


def _line(draw, box, xlim, ylim, x, y, color, width=2, dashed=False):
    points = _xy(box, xlim, ylim, x, y)
    if dashed:
        for index in range(0, max(0, len(points) - 1), 4):
            chunk = points[index:index + 2]
            if len(chunk) == 2:
                draw.line([tuple(chunk[0]), tuple(chunk[1])],
                          fill=color, width=width)
        return
    if len(points) > 1:
        draw.line([tuple(point) for point in points], fill=color, width=width)


def _threshold(draw, box, xlim, ylim, value, label, color=style.RED,
               dashed=False):
    if ylim[1] <= ylim[0]:
        return
    fraction = (value - ylim[0]) / (ylim[1] - ylim[0])
    if 0.0 <= fraction <= 1.0:
        x0, y0, x1, y1 = box
        y = y1 - fraction * (y1 - y0)
        if dashed:
            for start in range(x0, x1, 24):
                draw.line((start, y, min(x1, start + 12), y),
                          fill=color, width=2)
        else:
            draw.line((x0, y, x1, y), fill=color, width=2)
        draw.text((x1 - 250, max(y0, y - 20)), label, font=_font(14),
                  fill=color)


def _interval_marks(draw, box, xlim, ylim, intervals):
    x0, y0, x1, y1 = box
    for start, end in intervals:
        if end < xlim[0] or start > xlim[1]:
            continue
        left = _xy(box, xlim, ylim, start, ylim[0])[0, 0]
        right = _xy(box, xlim, ylim, end, ylim[0])[0, 0]
        draw.line((left, y0, left, y1), fill="#b6d5c5", width=1)
        draw.line((right, y0, right, y1), fill="#b6d5c5", width=1)


def _limits(values, minimum_top=None):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    low = min(0.0, float(finite.min()))
    high = float(finite.max())
    if high <= low:
        high = low + 1.0
    if minimum_top is not None:
        high = max(high, minimum_top)
    return low, high * 1.08 + 1e-9


def _shade_edges(draw, box, xlim, ylim):
    x0, y0, x1, y1 = box
    for left, right in ((xlim[0], COMMON_START), (COMMON_STOP, xlim[1])):
        if right <= left:
            continue
        points = _xy(box, xlim, ylim, [left, right], [ylim[0], ylim[0]])
        draw.rectangle((points[0, 0], y0 + 1, points[1, 0], y1 - 1),
                       fill="#e8e5eb")
    for boundary in (COMMON_START, COMMON_STOP):
        if xlim[0] <= boundary <= xlim[1]:
            x = _xy(box, xlim, ylim, boundary, ylim[0])[0, 0]
            for start in range(y0 + 3, y1 - 3, 12):
                draw.line((x, start, x, min(y1 - 3, start + 6)),
                          fill="#9a8fae", width=1)


def _panel(draw, box, xlim, ylim, title, ylabel):
    _axes(draw, box, xlim, ylim, title, "Tempo (s)", ylabel)
    _shade_edges(draw, box, xlim, ylim)


def _marker_rows(draw, box, xlim, rows, labels=True):
    x0, y0, x1, y1 = box
    n = len(rows)
    draw.rectangle(box, fill="white", outline="#aeb9c1", width=1)
    for index in range(n + 1):
        y = y1 - index * (y1 - y0) / n
        draw.line((x0, y, x1, y), fill="#e6ebef", width=1)
    for boundary in (COMMON_START, COMMON_STOP):
        if xlim[0] <= boundary <= xlim[1]:
            x = _xy(box, xlim, (-0.5, n - 0.5), boundary, 0)[0, 0]
            for start in range(y0 + 3, y1 - 3, 12):
                draw.line((x, start, x, min(y1 - 3, start + 6)),
                          fill="#b3a8c4", width=1)
    for fraction in np.linspace(0.0, 1.0, 7):
        xvalue = xlim[0] + fraction * (xlim[1] - xlim[0])
        x = x0 + fraction * (x1 - x0)
        draw.line((x, y1, x, y1 + 5), fill=style.MUTED, width=1)
        draw.text((x - 20, y1 + 8), f"{xvalue:.1f}",
                  font=_font(14), fill=style.MUTED)
    draw.text((x0, y0 - 27),
              "Marcatori per metodo (stessi spike, maschera comune)",
              font=_font(18), fill=style.INK)
    draw.text(((x0 + x1) / 2 - 40, y1 + 29), "Tempo (s)",
              font=_font(14), fill=style.MUTED)
    for index, row in enumerate(rows):
        method = row["method"]
        yvalue = n - 1 - index
        color = COLORS.get(method, style.INK)
        ypixel = _xy(box, xlim, (-0.5, n - 0.5), xlim[0], yvalue)[0, 1]
        if labels:
            draw.text((8, ypixel - 9), SHORT_LABELS.get(method, row["label"]),
                      font=_font(13), fill=color)
        status = row.get("status")
        if status == "complete":
            times = [float(t) for t in row.get("times", [])]
            for time in times:
                if not (xlim[0] <= time <= xlim[1]):
                    continue
                px, py = _xy(box, xlim, (-0.5, n - 0.5), time, yvalue)[0]
                draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color)
            draw.text((x1 - 150, ypixel - 9),
                "n=%d" % len(times), font=_font(12), fill=color)
        elif status == "pending":
            draw.text((x0 + 12, ypixel - 9),
                "PENDENTE HPC: " + row.get("reason", ""),
                font=_font(12), fill="#8a5b12")
        elif status == "error":
            draw.text((x0 + 12, ypixel - 9),
                "ERRORE: " + row.get("reason", ""),
                font=_font(12), fill=style.RED)
        else:
            draw.text((x0 + 12, ypixel - 9),
                "non disponibile: " + row.get("reason", ""),
                font=_font(12), fill=style.MUTED)


def render_case(path, title, provenance, counts, denoised, poisson_profile,
                variance_profile, thresholds, rows, truth, lo, hi,
                occupancy=None, detail=False, footer_note=""):
    counts = np.asarray(counts, float)
    denoised = np.asarray(denoised, float)
    poisson_profile = np.asarray(poisson_profile, float)
    variance_profile = np.asarray(variance_profile, float)
    time = (np.arange(counts.size) + 0.5) * 0.1
    visible = (time >= lo) & (time < hi)
    xlim = (float(lo), float(hi))
    height = 1410 if detail else 1210
    image = Image.new("RGB", (1500, height), "#f6f8fa")
    draw = ImageDraw.Draw(image)
    draw.text((55, 20), title, font=_font(24), fill=style.INK)
    draw.text((55, 52), provenance, font=_font(14), fill=style.MUTED)
    draw.text((55, 74), "Stessi spike e tempi per tutti i metodi. " + footer_note,
              font=_font(13), fill=style.MUTED)

    count_box = (150, 135, 1450, 335)
    count_limits = _limits(np.r_[counts[visible], denoised[visible]],
                                 minimum_top=1.0)
    _panel(draw, count_box, xlim, count_limits,
           "Conteggi grezzi aggregati (grigio) e stima Haar (arancio, solo visualizzazione)",
           "conteggi/0.1 s")
    _line(draw, count_box, xlim, count_limits, time[visible],
                counts[visible], "#a6b1ba", 1)
    _line(draw, count_box, xlim, count_limits, time[visible],
                denoised[visible], style.ORANGE, 2, dashed=True)
    _interval_marks(draw, count_box, xlim, count_limits,
                          [(max(a, lo), min(b, hi)) for a, b in truth
                           if a < hi and b > lo])
    draw.text((880, 108), "arancio: intensita Haar; NON usata come conteggi Poisson",
              font=_font(12), fill=style.MUTED)

    poisson_box = (150, 405, 1450, 590)
    poisson_limits = _limits(poisson_profile[visible],
                                   minimum_top=thresholds["poisson_baseline"] * 1.25)
    _panel(draw, poisson_box, xlim, poisson_limits,
           "Evidenza Poisson (aggregato): massimo per centro finestra",
           "deviance")
    _line(draw, poisson_box, xlim, poisson_limits,
                time[visible], poisson_profile[visible], style.GREEN, 2)
    _threshold(draw, poisson_box, xlim, poisson_limits,
                     thresholds["poisson_baseline"],
                     "base %.2f" % thresholds["poisson_baseline"],
                     color="#8a5b12", dashed=True)
    if thresholds["poisson_broad"] <= poisson_limits[1]:
        _threshold(draw, poisson_box, xlim, poisson_limits,
                         thresholds["poisson_broad"],
                         "allargata %.2f" % thresholds["poisson_broad"])
    else:
        draw.text((880, 378),
                  "soglia allargata %.2f fuori scala" % thresholds["poisson_broad"],
                  font=_font(12), fill="#8a5b12")

    variance_box = (150, 660, 1450, 830)
    variance_limits = _limits(
        variance_profile[visible],
        minimum_top=thresholds["variance_hac"] * 1.25)
    _panel(draw, variance_box, xlim, variance_limits,
           "Evidenza varianza-media con HAC Bartlett 0.5 s",
           "z")
    _line(draw, variance_box, xlim, variance_limits,
                time[visible], variance_profile[visible], "#5b4a8a", 2)
    _threshold(draw, variance_box, xlim, variance_limits,
                     thresholds["variance_hac"],
                     "soglia %.2f" % thresholds["variance_hac"])

    marker_box = (150, 900, 1450, 1040)
    _marker_rows(draw, marker_box, xlim, rows)

    if detail and occupancy is not None:
        raster_box = (150, 1110, 1450, 1290)
        matrix = np.asarray(occupancy)
        a = max(0, int(round(lo / 0.1)))
        b = min(matrix.shape[1], int(round(hi / 0.1)))
        draw.rectangle(raster_box, fill="white", outline="#aeb9c1", width=1)
        total_rows = max(1, matrix.shape[0])
        for row_index in range(total_rows):
            values = matrix[row_index, a:b]
            ys = _xy(raster_box, xlim, (0, total_rows),
                           np.arange(a, b) * 0.1 + 0.05,
                           np.full(b - a, total_rows - row_index - 0.5))[:, 1]
            hit = np.flatnonzero(values > 0)
            for index in hit:
                draw.point((raster_box[0] + (a + index + 0.5) / (b - a)
                            * (raster_box[2] - raster_box[0]), ys[index]),
                           fill="#4b5b66")
        _shade_edges(draw, raster_box, xlim, (0, total_rows))
        draw.rectangle(raster_box, outline="#aeb9c1", width=1)
        draw.text((150, 1082),
                  "Occupazione nativa: canali con almeno uno spike nel bin",
                  font=_font(16), fill=style.INK)
        draw.text((60, 1300),
                  "Bordo grigio = non testabile (prima di 5.25 s o dopo 114.75 s).",
                  font=_font(13), fill=style.MUTED)
    else:
        draw.text((60, 1090),
                  "Bordo grigio = non testabile (prima di 5.25 s o dopo 114.75 s).",
                  font=_font(13), fill=style.MUTED)

    draw.text((60, height - 80),
              "Copertura comune [5.25, 114.75) s; tolleranza 0.2 s; "
              "abbinamento uno-a-uno di cardinalita massima.",
              font=_font(13), fill=style.MUTED)
    draw.text((60, height - 52),
              "v4.2: falsi picchi/min nominali; Poisson: alpha ANY-flag per "
              "120 s. Punti operativi diversi, nessuna potenza uguale a "
              "specificita uguale.",
              font=_font(13), fill=style.MUTED)
    draw.text((60, height - 24),
              "I conteggi non sono accuratezza biologica; i centri sono "
              "massimi di evidenza, non picchi fisiologici.",
              font=_font(13), fill=style.MUTED)
    image.save(path)
    return path


def rows_from_local(results, reasons):
    rows = []
    for method in METHODS:
        if method in results and results[method].get("status") == "complete":
            rows.append(dict(method=method, label=METHOD_LABELS[method],
                             status="complete",
                             times=[event["representative_s"]
                                    for event in results[method]["candidates"]]))
        else:
            rows.append(dict(method=method, label=METHOD_LABELS[method],
                             status="pending", reason=reasons.get(method, "")))
    return rows

