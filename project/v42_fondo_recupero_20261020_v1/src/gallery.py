"""Pillow-only Italian gallery for the recovery pilot."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import rumore_plot as style
from metrics import METHOD_LABELS


COLORS = {
    "v41": style.BLUE,
    "v42": style.RED,
    "hybrid_drop80": "#8a5b12",
    "official80": style.GRAY,
    "v42_guard": "#2d7a56",
    "v42_recover": "#c24e27",
    "v42_guard_recover": "#176f9b",
    "v42_guard_recover_split": "#5b4a8a",
    "standalone_recovery": "#7b5b1e",
    "poisson_baseline": "#278b9b",
}
SHORT = {
    "v41": "v4.1",
    "v42": "v4.2 conteggio",
    "hybrid_drop80": "ibrido80",
    "official80": "ufficiale80",
    "v42_guard": "v42 guardia",
    "v42_recover": "v42 recupero",
    "v42_guard_recover": "guardia+recupero",
    "v42_guard_recover_split": "guardia+rec+split",
    "standalone_recovery": "recupero isolato",
    "poisson_baseline": "Poisson base",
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


def _matplotlib_paths():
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
    for candidate in list(FONT_CANDIDATES) + _matplotlib_paths():
        path = Path(candidate)
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), int(size))
            except OSError:
                continue
    return ImageFont.load_default()


def _xy(box, xlim, ylim, x, y):
    x0, y0, x1, y1 = box
    px = x0 + (np.asarray(x) - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)
    py = y1 - (np.asarray(y) - ylim[0]) / (ylim[1] - ylim[0]) * (y1 - y0)
    return np.column_stack([px, py])


def _axes(draw, box, xlim, ylim, title, ylabel, xlabel="Tempo (s)"):
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill="white", outline="#aeb9c1", width=1)
    for fraction in np.linspace(0, 1, 5):
        yvalue = ylim[0] + fraction * (ylim[1] - ylim[0])
        y = y1 - fraction * (y1 - y0)
        draw.line((x0, y, x1, y), fill=style.GRID, width=1)
        draw.text((x0 - 60, y - 9), f"{yvalue:.3g}", font=_font(13),
                  fill=style.MUTED)
    for fraction in np.linspace(0, 1, 7):
        xvalue = xlim[0] + fraction * (xlim[1] - xlim[0])
        x = x0 + fraction * (x1 - x0)
        draw.line((x, y1, x, y1 + 5), fill=style.MUTED, width=1)
        draw.text((x - 20, y1 + 8), f"{xvalue:.1f}", font=_font(13),
                  fill=style.MUTED)
    draw.text((x0, y0 - 27), title, font=_font(17), fill=style.INK)
    draw.text((max(5, x0 - 125), y0 - 25), ylabel, font=_font(12),
              fill=style.MUTED)
    draw.text(((x0 + x1) / 2 - 40, y1 + 28), xlabel, font=_font(13),
              fill=style.MUTED)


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


def _threshold(draw, box, xlim, ylim, value, label):
    if not (ylim[0] <= value <= ylim[1]):
        return
    x0, y0, x1, y1 = box
    y = y1 - (value - ylim[0]) / (ylim[1] - ylim[0]) * (y1 - y0)
    draw.line((x0, y, x1, y), fill=style.RED, width=2)
    draw.text((x1 - 220, max(y0, y - 19)), label, font=_font(13),
              fill=style.RED)


def _shade(draw, box, xlim, ylim):
    x0, y0, x1, y1 = box
    for left, right in ((xlim[0], 8.0), (112.0, xlim[1])):
        if right <= left:
            continue
        points = _xy(box, xlim, ylim, [left, right], [ylim[0], ylim[0]])
        draw.rectangle((points[0, 0], y0 + 1, points[1, 0], y1 - 1),
                       fill="#e8e5eb")
    for boundary in (8.0, 112.0):
        if xlim[0] <= boundary <= xlim[1]:
            x = _xy(box, xlim, ylim, boundary, ylim[0])[0, 0]
            for start in range(y0 + 3, y1 - 3, 12):
                draw.line((x, start, x, min(y1 - 3, start + 6)),
                          fill="#9a8fae", width=1)


def _row_panel(draw, box, xlim, rows):
    x0, y0, x1, y1 = box
    n = len(rows)
    draw.rectangle(box, fill="white", outline="#aeb9c1", width=1)
    for index in range(n + 1):
        y = y1 - index * (y1 - y0) / n
        draw.line((x0, y, x1, y), fill="#e6ebef", width=1)
    for boundary in (8.0, 112.0):
        if xlim[0] <= boundary <= xlim[1]:
            x = _xy(box, xlim, (-.5, n - .5), boundary, 0)[0, 0]
            for start in range(y0 + 3, y1 - 3, 12):
                draw.line((x, start, x, min(y1 - 3, start + 6)),
                          fill="#b3a8c4", width=1)
    draw.text((x0, y0 - 27),
              "Marcatori per braccio (stessi spike, maschera [8,112) s)",
              font=_font(17), fill=style.INK)
    for fraction in np.linspace(0, 1, 7):
        xvalue = xlim[0] + fraction * (xlim[1] - xlim[0])
        x = x0 + fraction * (x1 - x0)
        draw.line((x, y1, x, y1 + 5), fill=style.MUTED, width=1)
        draw.text((x - 20, y1 + 8), f"{xvalue:.1f}", font=_font(13),
                  fill=style.MUTED)
    draw.text(((x0 + x1) / 2 - 40, y1 + 28), "Tempo (s)",
              font=_font(13), fill=style.MUTED)
    for index, row in enumerate(rows):
        yvalue = n - 1 - index
        ypixel = _xy(box, xlim, (-.5, n - .5), xlim[0], yvalue)[0, 1]
        status = row.get("status")
        label = (row.get("label") if status == "reference" else None)
        if label is None:
            label = SHORT.get(row["method"], METHOD_LABELS.get(
                row["method"], row["method"]))
        draw.text((8, ypixel - 9), label,
                  font=_font(13), fill=COLORS.get(row["method"], style.INK))
        if status in ("complete", "reference"):
            times = row.get("times", [])
            for time in times:
                if xlim[0] <= time <= xlim[1]:
                    px, py = _xy(box, xlim, (-.5, n - .5), time, yvalue)[0]
                    if status == "reference":
                        draw.ellipse((px - 5, py - 5, px + 5, py + 5),
                                     outline=style.GRAY, width=2)
                    else:
                        draw.ellipse((px - 4, py - 4, px + 4, py + 4),
                                     fill=COLORS.get(row["method"], style.INK))
            draw.text((x1 - 150, ypixel - 9), "n(intera)=%d" % len(times),
                      font=_font(12),
                      fill=COLORS.get(row["method"], style.INK))
        elif status == "pending":
            draw.text((x0 + 12, ypixel - 9),
                      "PENDENTE: " + row.get("reason", ""),
                      font=_font(12), fill="#8a5b12")
        elif status == "error":
            draw.text((x0 + 12, ypixel - 9),
                      "ERRORE: " + row.get("reason", ""),
                      font=_font(12), fill=style.RED)
        else:
            draw.text((x0 + 12, ypixel - 9),
                      "non disponibile: " + row.get("reason", ""),
                      font=_font(12), fill=style.MUTED)


def _max_profile(scan, key):
    profile = np.zeros(scan["counts"].size)
    for row in scan["widths"]:
        if key not in row:
            continue
        centers = np.clip(np.round(row["centers_s"] / 0.1).astype(int),
                          0, profile.size - 1)
        np.maximum.at(profile, centers, row[key])
    return profile


def render_case(path, title, provenance, aggregate, occupancy, robust_scan,
                recovery_scan, q, rows, truth, lo, hi, detail=False,
                footer_note=""):
    aggregate = np.asarray(aggregate, float)
    occupancy = None if occupancy is None else np.asarray(occupancy)
    time = (np.arange(aggregate.size) + .5) * .1
    visible = (time >= lo) & (time < hi)
    xlim = (float(lo), float(hi))
    height = 1480 if detail else 1280
    image = Image.new("RGB", (1500, height), "#f6f8fa")
    draw = ImageDraw.Draw(image)
    draw.text((55, 20), title, font=_font(23), fill=style.INK)
    draw.text((55, 53), provenance, font=_font(13), fill=style.MUTED)
    draw.text((55, 74), footer_note, font=_font(12), fill=style.MUTED)

    count_box = (150, 130, 1450, 320)
    count_limits = (0, max(1.0, float(aggregate[visible].max()) * 1.12))
    _axes(draw, count_box, xlim, count_limits,
          "Conteggi grezzi (grigio); canali attivi (blu, scala propria normalizzata)",
          "conteggi/bin")
    _shade(draw, count_box, xlim, count_limits)
    _line(draw, count_box, xlim, count_limits, time[visible],
          aggregate[visible], "#a6b1ba", 1)
    if occupancy is not None:
        occ = ((occupancy[:, visible] > 0).sum(axis=0)
               if occupancy.ndim == 2 else occupancy[visible])
        blue_limits = count_limits
        _line(draw, count_box, xlim, blue_limits, time[visible],
              np.asarray(occ, float) * count_limits[1]
              / max(1.0, float(np.max(occ))), style.BLUE, 1, dashed=True)
    for start, end in truth:
        if start < hi and end > lo:
            left = _xy(count_box, xlim, count_limits, max(start, lo), 0)[0, 0]
            right = _xy(count_box, xlim, count_limits, min(end, hi), 0)[0, 0]
            draw.line((left, count_box[1] + 2, left, count_box[3] - 2),
                      fill="#49a36d", width=1)
            draw.line((right, count_box[1] + 2, right, count_box[3] - 2),
                      fill="#49a36d", width=1)

    robust_box = (150, 390, 1450, 565)
    robust_profile = _max_profile(robust_scan, "r")
    robust_limits = (0, max(float(q) * 1.35,
                            float(robust_profile[visible].max()) * 1.05))
    _axes(draw, robust_box, xlim, robust_limits,
          "Score R robusto al fondo (max su 8 larghezze)",
          "R studentizzato")
    _shade(draw, robust_box, xlim, robust_limits)
    _line(draw, robust_box, xlim, robust_limits, time[visible],
          robust_profile[visible], style.GREEN, 2)
    _threshold(draw, robust_box, xlim, robust_limits, q,
               "q congelata %.3f" % q)

    poisson_box = (150, 635, 1450, 805)
    poisson_profile = _max_profile(recovery_scan, "poisson")
    poisson_limits = (0, max(16.74731110491667 * 1.3,
                             float(poisson_profile[visible].max()) * 1.05))
    _axes(draw, poisson_box, xlim, poisson_limits,
          "Deviance Poisson (profilo massimo; accettazione sulla stessa finestra di R)",
          "deviance")
    _shade(draw, poisson_box, xlim, poisson_limits)
    _line(draw, poisson_box, xlim, poisson_limits, time[visible],
          poisson_profile[visible], style.BLUE, 2)
    _threshold(draw, poisson_box, xlim, poisson_limits,
               16.74731110491667, "cutoff Poisson 16.747")

    row_box = (150, 825, 1450, 1105)
    _row_panel(draw, row_box, xlim, rows)
    if detail and occupancy is not None:
        raster_box = (150, 1180, 1450, 1360)
        a = max(0, int(round(lo / .1)))
        b = min(occupancy.shape[1], int(round(hi / .1)))
        draw.rectangle(raster_box, fill="white", outline="#aeb9c1", width=1)
        nrows = occupancy.shape[0]
        for row_index in range(nrows):
            vals = occupancy[row_index, a:b]
            hit = np.flatnonzero(vals > 0)
            for index in hit:
                px = raster_box[0] + (index + .5) / max(1, b - a) * (
                    raster_box[2] - raster_box[0])
                py = raster_box[3] - (nrows - row_index - .5) / nrows * (
                    raster_box[3] - raster_box[1])
                ix, iy = int(px), int(py)
                draw.rectangle((ix, iy, ix + 1, iy + 1),
                               fill="#4b5b66")
        _shade(draw, raster_box, xlim, (0, nrows))
        draw.rectangle(raster_box, outline="#aeb9c1", width=1)
        draw.text((150, 1153),
                  "Occupazione nativa (canali con almeno uno spike nel bin)",
                  font=_font(15), fill=style.INK)
        draw.text((60, 1370),
                  "Bordo grigio = non testabile (prima di 8 s o dopo 112 s).",
                  font=_font(12), fill=style.MUTED)
    else:
        draw.text((60, 1160),
                  "Bordo grigio = non testabile (prima di 8 s o dopo 112 s).",
                  font=_font(12), fill=style.MUTED)
    draw.text((60, height - 70),
              "Picco v4.2 = massimo di occupazione/rate aggregato del detector; "
              "una eventuale ancora AutoMIND è una vista separata.",
              font=_font(12), fill=style.MUTED)
    draw.text((60, height - 46),
              "Il recupero breve non dimostra sincronia di rete; i tag "
              "monocanale/multicanale sono descrittivi.",
              font=_font(12), fill=style.MUTED)
    draw.text((60, height - 22),
              "Haar non e usata; la soglia R e una calibrazione empirica "
              "specifica, non un p-value universale.",
              font=_font(12), fill=style.MUTED)
    image.save(path)
    return path


def render_pending(path, title, lines):
    image = Image.new("RGB", (1500, 420), "#f6f8fa")
    draw = ImageDraw.Draw(image)
    draw.text((55, 28), title, font=_font(24), fill=style.INK)
    y = 85
    for line in lines:
        draw.text((55, y), line, font=_font(16), fill=style.MUTED)
        y += 34
    image.save(path)
    return path

