"""Pillow-only figures for the Italian gallery."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


INK = "#1f2b33"
MUTED = "#61727d"
GRID = "#dce3e8"
BLUE = "#176f9b"
ORANGE = "#c24e27"
GREEN = "#2d7a56"
GRAY = "#89969f"
RED = "#a83227"


def _font(size):
    for path in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _axes(draw, box, xlim, ylim, title, xlabel, ylabel=None, x_ticks=True):
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill="white", outline="#aeb9c1", width=1)
    for fraction in np.linspace(0.0, 1.0, 5):
        yvalue = ylim[0] + fraction * (ylim[1] - ylim[0])
        y = y1 - fraction * (y1 - y0)
        draw.line((x0, y, x1, y), fill=GRID, width=1)
        draw.text((x0 - 58, y - 9), f"{yvalue:.3g}", font=_font(14), fill=MUTED)
    if x_ticks:
        for fraction in np.linspace(0.0, 1.0, 7):
            xvalue = xlim[0] + fraction * (xlim[1] - xlim[0])
            x = x0 + fraction * (x1 - x0)
            draw.line((x, y1, x, y1 + 5), fill=MUTED, width=1)
            draw.text((x - 20, y1 + 8), f"{xvalue:.1f}", font=_font(14), fill=MUTED)
    if ylabel:
        draw.text((max(5, x0 - 125), y0 - 25), ylabel, font=_font(12), fill=MUTED)
    draw.text((x0, y0 - 27), title, font=_font(18), fill=INK)
    draw.text(((x0 + x1) / 2 - 40, y1 + 29), xlabel, font=_font(14), fill=MUTED)


def _xy(box, xlim, ylim, x, y):
    x0, y0, x1, y1 = box
    px = x0 + (np.asarray(x) - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)
    py = y1 - (np.asarray(y) - ylim[0]) / (ylim[1] - ylim[0]) * (y1 - y0)
    return np.column_stack([px, py])


def _line(draw, box, xlim, ylim, x, y, color, width=2, dashed=False):
    points = _xy(box, xlim, ylim, x, y)
    if dashed:
        for index in range(0, max(0, len(points) - 1), 4):
            chunk = points[index : index + 2]
            if len(chunk) == 2:
                draw.line([tuple(chunk[0]), tuple(chunk[1])], fill=color, width=width)
        return
    if len(points) > 1:
        draw.line([tuple(point) for point in points], fill=color, width=width)


def _threshold(draw, box, xlim, ylim, value, label, color=RED, dashed=False):
    if ylim[1] <= ylim[0]:
        return
    fraction = (value - ylim[0]) / (ylim[1] - ylim[0])
    if 0.0 <= fraction <= 1.0:
        x0, y0, x1, y1 = box
        y = y1 - fraction * (y1 - y0)
        if dashed:
            for start in range(x0, x1, 24):
                draw.line((start, y, min(x1, start + 12), y), fill=color, width=2)
        else:
            draw.line((x0, y, x1, y), fill=color, width=2)
        draw.text((x1 - 250, max(y0, y - 20)), label, font=_font(14), fill=color)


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


def real_panel(
    path,
    title,
    counts,
    moving,
    denoised,
    poisson_profile,
    variance_profile,
    poisson_cutoff,
    poisson_baseline_cutoff,
    variance_cutoff,
    best_poisson,
    best_variance,
    dt=0.1,
):
    time = (np.arange(counts.size) + 0.5) * dt
    image = Image.new("RGB", (1500, 1220), "#f6f8fa")
    draw = ImageDraw.Draw(image)
    draw.text((60, 22), title, font=_font(25), fill=INK)
    draw.text(
        (60, 54),
        "Primi 120 s; conteggi aggregati da spike. Soglie calibrate su tutta la scansione, non su singoli picchi.",
        font=_font(15),
        fill=MUTED,
    )
    boxes = [
        (150, 112, 1450, 342),
        (150, 415, 1450, 622),
        (150, 690, 1450, 905),
        (150, 975, 1450, 1160),
    ]
    raw_limits = _limits(np.r_[counts, moving], minimum_top=1.0)
    _axes(
        draw,
        boxes[0],
        (0.0, counts.size * dt),
        raw_limits,
        "Conteggi grezzi (grigio) e media mobile fissa 1 s (blu)",
        "Tempo (s)",
        "conteggi/0.1 s",
    )
    _line(draw, boxes[0], (0.0, counts.size * dt), raw_limits, time, counts, GRAY, 1)
    _line(draw, boxes[0], (0.0, counts.size * dt), raw_limits, time, moving, BLUE, 2)

    intensity_limits = _limits(np.r_[counts, moving, denoised], minimum_top=1.0)
    _axes(
        draw,
        boxes[1],
        (0.0, counts.size * dt),
        intensity_limits,
        "Intensità ricostruita: conteggi grezzi, media mobile, Anscombe-Haar",
        "Tempo (s)",
        "intensità/bin",
    )
    _line(
        draw,
        boxes[1],
        (0.0, counts.size * dt),
        intensity_limits,
        time,
        counts,
        "#c3ccd2",
        1,
    )
    _line(
        draw,
        boxes[1],
        (0.0, counts.size * dt),
        intensity_limits,
        time,
        moving,
        BLUE,
        2,
    )
    _line(
        draw,
        boxes[1],
        (0.0, counts.size * dt),
        intensity_limits,
        time,
        denoised,
        ORANGE,
        2,
    )
    draw.text((880, 385), "blu: media mobile    arancio: Anscombe-Haar", font=_font(13), fill=MUTED)

    poisson_limits = _limits(poisson_profile, minimum_top=poisson_cutoff * 1.25)
    _axes(
        draw,
        boxes[2],
        (0.0, counts.size * dt),
        poisson_limits,
        "Evidenza Poisson locale: massimo deviance per centro finestra",
        "Tempo (s)",
        "deviance",
    )
    _line(
        draw,
        boxes[2],
        (0.0, counts.size * dt),
        poisson_limits,
        time,
        poisson_profile,
        BLUE,
        2,
    )
    _threshold(
        draw,
        boxes[2],
        (0.0, counts.size * dt),
        poisson_limits,
        poisson_baseline_cutoff,
        f"base Poisson = {poisson_baseline_cutoff:.2f}",
        color="#8a5b12",
        dashed=True,
    )
    _threshold(
        draw,
        boxes[2],
        (0.0, counts.size * dt),
        poisson_limits,
        poisson_cutoff,
        f"soglia = {poisson_cutoff:.2f}",
    )
    if best_poisson:
        _interval_marks(
            draw,
            boxes[2],
            (0.0, counts.size * dt),
            poisson_limits,
            [(best_poisson["start_s"], best_poisson["end_s"])],
        )

    variance_limits = _limits(variance_profile, minimum_top=variance_cutoff * 1.25)
    _axes(
        draw,
        boxes[3],
        (0.0, counts.size * dt),
        variance_limits,
        "Evidenza varianza-media locale: z con HAC Bartlett entro 0.5 s",
        "Tempo (s)",
        "z",
    )
    _line(
        draw,
        boxes[3],
        (0.0, counts.size * dt),
        variance_limits,
        time,
        variance_profile,
        GREEN,
        2,
    )
    _threshold(
        draw,
        boxes[3],
        (0.0, counts.size * dt),
        variance_limits,
        variance_cutoff,
        f"soglia = {variance_cutoff:.2f}",
    )
    if best_variance:
        _interval_marks(
            draw,
            boxes[3],
            (0.0, counts.size * dt),
            variance_limits,
            [(best_variance["start_s"], best_variance["end_s"])],
        )
    draw.text(
        (60, 1188),
        "Le linee verticali verdi indicano la finestra di punteggio massimo, non una segmentazione validata.",
        font=_font(13),
        fill=MUTED,
    )
    image.save(path)
    return path


def case_panel(
    path,
    title,
    subtitle,
    counts,
    poisson_profile,
    variance_profile,
    poisson_cutoff,
    poisson_baseline_cutoff,
    variance_cutoff,
    intervals,
    dt=0.1,
):
    time = (np.arange(counts.size) + 0.5) * dt
    xlim = (0.0, counts.size * dt)
    image = Image.new("RGB", (1450, 940), "#f6f8fa")
    draw = ImageDraw.Draw(image)
    draw.text((55, 20), title, font=_font(24), fill=INK)
    draw.text((55, 53), subtitle, font=_font(14), fill=MUTED)
    boxes = [(130, 105, 1400, 360), (130, 430, 1400, 650), (130, 715, 1400, 900)]
    count_limits = _limits(counts, minimum_top=1.0)
    _axes(draw, boxes[0], xlim, count_limits, "Conteggi aggregati", "Tempo (s)", "conteggi/bin")
    _line(draw, boxes[0], xlim, count_limits, time, counts, GRAY, 1)
    _interval_marks(draw, boxes[0], xlim, count_limits, intervals)

    poisson_limits = _limits(poisson_profile, minimum_top=poisson_cutoff * 1.25)
    _axes(
        draw,
        boxes[1],
        xlim,
        poisson_limits,
        "Poisson calibrato",
        "Tempo (s)",
        "deviance",
    )
    _line(draw, boxes[1], xlim, poisson_limits, time, poisson_profile, BLUE, 2)
    _threshold(
        draw,
        boxes[1],
        xlim,
        poisson_limits,
        poisson_baseline_cutoff,
        f"base {poisson_baseline_cutoff:.2f}",
        color="#8a5b12",
        dashed=True,
    )
    _threshold(draw, boxes[1], xlim, poisson_limits, poisson_cutoff, f"{poisson_cutoff:.2f}")

    variance_limits = _limits(variance_profile, minimum_top=variance_cutoff * 1.25)
    _axes(
        draw,
        boxes[2],
        xlim,
        variance_limits,
        "Varianza-media con HAC",
        "Tempo (s)",
        "z",
    )
    _line(draw, boxes[2], xlim, variance_limits, time, variance_profile, GREEN, 2)
    _threshold(
        draw,
        boxes[2],
        xlim,
        variance_limits,
        variance_cutoff,
        f"{variance_cutoff:.2f}",
    )
    image.save(path)
    return path


def denoise_panel(
    path,
    title,
    truth,
    counts,
    moving,
    denoised,
    metrics,
    start_s,
    end_s,
    dt=0.1,
):
    truth = np.asarray(truth, dtype=float)
    counts = np.asarray(counts, dtype=float)
    moving = np.asarray(moving, dtype=float)
    denoised = np.asarray(denoised, dtype=float)
    start = max(0, int(round(start_s / dt)))
    end = min(counts.size, int(round(end_s / dt)))
    time = (np.arange(counts.size) + 0.5) * dt
    sl = slice(start, end)
    xlim = (time[sl][0], time[sl][-1])
    values = np.r_[truth[sl], counts[sl], moving[sl], denoised[sl]]
    ylim = _limits(values, minimum_top=1.0)
    image = Image.new("RGB", (1500, 860), "#f6f8fa")
    draw = ImageDraw.Draw(image)
    draw.text((55, 20), title, font=_font(23), fill=INK)
    draw.text(
        (55, 53),
        "Verità latente, un replicato Poisson, media mobile fissa e Anscombe-Haar. Le metriche sono su 100 replicati.",
        font=_font(14),
        fill=MUTED,
    )
    box = (140, 155, 1450, 650)
    _axes(draw, box, xlim, ylim, "Ricostruzione attorno all'evento", "Tempo (s)", "intensità/bin")
    _line(draw, box, xlim, ylim, time[sl], truth[sl], INK, 2, dashed=True)
    _line(draw, box, xlim, ylim, time[sl], counts[sl], "#c3ccd2", 1)
    _line(draw, box, xlim, ylim, time[sl], moving[sl], BLUE, 2)
    _line(draw, box, xlim, ylim, time[sl], denoised[sl], ORANGE, 2)
    draw.text((180, 80), "nero tratteggiato: verità   grigio: grezzo   blu: media mobile   arancio: Anscombe-Haar", font=_font(13), fill=MUTED)
    lines = []
    for method in ("raw", "moving_average", "anscombe_haar"):
        row = metrics[method]
        rmse = row["rmse"]["mean"]
        bias = row["bias"]["mean"]
        peak = row["peak_ratio"]["mean"]
        integrated = row["integrated_excess_ratio"]["mean"]
        lines.append(
            f"{method}: RMSE={_fmt(rmse)}  bias={_fmt(bias)}  "
            f"picco={_fmt(peak)}  eccesso integrato={_fmt(integrated)}"
        )
    for index, line in enumerate(lines):
        draw.text((155, 690 + 32 * index), line, font=_font(15), fill=INK)
    draw.text(
        (155, 800),
        "Rapporti di picco e di eccesso = 1: preservazione; sotto 1: attenuazione. RMSE in conteggi/bin.",
        font=_font(13),
        fill=MUTED,
    )
    image.save(path)
    return path


def _fmt(value):
    if value is None or not np.isfinite(value):
        return "n/d"
    return f"{value:.3f}"


def subtraction_panel(path, control):
    image = Image.new("RGB", (1200, 720), "#f6f8fa")
    draw = ImageDraw.Draw(image)
    draw.text((55, 20), "Controllo negativo: sottrazione indipendente e centratura", font=_font(23), fill=INK)
    draw.text(
        (55, 54),
        "La sottrazione di un Poisson indipendente aumenta la varianza; togliere solo la media non la riduce.",
        font=_font(14),
        fill=MUTED,
    )
    labels = ["grezzo C", "C - E[P]", "C - P indip."]
    values = [
        control["raw_variance"],
        control["mean_centered_variance"],
        control["independent_subtraction_variance"],
    ]
    maximum = max(values) * 1.15
    box = (150, 130, 1120, 560)
    _axes(
        draw,
        box,
        (-0.6, 2.6),
        (0.0, maximum),
        "Varianza campionaria",
        "trasformazione",
        x_ticks=False,
    )
    colors = [GRAY, BLUE, ORANGE]
    for index, (label, value, color) in enumerate(zip(labels, values, colors)):
        left = _xy(box, (-0.6, 2.6), (0.0, maximum), index - 0.28, 0.0)[0, 0]
        right = _xy(box, (-0.6, 2.6), (0.0, maximum), index + 0.28, 0.0)[0, 0]
        top = _xy(box, (-0.6, 2.6), (0.0, maximum), index, value)[0, 1]
        draw.rectangle((left, top, right, box[3]), fill=color)
        draw.text((left + 18, top - 24), f"{value:.2f}", font=_font(15), fill=INK)
        draw.text((left - 10, box[3] + 12), label, font=_font(14), fill=INK)
    draw.text(
        (150, 630),
        f"Media di max(C-P,0) = {control['mean_clipped_difference']:.3f}; "
        f"frazione negativa = {control['clipped_fraction']:.3f}. "
        "Il clipping non elimina il rumore: lo rende asimmetrico.",
        font=_font(14),
        fill=INK,
    )
    image.save(path)
    return path


def hpc_crop_panel(
    path,
    title,
    counts,
    moving,
    denoised,
    poisson_profile,
    variance_profile,
    poisson_baseline_cutoff,
    poisson_broad_cutoff,
    variance_cutoff,
    best_poisson,
    best_variance,
    crop_start_s,
    target_zoom_s,
    dt=0.1,
):
    """Plot a 120 s crop with absolute source times and a target zoom.

    The title/subtitle supplied by the caller must identify synthetic fixtures.
    """
    counts = np.asarray(counts, dtype=float)
    moving = np.asarray(moving, dtype=float)
    denoised = np.asarray(denoised, dtype=float)
    time = crop_start_s + (np.arange(counts.size) + 0.5) * dt
    image = Image.new("RGB", (1500, 1280), "#f6f8fa")
    draw = ImageDraw.Draw(image)
    draw.text((55, 20), title, font=_font(24), fill=INK)
    draw.text(
        (55, 53),
        f"Tempi assoluti del file sorgente; crop [{crop_start_s:g},{crop_start_s + counts.size * dt:g}) s; "
        f"zoom richiesto [{target_zoom_s[0]:g},{target_zoom_s[1]:g}) s.",
        font=_font(14),
        fill=MUTED,
    )
    boxes = [
        (150, 115, 1450, 345),
        (150, 420, 1450, 625),
        (150, 700, 1450, 910),
        (150, 980, 1450, 1185),
    ]
    full_xlim = (time[0], time[-1])
    count_limits = _limits(np.r_[counts, moving], minimum_top=1.0)
    _axes(draw, boxes[0], full_xlim, count_limits, "Crop completo: conteggi e media mobile", "tempo assoluto (s)")
    _line(draw, boxes[0], full_xlim, count_limits, time, counts, GRAY, 1)
    _line(draw, boxes[0], full_xlim, count_limits, time, moving, BLUE, 2)
    _interval_marks(draw, boxes[0], full_xlim, count_limits, [tuple(target_zoom_s)])
    target_x = _xy(boxes[0], full_xlim, count_limits, target_zoom_s[0], count_limits[0])[0, 0]
    draw.text(
        (target_x + 5, boxes[0][1] + 7),
        "finestra target",
        font=_font(13),
        fill=GREEN,
    )

    zoom = (time >= target_zoom_s[0]) & (time < target_zoom_s[1])
    if zoom.any():
        zoom_xlim = (target_zoom_s[0], target_zoom_s[1])
        zoom_limits = _limits(
            np.r_[counts[zoom], moving[zoom], denoised[zoom]], minimum_top=1.0
        )
        _axes(
            draw,
            boxes[1],
            zoom_xlim,
            zoom_limits,
            "Zoom sul target: grezzo, media mobile, Anscombe-Haar",
            "tempo assoluto (s)",
        )
        _line(draw, boxes[1], zoom_xlim, zoom_limits, time[zoom], counts[zoom], GRAY, 1)
        _line(draw, boxes[1], zoom_xlim, zoom_limits, time[zoom], moving[zoom], BLUE, 2)
        _line(
            draw,
            boxes[1],
            zoom_xlim,
            zoom_limits,
            time[zoom],
            denoised[zoom],
            ORANGE,
            2,
        )
    else:
        draw.text((160, 500), "target zoom non disponibile", font=_font(16), fill=RED)

    poisson_limits = _limits(
        poisson_profile, minimum_top=max(poisson_broad_cutoff, 1.0) * 1.2
    )
    _axes(
        draw,
        boxes[2],
        full_xlim,
        poisson_limits,
        "Evidenza Poisson nel crop (tempi assoluti)",
        "tempo assoluto (s)",
    )
    _line(draw, boxes[2], full_xlim, poisson_limits, time, poisson_profile, BLUE, 2)
    _threshold(
        draw,
        boxes[2],
        full_xlim,
        poisson_limits,
        poisson_baseline_cutoff,
        f"base {poisson_baseline_cutoff:.2f}",
        color="#8a5b12",
        dashed=True,
    )
    _threshold(
        draw,
        boxes[2],
        full_xlim,
        poisson_limits,
        poisson_broad_cutoff,
        f"allargata {poisson_broad_cutoff:.2f}",
    )
    if best_poisson:
        _interval_marks(
            draw,
            boxes[2],
            full_xlim,
            poisson_limits,
            [
                (
                    crop_start_s + best_poisson["start_s"],
                    crop_start_s + best_poisson["end_s"],
                )
            ],
        )

    variance_limits = _limits(variance_profile, minimum_top=variance_cutoff * 1.2)
    _axes(
        draw,
        boxes[3],
        full_xlim,
        variance_limits,
        "Evidenza varianza-media HAC nel crop",
        "tempo assoluto (s)",
    )
    _line(
        draw,
        boxes[3],
        full_xlim,
        variance_limits,
        time,
        variance_profile,
        GREEN,
        2,
    )
    _threshold(
        draw,
        boxes[3],
        full_xlim,
        variance_limits,
        variance_cutoff,
        f"soglia {variance_cutoff:.2f}",
    )
    if best_variance:
        _interval_marks(
            draw,
            boxes[3],
            full_xlim,
            variance_limits,
            [
                (
                    crop_start_s + best_variance["start_s"],
                    crop_start_s + best_variance["end_s"],
                )
            ],
        )
    draw.text(
        (55, 1230),
        "Le linee verticali verdi sono la finestra di punteggio massimo; non sono una segmentazione validata.",
        font=_font(13),
        fill=MUTED,
    )
    image.save(path)
    return path
