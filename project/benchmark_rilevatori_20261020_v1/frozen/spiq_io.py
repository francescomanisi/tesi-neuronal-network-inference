from datetime import datetime, timezone
import re
from pathlib import Path
import numpy as np

class InventoryError(ValueError):
    """Dato di ingresso non valido: la registrazione viene esclusa con motivo."""


def log(message):
    print("[%s] %s" % (datetime.now(timezone.utc).strftime("%H:%M:%S"), message), flush=True)


# --------------------------------------------------------------------------- #
# Lettura dei dati SpiQ
# --------------------------------------------------------------------------- #
def parse_name(folder):
    """Organoide, condizione, data e ora dal nome della cartella `.dat`."""
    folder = Path(folder)
    stem = folder.name[:-4] if folder.name.endswith(".dat") else folder.name
    tokens = stem.split("-")
    date_index = next((i for i, tok in enumerate(tokens) if re.fullmatch(r"\d{8}", tok)), None)
    if date_index is None or date_index + 1 >= len(tokens):
        raise InventoryError("nome senza data MMDDYYYY e ora: " + folder.name)
    head = tokens[:date_index]
    div = next((tok for tok in head if re.fullmatch(r"\d+DIV", tok)), None)
    start = 3 if len(head) > 3 else len(head)
    condition_tokens = [tok for tok in head[start:] if tok != div]
    condition = "-".join(condition_tokens) or "sconosciuta"
    clock = tokens[date_index + 1]
    match = re.match(r"(\d{2})(\d{2})", clock)
    return {"recording": stem, "organoid": folder.parent.name, "device": "-".join(head[:3]),
            "div": div, "condition": condition, "is_baseline": condition.lower() == "base",
            "date_mmddyyyy": tokens[date_index], "time_hhmm": clock,
            "minutes_of_day": (int(match.group(1)) * 60 + int(match.group(2))) if match else None}


def read_meta(folder):
    """Frequenza e durata dai metadati MCS scritti da SpiQ (`meta.toml`)."""
    import tomllib
    path = Path(folder) / "meta.toml"
    if not path.is_file():
        raise InventoryError("meta.toml assente in " + str(folder))
    meta = tomllib.loads(path.read_text(encoding="utf-8", errors="replace"))
    info, chans = meta.get("info") or {}, meta.get("chans") or {}
    tick = float(chans.get("Tick", info.get("Tick", "nan")))
    nsamples = float(info.get("Nsamples", chans.get("Nsamples", "nan")))
    nchans = int(info.get("Nchans", chans.get("Nchans", 0)))
    if not np.isfinite(tick) or tick <= 0 or not np.isfinite(nsamples) or nsamples <= 0:
        raise InventoryError("Tick/Nsamples non validi in meta.toml")
    fs = 1e6 / tick
    duration = nsamples / fs
    declared_us = info.get("Data_Recording_0_Duration")
    consistent = None
    if declared_us is not None:
        consistent = bool(abs(float(declared_us) / 1e6 - duration) <= 1.0 / fs)
    return {"fs": fs, "duration_s": duration, "nchans": nchans, "tick_us": tick,
            "nsamples": int(nsamples), "declared_duration_s": (float(declared_us) / 1e6
                                                               if declared_us else None),
            "duration_consistent": consistent,
            "mea": info.get("Data_MeaName"), "date": info.get("Data_Date"),
            "channel_names": meta.get("channels_names") or {}}


def read_spikes(folder, meta):
    """Treni di spike per canale (secondi) da SPK/spk_*.txt, con controlli espliciti."""
    spk = Path(folder) / "SPK"
    files = sorted(spk.glob("spk_*.txt"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    if not files:
        raise InventoryError("nessun SPK/spk_*.txt in " + str(folder))
    trains, problems, empty = [], [], []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace").split()
        if not text:
            trains.append(np.zeros(0))
            empty.append(path.name)
            continue
        values = np.asarray(text, dtype=float)
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        columns = {len(line.split()) for line in lines}
        if columns != {2}:
            raise InventoryError("%s: colonne %s, attese 2" % (path.name, sorted(columns)))
        times = values.reshape(-1, 2)[:, 0]
        if not np.isfinite(times).all():
            raise InventoryError(path.name + ": tempi non finiti")
        if (times < 0).any() or (times >= meta["duration_s"]).any():
            raise InventoryError(path.name + ": tempi fuori da [0, durata)")
        if (np.diff(times) < 0).any():
            problems.append(path.name + ": tempi non ordinati (riordinati)")
            times = np.sort(times)
        trains.append(times)
    if meta["nchans"] and len(files) != meta["nchans"]:
        problems.append("file SPK %d diversi da Nchans %d" % (len(files), meta["nchans"]))
    return trains, {"files": len(files), "empty_channels": empty, "problems": problems,
                    "n_spikes": int(sum(len(t) for t in trains))}


def to_samples(trains, fs):
    """Secondi -> indici di campione (come il riferimento della Demo 2)."""
    out = np.empty(len(trains), dtype=object)
    for index, times in enumerate(trains):
        out[index] = np.round(np.asarray(times) * fs).astype(np.int64)
    return out


def segment(trains, start_s, length_s):
    """Spike in [start, start+length), riportati a partire da 0 s."""
    out = []
    for times in trains:
        times = np.asarray(times)
        mask = (times >= start_s) & (times < start_s + length_s)
        out.append(times[mask] - start_s)
    return out


def segment_starts(duration_s, length_s=200.1):
    n = int(np.floor(duration_s / length_s + 1e-9))
    return [k * length_s for k in range(n)]


def write_npz(path, trains, fs, duration, name):
    np.savez(path, spikes=to_samples(trains, fs), fs=np.asarray(fs),
             t_end=np.asarray(duration), recording_name=np.asarray(name))
