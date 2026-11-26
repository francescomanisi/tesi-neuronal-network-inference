"""Esporta il raster a bin di 100 ms (unita eccitatorie native) di 12 simulazioni, per l'annotazione cieca.

Uso:  python export_raster.py elenco.json cartella_uscita

Per ogni voce di elenco.json: controlla lo SHA-256 del pickle grezzo, lo legge (tupla params, spike, _),
prende le unita 'exc_spikes' e salva  raster_<nome>.npz  con
  fired   uint8 [unita, bin]   1 se l'unita ha almeno uno spike nel bin di 100 ms
  units   nomi delle unita nello stesso ordine
  bin_s   0.1      duration_s   durata dal raw
Non modifica i file di ingresso.  Scrive manifest.json con esito e impronte.
"""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

BIN_S = 0.1


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(elenco, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(elenco).read_text(encoding="utf-8"))
    manifest = []
    for it in items:
        rec = dict(nome=it["nome"], path=it["path"])
        try:
            got = sha256(it["path"])
            if got != it["sha256"]:
                raise ValueError("sha256 diverso: %s" % got)
            with open(it["path"], "rb") as f:
                params, spikes, _ = pickle.load(f)
            duration = float(params["params_settings"]["sim_time"])
            units = spikes["exc_spikes"]
            names = sorted(units, key=str)
            n = int(np.ceil(duration / BIN_S - 1e-9))
            fired = np.zeros((len(names), n), np.uint8)
            for i, u in enumerate(names):
                t = np.asarray(units[u], float)
                if t.size:
                    fired[i, np.minimum((t / BIN_S).astype(int), n - 1)] = 1
            dest = out / ("raster_%s.npz" % it["nome"])
            np.savez_compressed(dest, fired=fired, units=np.array([str(u) for u in names]),
                                bin_s=BIN_S, duration_s=duration)
            rec.update(ok=True, unita=len(names), bin=n, durata_s=duration, file=dest.name, sha256_uscita=sha256(dest))
        except Exception as exc:  # una voce fallita non ferma le altre
            rec.update(ok=False, errore="%s: %s" % (type(exc).__name__, exc))
        manifest.append(rec)
        print(json.dumps(rec), flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("completate %d/%d" % (sum(r["ok"] for r in manifest), len(manifest)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
