"""Backend MK1 con eventi v4.3 al posto di v4.2.

mk1_backend.py resta congelato (hash in PROTOCOLLO.json). Questa sottoclasse cambia
soltanto la sorgente degli eventi: rate, ancoraggio v2 e formule dell'autore sono
quelli della classe base, quindi le quattro statistiche e l'altezza sono calcolate
esattamente come nel job v4.2. Le chiavi di detection sono rinominate in modo
neutro ('events_total') per non etichettare come v4.2 eventi misurati con v4.3.
"""
import numpy as np

import detector_v43
import mk1_backend
from mk1_backend import DETECTION_SEED


class Backend(mk1_backend.Backend):
    """Come mk1_backend.Backend, con eventi v4.3 congelati sui conteggi a 100 ms."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.provenance["detection"] = {
            "detector": "v4.3 (v4.2 + pavimento del rumore sqrt(fondo lento); breve 0.1/min + lunga 0.025/min)",
            "bin_s": detector_v43.CONFIG["short"]["bin_s"],
            "seed": DETECTION_SEED}

    def events(self, trains, duration):
        np.random.seed(int(DETECTION_SEED))
        return detector_v43.detect(trains, float(duration))

    def extract(self, trains, spike_fs, duration, **kwargs):
        record, trace = super().extract(trains, spike_fs, duration, **kwargs)
        detection = dict(record["detection"])
        detection["events_total"] = detection.pop("v42_total")
        detection["detector"] = "v4.3"
        record["detection"] = detection
        return record, trace
