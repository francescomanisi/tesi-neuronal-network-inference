"""Lettore streaming delle tabelle AutoMIND.

Copia congelata e ridotta di project/controllo_training_originale/training_core.py
(funzioni safe_member, table_stream, read_header, bool_state). La logica di
sicurezza ZIP, il limite di 10 GiB e la lettura a blocchi sono invariati.
Attribuzione e hash della fonte sono in FROZEN_SOURCES.json.
"""
import csv
import io
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import zipfile

MAX_TABLE_BYTES = 10 * 1024**3
CHUNK = 10000


def safe_member(name):
    p = PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts and "\\" not in name and ":" not in name


@contextmanager
def table_stream(path, member=None):
    if member:
        if not safe_member(member):
            raise ValueError("Percorso ZIP non sicuro")
        with zipfile.ZipFile(path) as z:
            info = z.getinfo(member)
            if info.file_size > MAX_TABLE_BYTES:
                raise ValueError("CSV nello ZIP oltre limite")
            if info.flag_bits & 1:
                raise ValueError("ZIP cifrato")
            with z.open(info) as raw:
                with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as f:
                    yield f
    else:
        if Path(path).stat().st_size > MAX_TABLE_BYTES:
            raise ValueError("CSV oltre limite")
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            yield f


def read_header(path, member=None):
    with table_stream(path, member) as f:
        line = f.readline(256000)
    if len(line) >= 256000:
        raise ValueError("Header troppo lungo")
    delimiter = ";" if line.count(";") > line.count(",") else ","
    header = next(csv.reader([line], delimiter=delimiter))
    if len(set(header)) != len(header):
        raise ValueError("Colonne duplicate")
    return header, delimiter


def bool_state(series):
    """Stato booleano esplicito; valori sconosciuti restano sconosciuti."""
    values = series.astype(str).str.strip().str.lower()
    yes = values.isin(["true", "1", "1.0"])
    no = values.isin(["false", "0", "0.0"])
    return yes.to_numpy(), no.to_numpy()
