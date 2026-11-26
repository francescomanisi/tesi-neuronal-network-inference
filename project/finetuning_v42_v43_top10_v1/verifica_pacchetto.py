#!/usr/bin/env python3
"""Verifica SHA256 + terminatori LF dei file di pacchetto prima della sottomissione.

Adattata da `project/posterior_morfologico_v4/verifica_pacchetto.py` (stessa
sorgente congelata in FROZEN_SOURCES.json): la logica di verifica e invariata e
sono aggiunti (a) il controllo del formato del file SHA256SUMS e (b) il tentativo
di usare il vero `sha256sum -c` quando coreutils e disponibile, con un
verificatore equivalente in Python come ripiego dichiarato. Lo ZIP viene
preparato con LF: un CRLF accidentale viene rifiutato qui, non sull'HPC.
"""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

TEXT_SUFFIXES = (".py", ".sh", ".slurm", ".json", ".md", ".txt", ".csv")


def check_text_file(path):
    """Rifiuta CRLF/CR e file senza newline finale; decodifica UTF-8."""
    data = Path(path).read_bytes()
    index = data.find(b"\r\n")
    if index >= 0:
        raise ValueError("Terminatori CRLF nel file " + Path(path).name + " all'offset " +
                         str(index) + ": il pacchetto deve usare LF.")
    if b"\r" in data:
        raise ValueError("Carattere CR isolato nel file " + Path(path).name)
    if data and not data.endswith(b"\n"):
        raise ValueError("File senza newline finale: " + Path(path).name)
    data.decode("utf-8")
    return len(data)


def parse_sha256sums(root):
    """Formato standard `<hex><due spazi><nome>`; nessuna riga vuota o commento."""
    root = Path(root).resolve()
    entries = []
    lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in lines:
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError("Riga SHA256SUMS non nel formato atteso: " + line[:80])
        entries.append((parts[0], parts[1]))
    return entries


def try_system_sha256sum(root):
    """`sha256sum -c` reale se coreutils e raggiungibile."""
    tool = shutil.which("sha256sum")
    shell = shutil.which("sh") or shutil.which("bash")
    if not tool or not shell:
        return None
    completed = subprocess.run([shell, "-c", "cd \"$1\" && sha256sum -c SHA256SUMS",
                                "sh", str(Path(root).resolve())],
                               capture_output=True, text=True)
    return {"available": True, "returncode": completed.returncode,
            "stdout": completed.stdout[-4000:], "stderr": completed.stderr[-2000:]}


def verify(root):
    """Verifica ogni riga del manifest e, per i file di testo, LF e newline finali."""
    root = Path(root).resolve()
    entries = parse_sha256sums(root)
    checked, failures = 0, []
    for expected, name in entries:
        path = (root / name).resolve()
        if path.parent != root or not path.is_file():
            raise ValueError("File mancante o percorso inatteso: " + name)
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != expected:
            failures.append(name)
            continue
        if path.suffix.lower() in TEXT_SUFFIXES or path.suffix == "":
            check_text_file(path)
        checked += 1
    if failures:
        raise ValueError("File modificati o danneggiati: " + ", ".join(failures))
    print("Pacchetto integro: " + str(checked) +
          " file verificati (SHA256 + terminatori LF).")
    return checked


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    root = Path(argv[0]) if argv else Path(__file__).parent
    checked = verify(root)
    system = try_system_sha256sum(root)
    if system is None:
        print("Nota: `sha256sum` di coreutils non e disponibile in questo ambiente; "
              "la verifica e stata eseguita dal verificatore Python equivalente.")
    else:
        print("sha256sum -c: exit " + str(system["returncode"]))
        if system["returncode"] != 0:
            print(system["stdout"] or system["stderr"], file=sys.stderr)
            return system["returncode"]
    return 0 if checked else 1


if __name__ == "__main__":
    raise SystemExit(main())
