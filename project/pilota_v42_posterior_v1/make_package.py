#!/usr/bin/env python3
"""Manifest e pacchetto ZIP del progetto.

  python -B make_package.py                     # solo SHA256SUMS
  python -B make_package.py --zip OUT.zip       # SHA256SUMS + ZIP (LF, deterministico)

Regole:

* `SHA256SUMS` elenca OGNI file del pacchetto (tranne se stesso, le cache e lo ZIP):
  un file dimenticato e un errore, non un silenzio;
* tutti i file di testo del pacchetto usano LF e terminatore finale: un CRLF
  accidentale viene rifiutato qui, non sull'HPC;
* lo ZIP e deterministico (timestamp fisso, ordine alfabetico) cosi l'hash del
  pacchetto e confrontabile fra build.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import zipfile

TEXT_SUFFIXES = (".py", ".sh", ".slurm", ".json", ".md", ".txt", ".csv", ".log")
SKIP_DIRS = ("__pycache__", ".pytest_cache")
SKIP_SUFFIXES = (".pyc", ".zip", ".tar", ".gz")
FIXED_TIMESTAMP = (2026, 10, 17, 0, 0, 0)


class PackageError(RuntimeError):
    pass


def package_files(project):
    project = Path(project)
    files = []
    for path in sorted(project.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(project)
        if any(part in SKIP_DIRS for part in relative.parts):
            continue
        if path.name == "SHA256SUMS":
            continue
        if path.suffix in SKIP_SUFFIXES:
            continue
        files.append(relative)
    return files


def check_text(path):
    data = path.read_bytes()
    if b"\r\n" in data or b"\r" in data:
        raise PackageError("Terminatori CRLF/CR in " + path.name +
                           ": il pacchetto deve usare LF.")
    if data and not data.endswith(b"\n"):
        raise PackageError("File senza newline finale: " + path.name)
    data.decode("utf-8")
    return len(data)


def write_manifest(project):
    project = Path(project).resolve()
    rows = []
    for relative in package_files(project):
        path = project / relative
        if path.suffix.lower() in TEXT_SUFFIXES or path.suffix == "":
            check_text(path)
        rows.append((hashlib.sha256(path.read_bytes()).hexdigest(),
                     relative.as_posix()))
    manifest = project / "SHA256SUMS"
    manifest.write_text("".join("%s  %s\n" % (digest, name) for digest, name in rows),
                        encoding="utf-8", newline="\n")
    return rows


def build_zip(project, out):
    project = Path(project).resolve()
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    files = package_files(project) + [Path("SHA256SUMS")]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for relative in sorted(files, key=lambda item: item.as_posix()):
            path = project / relative
            info = zipfile.ZipInfo(str(relative.as_posix()), date_time=FIXED_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Manifest e ZIP del progetto pilota.")
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--zip", type=Path, default=None)
    args = parser.parse_args(argv)
    rows = write_manifest(args.project)
    print("SHA256SUMS: " + str(len(rows)) + " file")
    if args.zip:
        archive = build_zip(args.project, args.zip)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        print("ZIP: " + str(archive))
        print("ZIP SHA256: " + digest)
        print("ZIP bytes: " + str(archive.stat().st_size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
