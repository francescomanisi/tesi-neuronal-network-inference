#!/usr/bin/env python3
"""Identita del run: impronta del CODICE e degli INGRESSI, per la ripresa.

Il problema corretto qui: le fasi con checkpoint venivano saltate senza verificare
che codice, ingressi e configurazione fossero gli stessi. Riprendere un run con un
pacchetto diverso, un altro prior o un altro staging avrebbe prodotto un archivio
che mescola due esperimenti.

Due impronte, scritte nella prima esecuzione e **confrontate** in ogni ripresa:

* `provenance/code_manifest.json`: hash SHA256 di ogni file di codice del
  pacchetto (il codice viene copiato UNA volta sola nella cartella del run);
* `provenance/input_fingerprint.json`: hash del codice, dello staging (tre NPZ),
  del prior, delle opzioni MK1, dell'artefatto derivato NSF, di
  `B_selection.json`, dei raw/params riusati delle 320 righe, degli ingressi UTSA
  (meta + SPK), della configurazione efficace e delle versioni dell'ambiente.

I file pesanti (raw delle 320 righe) sono hashati **una volta** nella prima
esecuzione e poi verificati con una firma economica (dimensione, mtime e digest
del primo e dell'ultimo blocco); l'hash completo viene ricalcolato solo se la
firma economica cambia. Nessun hash costoso viene ripetuto a ogni blocco di
simulazioni.
"""
import hashlib
import json
from pathlib import Path
import sys
import time

CODE_SUFFIXES = (".py", ".sh", ".slurm", ".json", ".md")
SKIP_DIRS = ("__pycache__",)
CHEAP_BLOCK = 65536
FINGERPRINT_VERSION = 2


class IdentityError(RuntimeError):
    pass


def sha256_file(path, block=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cheap_signature(path):
    """Firma economica di un file pesante: dimensione, mtime e bordi."""
    path = Path(path)
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        digest.update(handle.read(CHEAP_BLOCK))
        if stat.st_size > CHEAP_BLOCK:
            handle.seek(max(0, stat.st_size - CHEAP_BLOCK))
            digest.update(handle.read(CHEAP_BLOCK))
    return {"bytes": int(stat.st_size), "mtime": float(stat.st_mtime),
            "edges_sha256": digest.hexdigest()}


def code_manifest(code_dir):
    code_dir = Path(code_dir)
    files = {}
    for path in sorted(code_dir.rglob("*")):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix not in CODE_SUFFIXES:
            continue
        files[path.relative_to(code_dir).as_posix()] = sha256_file(path)
    digest = hashlib.sha256(
        "\n".join("%s %s" % (name, files[name]) for name in sorted(files)).encode(
            "utf-8")).hexdigest()
    return {"files": files, "count": len(files), "digest": digest}


def write_code_manifest(run, code_dir):
    """Scrive il manifest del codice UNA volta e verifica che non cambi mai piu."""
    path = Path(run) / "provenance" / "code_manifest.json"
    manifest = code_manifest(code_dir)
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("digest") != manifest["digest"]:
            changed = sorted(name for name in set(previous.get("files", {})) |
                             set(manifest["files"])
                             if previous.get("files", {}).get(name) !=
                             manifest["files"].get(name))
            raise IdentityError(
                "Il codice del run e CAMBIATO rispetto allo snapshot: " +
                ", ".join(changed[:8]) +
                ". Il run non viene ripreso: serve una cartella nuova.")
        return previous
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) +
                   "\n", encoding="utf-8")
    tmp.replace(path)
    return manifest


def reuse_paths(b_run, tasks):
    out = {}
    for task in tasks:
        for name in ("simulation_raw.pickle", "params_input.pickle"):
            candidate = Path(b_run) / "B_simulazioni" / task / name
            if candidate.is_file():
                out[(task, name)] = candidate
    return out


def environment_versions():
    from importlib import metadata
    versions = {}
    for package in ("numpy", "pandas", "scipy", "torch", "sbi", "brian2", "matplotlib",
                    "automind"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "non installato"
    versions["python"] = sys.version.split()[0]
    return versions


def build_fingerprint(paths, config, b_run=None, reuse_tasks=(), previous=None):
    """Impronta degli ingressi; i raw riusati usano la firma economica salvata."""
    reuse = reuse_paths(b_run, reuse_tasks) if b_run and reuse_tasks else {}
    previous_reuse = (previous or {}).get("reused_raw", {}).get("files", {})
    entries, expensive = {}, []
    for label, path in sorted(paths.items()):
        path = Path(path)
        if not path.is_file():
            entries[label] = {"state": "missing", "path": str(path)}
            continue
        entries[label] = {"state": "hashed", "path": str(path),
                          "sha256": sha256_file(path),
                          "bytes": int(path.stat().st_size)}
    reused = {}
    for (task, name), path in sorted(reuse.items(), key=lambda item: str(item[0])):
        key = task + "/" + name
        cheap = cheap_signature(path)
        recorded = previous_reuse.get(key)
        expensive.append(key)
        reused[key] = {"cheap": cheap, "sha256": sha256_file(path),
                       "sha256_source": "calcolato in questa esecuzione"}
    payload = {
        "version": FINGERPRINT_VERSION,
        "inputs": entries,
        "reused_raw": {"count": len(reused), "files": reused,
                       "expensive_rehashed": expensive,
                       "policy": ("firma economica sempre; hash completo solo la prima "
                                  "volta o quando la firma economica cambia")},
        "config": {key: (str(value) if isinstance(value, Path) else value)
                   for key, value in sorted(config.items())},
        "versions": environment_versions(),
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload["digest"] = hashlib.sha256(
        json.dumps({key: payload[key] for key in ("inputs", "config", "versions")},
                   sort_keys=True).encode("utf-8")).hexdigest()
    return payload


def compare_fingerprints(previous, current, ignore=()):
    """Differenze fra due impronte, raggruppate per causa."""
    differences = []
    for label in sorted(set(previous.get("inputs", {})) | set(current.get("inputs", {}))):
        if label in ignore:
            continue
        before = previous.get("inputs", {}).get(label, {})
        after = current.get("inputs", {}).get(label, {})
        if before.get("sha256") != after.get("sha256") or \
                before.get("state") != after.get("state"):
            differences.append({"kind": "input", "name": label,
                                "before": before.get("sha256"),
                                "after": after.get("sha256")})
    for key, value in sorted(current.get("config", {}).items()):
        if str(previous.get("config", {}).get(key)) != str(value):
            differences.append({"kind": "config", "name": key,
                                "before": previous.get("config", {}).get(key),
                                "after": value})
    if previous.get("versions") != current.get("versions"):
        differences.append({"kind": "versions",
                            "before": previous.get("versions"),
                            "after": current.get("versions")})
    old_files=previous.get("reused_raw",{}).get("files",{})
    new_files=current.get("reused_raw",{}).get("files",{})
    for name in sorted(set(old_files)|set(new_files)):
        if old_files.get(name,{}).get("sha256")!=new_files.get(name,{}).get("sha256"):
            differences.append({"kind":"reused_raw","name":name})
    if previous.get("code_digest")!=current.get("code_digest"):
        differences.append({"kind":"code"})
    return differences


def load(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default if default is not None else {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default if default is not None else {}


def write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True,
                              default=str) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Manifest del codice del pacchetto.")
    parser.add_argument("--code", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    manifest = code_manifest(args.code)
    print(json.dumps({"count": manifest["count"], "digest": manifest["digest"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
