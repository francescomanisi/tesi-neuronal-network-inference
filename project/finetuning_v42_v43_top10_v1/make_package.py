"""Build deterministico con cartella inclusa, senza dati grezzi del pilota."""
import ast
import hashlib
from pathlib import Path
import zipfile


def build(destination):
    root = Path(__file__).resolve().parent
    paths = sorted(p for p in root.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    for path in paths:
        if path.suffix == ".py": ast.parse(path.read_text(encoding="utf-8"))
        if path.suffix in (".py", ".sh", ".slurm", ".json", ".md", ".txt"):
            data = path.read_bytes()
            if b"\r" in data or (data and not data.endswith(b"\n")):
                raise ValueError("File non LF: "+path.name)
    manifest = "".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n" for p in paths)
    (root/"SHA256SUMS").write_text(manifest, encoding="utf-8", newline="\n")
    paths.append(root/"SHA256SUMS")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(paths):
            entry = zipfile.ZipInfo(root.name + '/' + path.name, (2026,10,21,0,0,0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = (0o100755 if path.suffix in (".sh", ".slurm") else 0o100644)<<16
            archive.writestr(entry, path.read_bytes())
    print(str(destination), destination.stat().st_size,
          hashlib.sha256(destination.read_bytes()).hexdigest())


if __name__ == "__main__":
    import sys
    build(sys.argv[1])
