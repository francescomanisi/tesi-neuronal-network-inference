"""Build and verify the self-contained recovery-pilot ZIP."""
from __future__ import annotations

import argparse
import hashlib
import json
import py_compile
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np


NAME = "v42_fondo_recupero_20261020_v1"


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=True,
                                     allow_nan=False) + "\n", encoding="utf-8")


def files_under(root, exclude=()):
    result = {}
    for path in sorted(Path(root).rglob("*")):
        relative = path.relative_to(root).as_posix()
        if (not path.is_file() or "__pycache__" in relative
                or relative.endswith(".pyc") or relative in exclude):
            continue
        result[relative] = digest(path)
    return result


def build(workspace):
    workspace = Path(workspace).resolve()
    project = workspace / "project" / NAME
    outputs = workspace / "outputs" / NAME
    zip_path = workspace / "outputs" / (NAME + ".zip")
    manifest_path = project / "PROJECT_MANIFEST.json"
    project_files = files_under(project, {"PROJECT_MANIFEST.json"})
    manifest = dict(
        root=NAME,
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        config_sha256=digest(project / "config/CONFIG.json"),
        calibration_sha256=digest(project / "data/CALIBRATION.json"),
        fresh_manifest_sha256=digest(project / "data/FRESH_COHORT.json"),
        files=project_files,
    )
    write_json(manifest_path, manifest)
    archive_files = {
        "%s/project/%s/%s" % (NAME, NAME, relative): value
        for relative, value in project_files.items()
    }
    archive_files["%s/project/%s/PROJECT_MANIFEST.json" % (
        NAME, NAME)] = digest(manifest_path)
    archive_files["%s/SUBMIT.md" % NAME] = digest(project / "SUBMIT.md")
    for relative, value in files_under(
            outputs, {"ARCHIVE_MANIFEST.json", "ZIP_VERIFY.json"}).items():
        archive_files["%s/outputs/%s/%s" % (NAME, NAME, relative)] = value
    archive_manifest = dict(
        root=NAME,
        created_utc=manifest["created_utc"],
        files=archive_files,
        note="ARCHIVE_MANIFEST.json is a member but is not self-hashed.")
    write_json(outputs / "ARCHIVE_MANIFEST.json", archive_manifest)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for member in sorted(archive_files):
            if member.endswith("/SUBMIT.md"):
                z.write(project / "SUBMIT.md", arcname=member)
                continue
            relative = member.split("/", 1)[1]
            z.write(workspace / relative, arcname=member)
        z.write(outputs / "ARCHIVE_MANIFEST.json",
                arcname="%s/outputs/%s/ARCHIVE_MANIFEST.json" % (NAME, NAME))
    problems = []
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        for member, expected in archive_files.items():
            if member not in names:
                problems.append("missing " + member)
            elif hashlib.sha256(z.read(member)).hexdigest() != expected:
                problems.append("hash mismatch " + member)
        if "%s/outputs/%s/ARCHIVE_MANIFEST.json" % (
                NAME, NAME) not in names:
            problems.append("missing archive manifest member")
    temporary = Path(tempfile.mkdtemp(dir=workspace / "tmp"))
    extraction = temporary / NAME
    verification = None
    try:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(temporary)
        import sys
        sys.path.insert(0, str(project / "hpc"))
        import importlib
        verifier = importlib.import_module("verify_bundle")
        verification = verifier.verify(extraction)
        if verification["status"] != "ok":
            problems.extend(verification.get("problems", []))
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    compilation = {}
    for path in sorted(project.rglob("*.py")):
        relative = path.relative_to(project).as_posix()
        try:
            py_compile.compile(str(path), doraise=True)
            compilation[relative] = "ok"
        except Exception as error:
            compilation[relative] = "error:" + repr(error)
            problems.append("compile error " + relative)
    result = dict(
        status="ok" if not problems else "failed",
        zip=str(zip_path), zip_sha256=digest(zip_path),
        zip_bytes=zip_path.stat().st_size,
        members=len(archive_files) + 1,
        project_files=len(project_files),
        extraction_verification=verification,
        compilation=compilation,
        problems=problems,
    )
    write_json(outputs / "ZIP_VERIFY.json", result)
    if problems:
        raise AssertionError("bundle verification failed: " + repr(problems))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    args = parser.parse_args()
    result = build(args.workspace)
    print(json.dumps({key: result[key] for key in (
        "status", "zip", "zip_sha256", "zip_bytes", "members", "problems")},
        indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

