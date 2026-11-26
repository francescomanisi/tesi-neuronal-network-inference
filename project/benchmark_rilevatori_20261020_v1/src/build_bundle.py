"""Freeze the project manifest, build the self-contained ZIP, and verify it."""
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


ROOT_NAME = "benchmark_rilevatori_20261020_v1"


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=True,
                                     allow_nan=False) + "\n", encoding="utf-8")


def project_files(project):
    result = {}
    for path in sorted(project.rglob("*")):
        relative = path.relative_to(project).as_posix()
        if (not path.is_file() or "__pycache__" in relative
                or relative.endswith(".pyc")
                or relative == "PROJECT_MANIFEST.json"):
            continue
        result[relative] = digest(path)
    return result


def output_files(outputs):
    result = {}
    for path in sorted(outputs.rglob("*")):
        relative = path.relative_to(outputs).as_posix()
        if (not path.is_file() or "__pycache__" in relative
                or relative.endswith(".pyc")
                or relative.endswith(".zip")
                or relative == "ARCHIVE_MANIFEST.json"
                or relative == "ZIP_VERIFY.json"):
            continue
        result[relative] = digest(path)
    return result


def build(workspace, project_name):
    workspace = Path(workspace).resolve()
    project = workspace / "project" / project_name
    outputs = workspace / "outputs" / project_name
    zip_path = workspace / "outputs" / (project_name + ".zip")
    if not project.is_dir() or not outputs.is_dir():
        raise FileNotFoundError("project or outputs directory missing")

    case_manifest = json.loads(
        (project / "data/case_manifest.json").read_text("utf-8"))
    if len(case_manifest["cases"]) != 192:
        raise AssertionError("case manifest does not contain 192 cases")
    config_sha = digest(project / "config/studio_config.json")
    thresholds_sha = digest(project / "config/HPC_THRESHOLDS.json")
    case_sha = digest(project / "data/case_manifest.json")
    source_identity = {}
    for path in sorted((project / "frozen").iterdir()):
        if path.is_file():
            source_identity[path.name] = digest(path)

    manifest = dict(
        root=ROOT_NAME,
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        config_sha256=config_sha,
        thresholds_sha256=thresholds_sha,
        case_manifest_sha256=case_sha,
        source_identity=source_identity,
        files=project_files(project),
    )
    write_json(project / "PROJECT_MANIFEST.json", manifest)

    archive_files = {}
    for relative, value in project_files(project).items():
        archive_files["%s/project/%s/%s" % (ROOT_NAME, project_name,
                                            relative)] = value
    archive_files["%s/project/%s/PROJECT_MANIFEST.json"
                  % (ROOT_NAME, project_name)] = digest(
                      project / "PROJECT_MANIFEST.json")
    root_submit = project / "SUBMIT.md"
    archive_files["%s/SUBMIT.md" % ROOT_NAME] = digest(root_submit)
    for relative, value in output_files(outputs).items():
        archive_files["%s/outputs/%s/%s" % (ROOT_NAME, project_name,
                                            relative)] = value
    archive_manifest = dict(
        root=ROOT_NAME,
        created_utc=manifest["created_utc"],
        project_manifest="%s/project/%s/PROJECT_MANIFEST.json"
                         % (ROOT_NAME, project_name),
        note=("ARCHIVE_MANIFEST.json is itself a member but is not listed in "
              "files because its own hash is circular."),
        files=archive_files,
    )
    write_json(outputs / "ARCHIVE_MANIFEST.json", archive_manifest)

    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member in sorted(archive_files):
            if member.endswith("/SUBMIT.md"):
                archive.write(root_submit, arcname=member)
                continue
            relative = member.split("/", 1)[1]
            if relative.startswith("project/"):
                source = workspace / relative
            else:
                source = workspace / relative
            archive.write(source, arcname=member)
        archive.write(outputs / "ARCHIVE_MANIFEST.json",
                      arcname="%s/outputs/%s/ARCHIVE_MANIFEST.json"
                              % (ROOT_NAME, project_name))

    problems = []
    with zipfile.ZipFile(zip_path, "r") as archive:
        names = set(archive.namelist())
        for member, expected in archive_files.items():
            if member not in names:
                problems.append("missing member " + member)
            elif hashlib.sha256(archive.read(member)).hexdigest() != expected:
                problems.append("member hash mismatch " + member)
        manifest_member = ("%s/outputs/%s/ARCHIVE_MANIFEST.json"
                           % (ROOT_NAME, project_name))
        if manifest_member not in names:
            problems.append("missing archive manifest member")

    temporary = Path(tempfile.mkdtemp(dir=workspace / "tmp"))
    extraction = temporary / ROOT_NAME
    verify_state = None
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(temporary)
        import sys
        sys.path.insert(0, str(project / "hpc"))
        import importlib
        verify_module = importlib.import_module("verify_bundle")
        verify_state = verify_module.verify(extraction)
        if verify_state["status"] != "ok":
            problems.extend(verify_state.get("problems", []))
    finally:
        shutil.rmtree(temporary, ignore_errors=True)

    compilation = {}
    for path in sorted(project.rglob("*.py")):
        relative = path.relative_to(project).as_posix()
        if "__pycache__" in relative:
            continue
        try:
            py_compile.compile(str(path), doraise=True)
            compilation[relative] = "ok"
        except Exception as error:
            compilation[relative] = "error: %s" % error
            problems.append("compile error " + relative)

    result = dict(
        status="ok" if not problems else "failed",
        zip=str(zip_path),
        zip_sha256=digest(zip_path),
        zip_bytes=zip_path.stat().st_size,
        members=len(archive_files) + 1,
        project_files=len(manifest["files"]),
        extraction_verification=verify_state,
        compilation=compilation,
        problems=problems,
        runtime_python=__import__("sys").version,
        numpy=np.__version__,
    )
    write_json(outputs / "ZIP_VERIFY.json", result)
    if problems:
        raise AssertionError("bundle verification failed: " + repr(problems))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--project", default=ROOT_NAME)
    arguments = parser.parse_args()
    result = build(arguments.workspace, arguments.project)
    print(json.dumps({key: result[key] for key in (
        "status", "zip", "zip_sha256", "zip_bytes", "members", "problems")},
        indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

