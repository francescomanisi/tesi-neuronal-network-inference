"""Report e archivio minimi anche se verifiche/test del nodo o il coordinatore falliscono."""
import sys
from pathlib import Path

import json_safe
import report_cv
from vicini_cv import fallback_plan, read

if __name__ == "__main__":
    run = Path(sys.argv[1])
    code = int(sys.argv[2]) or 2
    spec = None
    try:
        spec = read(Path(__file__).resolve().parent / "PROTOCOLLO.json")
        if not (run / "plan.json").exists():
            json_safe.write_json(run / "plan.json", fallback_plan(spec))
    except Exception as exc:
        print("Protocollo non leggibile: " + str(exc), file=sys.stderr)
    previous = read(run / "run_status.json", {}) if (run / "run_status.json").is_file() else {}
    json_safe.write_json(run / "run_status.json", dict(previous, state="failed_or_partial",
                                                       exit_code=code, reason=sys.argv[3],
                                                       finalized_by="finalizza_errore.py"))
    try:
        report_cv.generate(run, spec)
    finally:
        report_cv.archive(run, spec)
