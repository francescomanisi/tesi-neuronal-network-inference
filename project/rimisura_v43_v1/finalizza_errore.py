"""Report e archivio anche se verifiche/test del nodo o il coordinatore falliscono.

Differenza dal pacchetto base: il piano non viene riscritto se esiste e il report legge i risultati
parziali di ogni task (analysis.json, status.json, pool_result.json), invece di segnare tutto come
"non avviato".
"""
import sys
from pathlib import Path

import json_safe
import report_v43
from rimisura import fallback_plan, read

if __name__ == "__main__":
    run = Path(sys.argv[1])
    code = int(sys.argv[2]) or 2
    reason = sys.argv[3] if len(sys.argv) > 3 else "motivo non indicato"
    spec = None
    try:
        spec = read(Path(__file__).resolve().parent / "PROTOCOLLO.json")
        if not (run / "plan.json").exists():
            json_safe.write_json(run / "plan.json", fallback_plan(spec))
    except Exception as exc:
        print("Protocollo non leggibile: " + str(exc), file=sys.stderr)
    previous = read(run / "run_status.json", {}) if (run / "run_status.json").is_file() else {}
    json_safe.write_json(run / "run_status.json", dict(previous, state="failed_or_partial", exit_code=code,
                                                       reason=reason, finalized_by="finalizza_errore.py"))
    try:
        report_v43.generate(run, spec)
    finally:
        report_v43.archive(run, spec)
