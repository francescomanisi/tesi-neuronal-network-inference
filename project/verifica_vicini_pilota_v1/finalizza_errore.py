"""Diagnostica minima anche se prerequisiti/test del nodo non passano."""
import sys
from pathlib import Path
import json_safe
import report_vicini
from verifica_vicini import read, fallback_plan

if __name__ == "__main__":
    run = Path(sys.argv[1])
    spec = read(Path(__file__).parent/"PROTOCOLLO.json")
    if not (run/"plan.json").exists(): json_safe.write_json(run/"plan.json", fallback_plan(spec))
    json_safe.write_json(run/"run_status.json", {"state":"failed_or_partial", "exit_code":int(sys.argv[2]),
                                               "reason":sys.argv[3]})
    try:
        report_vicini.generate(run, spec)
    finally:
        report_vicini.archive(run)
