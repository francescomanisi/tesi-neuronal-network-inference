import sys
from pathlib import Path
import json_safe
import report_originale
from prova_originale import read, plan_tasks

if __name__ == '__main__':
    output = Path(sys.argv[1])
    spec = read(Path(__file__).parent / 'PROTOCOLLO.json')
    if not (output / 'plan.json').is_file():
        json_safe.write_json(output / 'plan.json', plan_tasks(spec))
    json_safe.write_json(output / 'run_status.json', {'state': 'failed_or_partial',
                         'exit_code': int(sys.argv[2]), 'reason': sys.argv[3]})
    try:
        report_originale.generate(output, spec)
    finally:
        report_originale.archive(output, spec)
