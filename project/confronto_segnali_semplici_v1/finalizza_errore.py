import sys
from pathlib import Path
import confronto_semplici as driver
import json_safe
import native_core as core
import report_semplici

if __name__ == '__main__':
    output = Path(sys.argv[1])
    spec = core.read(Path(__file__).parent / 'PROTOCOLLO.json')
    if not (output / 'plan.json').is_file():
        json_safe.write_json(output / 'plan.json', driver.make_plan(spec))
    json_safe.write_json(output / 'run_status.json', {'state': 'failed_or_partial',
                         'exit_code': int(sys.argv[2]), 'reason': sys.argv[3]})
    try:
        report_semplici.generate(output, spec)
    finally:
        report_semplici.archive(output, spec)
