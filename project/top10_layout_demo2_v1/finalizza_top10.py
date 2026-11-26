"""Leave a small readable diagnostic even if preflight or self-tests fail."""
from pathlib import Path
import sys
import json_safe
import top10_driver
import top10_report


def main():
    output=Path(sys.argv[1]);spec,cfg=top10_driver.configuration()
    json_safe.write_json(output/'run_status.json',{'state':'failed_or_partial','exit_code':int(sys.argv[2]),
        'reason':sys.argv[3], 'retraining':False})
    top10_report.generate(output,spec,cfg)
    top10_report.archive(output,cfg)


if __name__=='__main__':main()
