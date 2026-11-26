import json
import re
from pathlib import Path

RUN = Path(r"C:\Users\franc\AppData\Local\Temp\claude\loc0018_out\20261004T180436Z_locale0018")
plan = json.loads((RUN / "oat_plan.json").read_text(encoding="utf-8"))
print("keys", list(plan.keys()))
for key, value in plan.items():
    if isinstance(value, list) and value and isinstance(value[0], dict):
        print(key, len(value), json.dumps(value[1])[:500])

text = (RUN / "REPORT_ROUND_LOCALE0018.md").read_text(encoding="utf-8")
for block in re.split(r"\n### ", text.split("### Validazione per configurazione")[1])[1:]:
    name = block.splitlines()[0]
    comp = re.findall(r"Compatibilita' (\w+) .*?\*\*(\d+/\d+)\*\*", block)
    get = lambda label: re.search(r"\| " + re.escape(label) + r" \| ([^|]+) \| ([^|]+) \| ([^|]+) \|", block)
    rows = {lab: get(lab) for lab in ["errore temporale massimo (T)", "distanza di forma (S)",
                                      "RMSE per evento (QC ok)", "frazione di servizio (duty)",
                                      "decay_90_10_s", "late_area_fraction", "reverb_count",
                                      "burst_interval_mean (s)", "rise_10_90_s"]}
    print(name, comp, {k: (v.group(1).strip() if v else None) for k, v in rows.items()})
