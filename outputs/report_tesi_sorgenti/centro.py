import json
from pathlib import Path

RUN = Path(r"C:\Users\franc\AppData\Local\Temp\claude\loc0018_out\20261004T180436Z_locale0018")
plan = json.loads((RUN / "plan.json").read_text(encoding="utf-8"))
print("keys", list(plan.keys())[:30])
for key, value in plan.items():
    if isinstance(value, list) and value and isinstance(value[0], dict):
        print(key, len(value), list(value[0].keys())[:25])
bounds = json.loads((RUN / "prior_bounds.json").read_text(encoding="utf-8"))["bounds"]
names = {}
op = json.loads((RUN / "oat_plan.json").read_text(encoding="utf-8"))
for v in op["variants"] + op["shortfalls"]:
    names[v["dimension_index"]] = v["dimension_name"]


def find_theta(obj):
    if isinstance(obj, dict):
        if obj.get("config_id") == "center_0018" or str(obj.get("task", "")).startswith("center_0018"):
            for k in ("theta", "theta_values", "params"):
                if k in obj:
                    return obj[k]
        for v in obj.values():
            r = find_theta(v)
            if r is not None:
                return r
    if isinstance(obj, list):
        for v in obj:
            r = find_theta(v)
            if r is not None:
                return r
    return None


theta = find_theta(plan)
print("theta", theta if theta is None else len(theta))
if theta:
    for i, (t, (lo, hi)) in enumerate(zip(theta, bounds), start=1):
        print("d%02d %-28s %12.5g  [%g, %g]  pos=%.3f" % (i, names[i], t, lo, hi, (t - lo) / (hi - lo)))
