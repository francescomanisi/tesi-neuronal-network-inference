import json
import sys
from pathlib import Path

PKG = Path(r"C:\Users\franc\Documents\Codex\2026-09-18\ti\project\verifica_adattamento_v1")
sys.path.insert(0, str(PKG))
import oat_plan as op  # noqa: E402
import source_guard as sg  # noqa: E402

RUN = Path(r"C:\Users\franc\AppData\Local\Temp\claude\loc0018_out\20261004T180436Z_locale0018")
plan = json.loads((RUN / "plan.json").read_text(encoding="utf-8"))
theta = next(t["theta"] for t in plan["screening_tasks"] if t["config_id"] == "center_0018")
bounds = json.loads((RUN / "prior_bounds.json").read_text(encoding="utf-8"))["bounds"]
center = {"task": "pert_c06_s010_0018", "theta": theta, "theta_sha256": sg.theta_sha256(theta)}
oat = op.build_configs(center, bounds)
print(oat["counts"])
for v in oat["variants"]:
    print("%-16s %-28s" % (v["config_id"], v["label"]),
          "; ".join("%s %.4g -> %.4g%s" % (s["dimension_name"].split(".")[-1], s["center_value"],
                                           s["new_value"], " FUORI PRIOR" if s["outside_prior"] else "")
                    for s in v["steps"]))
