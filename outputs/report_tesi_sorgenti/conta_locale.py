import numpy as np
import locale_fig as lf

by = {}
for r in lf.screen:
    by.setdefault(r["config_id"], []).append(r)
c_s = {r["seed_index"]: lf.num(r["shape_distance"]) for r in by["center_0018"]}
c_t = {r["seed_index"]: lf.num(r["temporal_max"]) for r in by["center_0018"]}
out = []
for cid, rs in by.items():
    if cid == "center_0018":
        continue
    ds = lf.med([lf.num(r["shape_distance"]) - c_s[r["seed_index"]] for r in rs])
    dt = lf.med([lf.num(r["temporal_max"]) - c_t[r["seed_index"]] for r in rs])
    out.append((ds, dt, cid, rs[0]["dimension_name"]))
band = 0.6485978927569676 / 2
print("varianti:", len(out), "fuori banda S:", sum(abs(o[0]) > band for o in out if np.isfinite(o[0])))
print("migliorano S oltre banda:")
for o in sorted(out):
    if np.isfinite(o[0]) and o[0] < -band:
        print("  %s %s dS=%.2f dT=%s" % (o[2], o[3], o[0], "n/d" if not np.isfinite(o[1]) else "%.2f" % o[1]))
print("peggiorano S oltre banda:", [(o[2], round(o[0], 2)) for o in out if o[0] > band])
print("entrambi migliorano (dS<0,dT<0):", [(o[2], round(o[0], 2), round(o[1], 2)) for o in out
                                           if o[0] < 0 and np.isfinite(o[1]) and o[1] < 0])
# validazione: duty per seme, paired
for cid in lf.SELECTED:
    cen = {r["seed_index"]: lf.num(r["duty_fraction"]) for r in lf.valid if r["config_id"] == "center_0018"}
    d = [lf.num(r["duty_fraction"]) - cen[r["seed_index"]] for r in lf.valid if r["config_id"] == cid]
    print(cid, "dduty per seme", np.round(d, 4), "segno costante", all(x < 0 for x in d) or all(x > 0 for x in d))
