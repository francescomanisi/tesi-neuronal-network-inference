"""Riepilogo verificabile della morfologia, senza ricalibrare il protocollo."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median
import tarfile


HERE = Path(__file__).resolve().parent
O = HERE.parent
AUDIT = O / "burst_onset_sensitivity_v1/aries_174459/results"
PILOT = O / "posterior4plus3_review_20261006"
NSF = O / "review_nsf_20261001/nsf_ricostruzione_v1/ppc/candidates"
SEEDS = O / "multiseed_review_20261004/per_task_multiseed.csv"
REMOTE = HERE / "aries_175790"
OBSERVATION_RUN = HERE / "aries_175830"
MORPH = O / "analisi_morfologia_20260921/report_morfologia/summary.csv"
BASELINE = O / "analisi_finale_20260922/report_finale"
KEYS = ("peak_rate", "baseline_rate", "amplitude_above_baseline", "rise_10_90_s", "decay_90_10_s",
        "occupancy80_first_second", "area_1_3", "late_area_fraction", "width_50_s", "width_10_s",
        "time_above50_postpeak_s", "tail_level_2p5_3", "reverb_count", "reverb_max_height",
        "reverb_first_time_s", "reverb_mean_spacing_s", "profile_rmse")
BRANCHES = ("historical", "onset_quiet")
BLOCKS = ("round_mirato", "multiseed", "round_locale", "adattamento")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [{**json.loads(line), "local_source": f"{path.as_posix()}:{i}"}
                for i, line in enumerate(stream, 1)]


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{**r, "local_source": f"{path.as_posix()}:{i}"}
                for i, r in enumerate(csv.DictReader(stream), 2)]


def number(value):
    if value is None or value == "":
        return None
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def summarize(values):
    values = [x for v in values if (x := number(v)) is not None]
    return {"n": len(values), "median": median(values) if values else None,
            "min": min(values, default=None), "max": max(values, default=None)}


def features(branch):
    result = {**branch["flat"], **branch["shape"],
              "profile_rmse": branch.get("profile_rmse", branch.get("RMSE"))}
    pp = (branch.get("reverberations") or {}).get("positions_s", [])
    if len(pp) > 1:
        result["reverb_mean_spacing_s"] = (pp[-1] - pp[0]) / (len(pp) - 1)
    return result


def counts(rows, branch):
    t = [r["T"] for r in rows if r.get("T") is not None]
    s = [r[branch]["S"] for r in rows if r.get(branch, {}).get("S") is not None]
    joint = [r for r in rows if r.get("T") is not None and r.get(branch, {}).get("S") is not None]
    return {"joint_n": len(joint), "T_lt_1": sum(r["T"] < 1 for r in joint),
            "S_lt_1": sum(r[branch]["S"] < 1 for r in joint),
            "both_lt_1": sum(r["T"] < 1 and r[branch]["S"] < 1 for r in joint),
            "T_alone": {"n": len(t), "lt_1": sum(x < 1 for x in t)},
            "S_alone": {"n": len(s), "lt_1": sum(x < 1 for x in s), "min": min(s, default=None)},
            "min_S_in_joint": min((r[branch]["S"] for r in joint), default=None)}


def cohort(rows, valid_onset):
    completed = [r for r in rows if "onset_quiet" in r]
    compared = [r for r in completed if all(r.get(b, {}).get("S") is not None for b in BRANCHES)
                and r.get("T") is not None]
    reasons = Counter()
    for r in completed:
        if r["T"] is not None and r["onset_quiet"]["S"] is not None:
            continue
        k = (r["dataset"], r["task"])
        if r["diagnosis"]["detected_peaks"] == 0:
            reason = "no_detected_peak"
        elif k not in valid_onset:
            reason = "no_estimable_onset"
        elif r["onset_quiet"]["epochs_used"] == 0:
            reason = "onset_known_but_no_epoch_accepted"
        elif r["onset_quiet"]["S"] is None:
            reason = "some_S_terms_missing"
        else:
            reason = "T_undefined"
        reasons[reason] += 1
    return {"manifest_n": len(rows), "traces": len(completed),
            "missing_traces": len(rows) - len(completed),
            "all_traces": {b: counts(completed, b) for b in BRANCHES},
            "paired": {b: counts(compared, b) for b in BRANCHES},
            "exclusion_reasons": dict(reasons)}


def training_audit(round_rows):
    rows = read(PILOT / "dataset_rows.json")
    assert len(rows) == len({r["task"] for r in rows}) == 945
    result = []
    from math import fsum
    for i, r in enumerate(rows):
        source = round_rows[r["task"]]
        b = source["onset_quiet"]
        dims = {k: b["shape"][k] for k in ("rise_10_90_s", "decay_90_10_s", "late_area_fraction")}
        ok = b["epochs_used"] >= 3 and all(v is not None for v in dims.values())
        if ok:
            rise, decay, area = dims.values()
            ok = rise >= 0 and decay >= 0 and 0 <= area <= 1
        result.append({"task": r["task"], "split": r["split"], "weight": r["weight"],
                       "stratum": r["stratum"], "epochs": b["epochs_used"], **dims,
                       "valid": ok, "source": source["local_source"], "dataset_row_index_0": i})
    audit = {}
    for split, minimum_n, minimum_ess in (("train", 300, 100), ("validation", 50, 20), ("test", 50, 20)):
        all_rows = [r for r in result if r["split"] == split]
        valid = [r for r in all_rows if r["valid"]]
        def ess(group):
            weights = [r["weight"] for r in group]
            return fsum(weights) ** 2 / fsum(w * w for w in weights)
        audit[split] = {"historical_n": len(all_rows), "historical_ess": ess(all_rows),
                        "valid_n": len(valid), "valid_ess": ess(valid),
                        "minimum_n": minimum_n, "minimum_ess": minimum_ess}
    with (HERE / "fattibilita_945_per_riga.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, result[0])
        writer.writeheader()
        writer.writerows(result)
    return audit


def benchmark_rep(rows, reference):
    old = [r for r in csv_rows(MORPH) if r["dataset"].startswith("candidate_") and r["branch"] == "harmonized"]
    old = [r for r in old if number(r["normalized_profile_rmse"]) is not None]
    old_by_id = {r["dataset"].split("_")[-1]: r for r in old}
    standard = reference["branches"]["onset_quiet"]["shape"]
    output = {}
    for r in rows:
        if r["group"] != "benchmark":
            continue
        cid = r["case"].split("__")[-1]
        a = old_by_id.get(cid, {})
        b = r.get("onset_quiet") or {}
        f = b.get("shape") or {}
        use = b.get("RMSE") is not None
        output[cid] = {"historical_n_epochs": number(a.get("usable_epochs")),
                       "historical_rmse": number(a.get("normalized_profile_rmse")),
                       "historical_peak_percent": number(a.get("peak_rate_relative_error_pct")),
                       "historical_amplitude_percent": number(a.get("peak_above_baseline_relative_error_pct")),
                       "onset_n_epochs": b.get("epochs_used"), "onset_rmse": b.get("RMSE"),
                       "onset_peak_percent": 100*(f["peak_rate"]/standard["peak_rate"]-1) if use else None,
                       "onset_amplitude_percent": 100*(f["amplitude_above_baseline"]/
                                                        standard["amplitude_above_baseline"]-1) if use else None,
                       "historical_source": a.get("local_source"), "onset_source": r["local_source"],
                       "state": r.get("state"), "error": r.get("error")}
    return output


def ppc(rows, ref):
    cohort6 = [r for r in rows if r["dataset"] == "ppc_nsf"]
    hist = {}
    for path in NSF.glob("*/analysis.json"):
        a = read(path)
        q = a.get("quality") or {}
        if q.get("state") != "qc_comparable":
            continue
        hist[path.parent.name] = {k: q["summary"].get(k + "_median") for k in KEYS}
    output = {}
    cases = []
    for key in ("controllo_ufficiale", "nsf6_ricostruito"):
        arm = [r for r in cohort6 if r["task"].startswith(key + "_")]
        both = [r for r in arm if r["task"] in hist and r.get("onset_quiet", {}).get("epochs_used",0) >= 3]
        reconstructed = [features(r["historical"]) for r in arm if r.get("historical", {}).get("epochs_used",0) >= 3]
        new = [r for r in arm if r.get("onset_quiet", {}).get("epochs_used",0) >= 3]
        output[key] = {"planned": len(arm), "trace_count": sum("onset_quiet" in r for r in arm),
                       "historical_archived": {k:summarize(v[k] for task,v in hist.items()
                                                           if task.startswith(key + "_")) for k in KEYS},
                       "historical_same_rerun_rules": {k:summarize(v.get(k) for v in reconstructed) for k in KEYS},
                       "onset": {k:summarize(features(r["onset_quiet"]).get(k) for r in new) for k in KEYS},
                       "matched_archive": {k: {"peak":summarize(hist[r["task"]][k] for r in both),
                                                "onset":summarize(features(r["onset_quiet"]).get(k) for r in both)}
                                           for k in KEYS}}
        for r in new:
            cases.append({"arm": key, "task": r["task"], **features(r["onset_quiet"]),
                          "source": r["local_source"]})
    result = {"original_and_6": output}
    archival = {r["task"]: r for r in read(PILOT / "ppc_metrics.json")}
    result["pilot_ppc"] = {}
    for key in ("x4", "x7"):
        arm = [r for r in rows if r["dataset"] == "ppc_4plus3" and r["task"].startswith(key + "_")]
        old = [archival[r["task"]] for r in arm]
        new = [r for r in arm if r.get("onset_quiet", {}).get("shape")]
        final = [r for r in new if r["onset_quiet"]["epochs_used"] >= 3]
        official_keys = ("burst_mean_fr_mean", "burst_numsubpeaks_mean")
        result["pilot_ppc"][key] = {
            "planned": len(old), "traces": len(new), "onset_ge3_epochs": len(final),
            "archived_shape": {k:summarize(r.get("shape", {}).get(k) for r in old) for k in KEYS},
            "new_shape_all_finite": {k:summarize(features(r["onset_quiet"]).get(k) for r in new)
                                     for k in KEYS},
            "new_shape_ge3": {k:summarize(features(r["onset_quiet"]).get(k) for r in final) for k in KEYS},
            "official_descriptors_unchanged": {k:summarize(r.get("official", {}).get(k) for r in old)
                                               for k in official_keys},
            "official_descriptors_positive_counts": {
                k:sum(number(r.get("official", {}).get(k)) not in (None, 0) for r in old)
                for k in official_keys},
        }
    with (HERE / "ppc6_onset_per_simulazione.csv").open("w", encoding="utf-8", newline="") as stream:
        csv_keys = list(dict.fromkeys(k for r in cases for k in r))
        writer = csv.DictWriter(stream, csv_keys)
        writer.writeheader()
        writer.writerows(cases)
    return result


def archive_dose_rows():
    folder = Path("C:/Users/franc/OneDrive - Unimore/Desktop/notte taranta")
    path = folder / "report_adattamento_da_condividere.tar.gz"
    import io
    out = []
    with tarfile.open(path, "r:gz") as tar:
        for m in tar:
            if m.isfile() and m.name.count("/") == 1 and Path(m.name).name in (
                    "per_task_screening.csv", "per_task_validation.csv"):
                with tar.extractfile(m) as f:
                    rows = csv.DictReader(io.StringIO(f.read().decode("utf-8-sig")))
                    out.extend({**r, "local_source": f"{path.as_posix()}::{m.name}:{i}"}
                               for i, r in enumerate(rows, 2))
    return out


def seed_table(multi, round_rows):
    data = []
    for r in csv_rows(SEEDS):
        source = (multi if r["label"] == "new" else round_rows).get(
            r["task"] if r["label"] == "new" else r["config_task"]) or {}
        data.append({"task": r["task"], "config": r["config_task"], "role": r["label"],
                     "T": number(r["temporal_max"]), "S_peak": number(r["shape_distance"]),
                     "S_onset": source.get("onset_quiet", {}).get("S"),
                     "duty_fraction": number(r["duty_fraction"]),
                     "hist_source": r["local_source"], "onset_source": source.get("local_source")})
    with (HERE / "multiseed_per_simulazione.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, data[0])
        writer.writeheader()
        writer.writerows(data)
    return {cfg: {k:summarize(r[k] for r in data if r["config"] == cfg and r["role"] == "new")
                  for k in ("T", "S_peak", "S_onset", "duty_fraction")} for cfg in
            ("tr_row0887497", "pert_c06_s010_0018", "pert_c05_s005_0013")}


def dose_table(rows, locale_rows):
    official = {r["task"]:r for r in archive_dose_rows()}
    locale_csv = {r["task"]:r for r in csv_rows(O / "locale0018_review_20261005/per_task_validation.csv")}
    centers = {(r["random_seed"],r["batch_seed"]):task for task,r in locale_csv.items()
               if r["config_id"]=="center_0018"}
    by_task = {r["task"]:r for r in locale_rows}
    replay_rows = []
    for name, previous in official.items():
        if previous["config_id"] != "center_0018" or not name.startswith("center"):
            continue
        equivalent = centers.get((previous["random_seed"],previous["batch_seed"]))
        if equivalent is not None:
            replay_rows.append({**by_task[equivalent], "task":name, "stage":"screening_center_replay"})
    tracked = ("decay_90_10_s", "width_50_s", "occupancy80_first_second", "reverb_count")
    out = []
    for row in [*rows,*replay_rows]:
        r = official.get(row["task"], {})
        out.append({"task": row["task"], "stage": row.get("stage"),
                    "config": r.get("config_id"), "parameter": r.get("parameter") or r.get("dimension_name"),
                    "T": row.get("T"), "S_peak": row.get("historical", {}).get("S"),
                    "S_onset": row.get("onset_quiet", {}).get("S"),
                    **{f"{k}_{b}":features(row[b]).get(k) if b in row else None for b in BRANCHES for k in tracked},
                    "duty_fraction": number(r.get("duty_fraction")), "hist_source":r.get("local_source"),
                    "onset_source":row["local_source"]})
    with (HERE / "dose_risposta_per_simulazione.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, out[0])
        writer.writeheader()
        writer.writerows(out)
    summary = {stage:{k:summarize(r[k] for r in out if r["stage"] == stage)
                      for k in ("T", "S_peak", "S_onset", "duty_fraction")}
               for stage in ("screening", "validation")}
    summary["per_dose"] = {}
    for cfg in dict.fromkeys(r["config"] for r in out):
        group = [r for r in out if r["config"] == cfg and r["stage"] in ("screening","screening_center_replay")]
        if group:
            summary["per_dose"][cfg] = {k:summarize(r[k] for r in group) for k in (
                "T","S_peak","S_onset","duty_fraction",*[f"{key}_{b}" for b in BRANCHES for key in tracked])}
    return summary


def reobservation(ref):
    previous = lines(OBSERVATION_RUN / "ri_osservazione_storico.jsonl")
    current = lines(OBSERVATION_RUN / "ri_osservazione_onset.jsonl")
    fields = ("task", "variant", "repeat")
    old = {(r["task"],r["variant"],int(r["repeat"])):r for r in previous}
    assert len(old)==len(previous)==len(current)
    assert set(old) == {tuple(r[k] for k in fields) for r in current}
    historical_checks = []
    metrics = ("rise_10_90_s","decay_90_10_s","width_50_s","occupancy80_first_second","late_area_fraction",
               "time_above50_postpeak_s","tail_level_2p5_3","reverb_count","profile_rmse")
    variants = ("completa","neuroni64","canali64")
    by_task = {}
    for r in current:
        if r["state"] != "read":
            continue
        archive = old[tuple(r[k] for k in fields)]
        for key, value in r["official"].items():
            previous_value = number(archive.get(key))
            new = number(value)
            if previous_value is not None and new is not None:
                historical_checks.append(abs(previous_value-new))
        if not archive.get("error") and r["historical"]["epochs_used"]>=3:
            for key in metrics:
                previous_value = number(archive.get("shape."+key))
                new = number(features(r["historical"]).get(key))
                if previous_value is not None and new is not None:
                    historical_checks.append(abs(previous_value-new))
        by_task.setdefault(r["task"],{}).setdefault(r["variant"],[]).append(r)
    tables = {}
    for b in BRANCHES:
        reference = features(ref["branches"][b])
        tables[b] = {}
        for k in ("S","profile_rmse",*metrics[:-1]):
            def metric(row):
                if row[b]["epochs_used"]<3:
                    return None
                return row[b]["S"] if k=="S" else features(row[b]).get(k)
            task_values = {task:{v:summarize(metric(r) for r in variants_here.get(v, []))["median"]
                                 for v in variants} for task,variants_here in by_task.items()}
            target = 0 if k in ("S","profile_rmse") else reference[k]
            key_table = {"reference":target, "variants":{
                v:summarize(vals[v] for vals in task_values.values()) for v in variants}}
            for v in variants[1:]:
                shift=[]
                for vals in task_values.values():
                    if vals["completa"] is None or vals[v] is None:
                        continue
                    d0=abs(vals["completa"]-target)
                    if d0>1e-12:
                        shift.append((d0-abs(vals[v]-target))/d0)
                key_table["toward_"+v]=summarize(shift)
            tables[b][k]=key_table
    return {"raw_series_planned":len(current),"tasks":len(by_task),
            "failed":dict(Counter(r.get("error") for r in current if r["state"]!="read")),
            "replication_historical": {"compared":len(historical_checks),
                                        "max_abs_difference":max(historical_checks,default=None),
                                        "matches_1e_8":sum(e<=1e-8 for e in historical_checks)},
            "table":tables}


def local_results():
    rows = lines(AUDIT / "tasks.jsonl")
    valid = {(e["dataset"], e.get("task")) for e in lines(AUDIT / "epochs.jsonl") if e.get("onset_s") is not None}
    blocks = {k:[r for r in rows if r["dataset"] == k] for k in BLOCKS}
    primary = [r for block in blocks.values() for r in block]
    round_rows = {r["task"]:r for r in blocks["round_mirato"] if "onset_quiet" in r}
    ref = read(AUDIT / "reference.json")
    official = ref["source_temporal"]
    pairs = {}
    for name in (*BLOCKS, "total"):
        subset = primary if name == "total" else blocks[name]
        archived = [r for r in subset if all(r["archived_scores"][k] is not None for k in ("T", "S"))]
        pairs[name] = {"primary_all": cohort(subset, valid), "archived_cohort": cohort(archived, valid)}
    src = O / "audit1b_review_20261003/background_summary.json"
    background = read(src)
    out = {"source_T_S": (AUDIT / "tasks.jsonl").as_posix(), "cohorts": pairs,
           "round_duty": {"source": f"{src.as_posix()}:21", "group": background["by_group"]["training_with_subpeaks"],
                          "reference": background["reference_duty_fraction"], "definition_unchanged": True},
           **ppc(rows, ref),
           "pilot_retraining": training_audit(round_rows),
           "multiseed": seed_table({r["task"]:r for r in blocks["multiseed"]}, round_rows),
           "dose_risposta": dose_table(blocks["adattamento"],blocks["round_locale"]),
           "reference": {"official_descriptors":official, **{b: {"epochs": ref["branches"][b]["epochs_used"],
                            "measures": features(ref["branches"][b]),
                            "reverberations": ref["branches"][b]["reverberations"]} for b in BRANCHES}}}
    return out, ref


def main():
    out, ref = local_results()
    src = REMOTE / "ricerca_archivi.jsonl"
    if src.is_file():
        rows = lines(src)
        out["benchmark"] = benchmark_rep(rows, ref)
        extended = {}
        for group in ("benchmark", "posterior", "prior", "mirata", "total"):
            subset = [r for r in rows if group == "total" or r["group"] == group]
            ext = Counter(r.get("archived_state") for r in subset)
            extended[group] = {"target_n": len(subset), "historical_primary": dict(ext),
                               "read": sum(r.get("state") == "read" for r in subset),
                               "issues": dict(Counter(r.get("error") for r in subset if r.get("error"))),
                               "T_S_protocol": {b:counts(subset, b) for b in BRANCHES}}
        out["extended_search"] = extended
    if (OBSERVATION_RUN / "ri_osservazione_onset.jsonl").is_file():
        out["reobservation"] = reobservation(ref)
    (HERE / "numeri_onset.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
