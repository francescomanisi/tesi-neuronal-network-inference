#!/usr/bin/env python3
"""Audit di riproduzione delle 6 feature ufficiali del Job 1 (solo JSON).

Cosa fa, senza toccare le tracce:

- confronta le feature ORIGINALI (`plan.json -> tasks[].features_csv`) con le
  feature OSSERVATE dalla risimulazione (`features/<task>.json -> official`);
- per ogni feature salva originale, osservato, errore con segno, errore assoluto,
  errore relativo con DENOMINATORE ESPLICITO, flag di originale vicino a zero e
  scostamento diviso per la scala di screening CONGELATA del contratto;
- tiene separato un ricalcolo fedele della formula del Job 1 (denominatore con
  pavimento 1e-9) per verificare che i conteggi aggregati coincidano con il
  rapporto verificato del Job 1;
- stratifica per sottopicchi, gruppo, seme di batch disponibile, e verifica semi
  e theta quando sono presenti nei JSON (nessun unpickle, nessun Brian2);
- confronta la compatibilita' temporale delle feature ORIGINALI e di quelle
  CORRENTI contro il riferimento, con la regola congelata del Job 1.

Le feature ufficiali NON si possono ricalcolare dalla sola traccia di rate: qui
non si inventa un surrogato e la limitazione e' dichiarata nel rapporto.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

import audit_contract as ac
import feature_contract as fc
import round_protocol as rp

# Pavimento usato dalla formula del Job 1 (`run_round.reproduction_diff`): serve
# solo a riprodurre i conteggi archiviati, non e' la misura dell'audit.
JOB1_RELATIVE_FLOOR = 1e-9


class ReproductionError(ValueError):
    """Dato incoerente nell'audit di riproduzione."""


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def near_zero_threshold(name):
    """Soglia dichiarata (nel contratto) per l'originale vicino a zero."""
    rule = ac.REPRODUCTION["near_zero_rule"]
    if name not in rule:
        raise ReproductionError("Feature senza soglia di vicino-zero: " + str(name))
    return float(rule[name])


def screening_scale(name):
    """(tipo, valore) della scala di screening congelata per una feature."""
    scale = fc.FEATURE_SCALE[name]
    if scale == "ratio_log_1.25":
        return scale, math.log(1.25)
    if scale.startswith("abs_"):
        return scale, float(scale.split("_", 1)[1])
    raise ReproductionError("Scala di screening sconosciuta: " + str(scale))


def contract_screening_error(observed, original, names):
    """Errore di screening del contratto per UNA riga, con fallback esplicito.

    Riusa `feature_contract.screening_error`: e' la definizione congelata, non una
    formula riscritta. Se il contratto rifiuta un valore fuori dominio, la singola
    feature viene marcata con il motivo invece di far fallire le altre.
    """
    names = list(names)
    values = np.asarray([[observed[name] for name in names]], dtype=float)
    target = np.asarray([original[name] for name in names], dtype=float)
    try:
        return dict(zip(names, np.asarray(fc.screening_error(values, names, target),
                                          dtype=float).reshape(-1).tolist())), {}
    except fc.ContractError as exc:
        errors, reasons = {}, {}
        for index, name in enumerate(names):
            try:
                single = fc.screening_error(
                    values[:, index:index + 1], [name], target[index:index + 1])
                errors[name] = float(np.asarray(single).reshape(-1)[0])
            except fc.ContractError as inner:
                errors[name] = None
                reasons[name] = type(inner).__name__ + ": " + str(inner)
        if not reasons:
            reasons["_contract"] = str(exc)
        return errors, reasons


def feature_row(name, original, observed):
    """Riga per una feature: valori, errori, denominatore, flag e scala."""
    original = _finite(original)
    observed = _finite(observed)
    kind, scale_value = screening_scale(name)
    row = {
        "feature": name,
        "original": original,
        "observed": observed,
        "signed_error": None,
        "abs_error": None,
        "relative_error": None,
        "relative_error_denominator": None,
        "near_zero_original": None,
        "screening_scale": kind,
        "screening_scale_value": scale_value,
        "screening_error_contract": None,
        "note": None,
    }
    if original is None or observed is None:
        row["note"] = "originale o osservato mancante"
        return row
    signed = observed - original
    row["signed_error"] = signed
    row["abs_error"] = abs(signed)
    denominator = abs(original)
    row["relative_error_denominator"] = denominator
    row["near_zero_original"] = bool(denominator <= near_zero_threshold(name))
    if denominator > 0:
        row["relative_error"] = abs(signed) / denominator
    else:
        row["note"] = "denominatore nullo: errore relativo null (mai infinito)"
    try:
        errors, reasons = contract_screening_error({name: observed},
                                                   {name: original}, [name])
        row["screening_error_contract"] = errors.get(name)
        if reasons.get(name):
            row["note"] = (row["note"] + "; " if row["note"] else "") + reasons[name]
    except Exception as exc:  # pragma: no cover - difesa in profondita'
        row["note"] = (row["note"] + "; " if row["note"] else "") + \
            type(exc).__name__ + ": " + str(exc)
    return row


def job1_style_relative_diff(features_csv, features_sim):
    """Formula del Job 1 (`run_round.reproduction_diff`), ricopiata per verifica.

    Serve SOLO a verificare che i conteggi aggregati coincidano con il rapporto
    verificato del Job 1: la misura dell'audit resta quella con denominatore
    esplicito e flag di vicino-zero.
    """
    if not features_csv or not features_sim:
        return None
    diffs = {}
    for name in fc.FEATURES_6:
        csv_value = features_csv.get(name)
        sim_value = features_sim.get(name)
        if csv_value is None or sim_value is None:
            continue
        scale = max(abs(float(csv_value)), JOB1_RELATIVE_FLOOR)
        diffs[name] = abs(float(sim_value) - float(csv_value)) / scale
    values = list(diffs.values())
    if len(values) != 6:
        # Come il Job 1: senza TUTTE e sei le feature la riga non e' confrontabile.
        return None
    return {"per_feature_relative_diff": diffs,
            "max_relative_diff": float(max(values)),
            "n_features": len(values),
            "reproduced_exact": max(values) < 1e-6,
            "within_5pct": max(values) < 0.05}


def _seed_report(plan_task, task_json, analysis_json, features_json):
    """Confronto semi/theta fra piano e JSON disponibili (nessun unpickle)."""
    report = {"random_seed_plan": plan_task.get("random_seed"),
              "batch_seed_plan": plan_task.get("batch_seed"),
              "random_seed_task_json": ((task_json or {}).get("seeds") or {}).get(
                  "random_seed"),
              "batch_seed_task_json": ((task_json or {}).get("seeds") or {}).get(
                  "batch_seed"),
              "random_seed_analysis_json": (analysis_json or {}).get("random_seed"),
              "random_seed_features_json": (features_json or {}).get("random_seed"),
              "seed_mismatches": [], "missing_seed_records": [],
              "theta_checked": False, "theta_n": None, "theta_matches": None,
              "theta_max_abs_diff": None}
    pairs = (("random_seed", plan_task.get("random_seed"),
              (task_json or {}).get("seeds", {}).get("random_seed")),
             ("batch_seed", plan_task.get("batch_seed"),
              (task_json or {}).get("seeds", {}).get("batch_seed")),
             ("random_seed", plan_task.get("random_seed"),
              (analysis_json or {}).get("random_seed")),
             ("random_seed", plan_task.get("random_seed"),
              (features_json or {}).get("random_seed")))
    for name, expected, observed in pairs:
        if expected is None or observed is None:
            report["missing_seed_records"].append(name)
            continue
        if int(expected) != int(observed):
            report["seed_mismatches"].append(
                {"seed": name, "plan": int(expected), "record": int(observed)})
    theta_plan = plan_task.get("theta")
    theta_record = (features_json or {}).get("theta") \
        if isinstance(features_json, dict) else None
    if theta_plan is not None and theta_record is not None:
        plan = np.asarray(theta_plan, dtype=float).reshape(-1)
        record = np.asarray(theta_record, dtype=float).reshape(-1)
        report["theta_checked"] = True
        report["theta_n"] = int(plan.size)
        if plan.shape != record.shape:
            report["theta_matches"] = False
        else:
            difference = float(np.max(np.abs(plan - record))) if plan.size else 0.0
            report["theta_max_abs_diff"] = difference
            report["theta_matches"] = bool(difference == 0.0)
    return report


def audit_task(plan_task, features_json, task_json=None, analysis_json=None,
               reference_official=None):
    """Riga di audit per un task; `features_json` puo' mancare (task non analizzato)."""
    task = plan_task.get("task")
    original = plan_task.get("features_csv") or {}
    observed = (features_json or {}).get("official") or {}
    rows = [feature_row(name, original.get(name), observed.get(name))
            for name in fc.FEATURES_6]
    compared = [row for row in rows if row["observed"] is not None
                and row["original"] is not None]
    explicit = [row["relative_error"] for row in compared
                if row["relative_error"] is not None]
    absolute = [row["abs_error"] for row in compared if row["abs_error"] is not None]
    contract = [row["screening_error_contract"] for row in rows
                if row["screening_error_contract"] is not None]
    job1_style = job1_style_relative_diff(original, observed) if observed else None
    record = {
        "task": task,
        "group": plan_task.get("group"),
        "stratum": plan_task.get("stratum"),
        "group_label": rp.group_label(plan_task),
        "split": plan_task.get("split"),
        "row_id": plan_task.get("row_id"),
        "circuit": plan_task.get("circuit", plan_task.get("row_id")),
        "replicate": plan_task.get("replicate"),
        "sigma": plan_task.get("sigma"),
        "center_rank": plan_task.get("center_rank"),
        "state": (features_json or {}).get("state", "missing_features_json"),
        "burst_count": (analysis_json or {}).get("burst_count"),
        "has_original_features": bool(any(row["original"] is not None for row in rows)),
        "n_features_compared": len(compared),
        "max_explicit_relative_error": float(max(explicit)) if explicit else None,
        "max_abs_error": float(max(absolute)) if absolute else None,
        "max_contract_screening_error": float(max(contract)) if contract else None,
        "explicit_exact": (len(compared) == 6 and bool(explicit)
                           and max(explicit) < ac.REPRODUCTION[
                               "exact_relative_tolerance"]),
        "explicit_within_5pct": (len(compared) == 6 and bool(explicit)
                                 and max(explicit) < ac.REPRODUCTION[
                                     "within_relative_tolerance"]),
        "near_zero_features": [row["feature"] for row in rows
                               if row["near_zero_original"]],
        "missing_features": [row["feature"] for row in rows
                             if row["observed"] is None or row["original"] is None],
        "job1_style": job1_style,
        "recorded_reproduction": (features_json or {}).get("reproduction"),
        "seeds": _seed_report(plan_task, task_json, analysis_json, features_json),
        "features": rows,
    }
    record["temporal"] = temporal_compatibility(
        original, observed, reference_official)
    return record


def temporal_compatibility(original, observed, reference_official):
    """Compatibilita' temporale delle feature ORIGINALI e CORRENTI (regola Job 1)."""
    names = list(fc.FEATURES_4)
    out = {"features": names, "threshold": rp.JOINT["temporal_threshold"],
           "original": None, "observed": None, "agreement": None}
    if not reference_official:
        return out
    target = np.asarray([reference_official.get(name) for name in names], dtype=float)
    if not np.isfinite(target).all():
        return out

    def _errors(source):
        if not source or any(source.get(name) is None for name in names):
            return None, [name for name in names if source.get(name) is None]
        try:
            values = np.asarray([[float(source[name]) for name in names]], dtype=float)
            errors = np.asarray(fc.screening_error(values, names, target),
                                dtype=float).reshape(-1)
        except fc.ContractError as exc:
            return None, ["contratto: " + str(exc)]
        if not np.isfinite(errors).all():
            return None, ["errore non finito"]
        return errors, []

    for label, source in (("original", original), ("observed", observed)):
        errors, reasons = _errors(source)
        if errors is None:
            out[label] = {"temporal_compatible": None, "reason": "; ".join(reasons)}
            continue
        out[label] = {"temporal_compatible": bool(
            np.all(errors < rp.JOINT["temporal_threshold"])),
            "max_temporal_error": float(np.max(errors)),
            "per_feature": dict(zip(names, errors.tolist()))}
    if isinstance(out["original"], dict) and isinstance(out["observed"], dict) \
            and "temporal_compatible" in out["original"] \
            and "temporal_compatible" in out["observed"]:
        out["agreement"] = bool(out["original"]["temporal_compatible"]
                                == out["observed"]["temporal_compatible"])
    return out


def aggregate(records):
    """Conteggi per strato/gruppo + verifica dei conteggi archiviati del Job 1."""
    summary = {"n_tasks": len(records), "n_with_observed": 0,
               "n_no_original_features": 0,
               "n_exact_explicit": 0, "n_within_5pct_explicit": 0,
               "n_job1_style_compared": 0,
               "n_exact_job1_style": 0, "n_within_5pct_job1_style": 0,
               "n_missing_observed": 0, "n_seed_mismatch": 0,
               "n_seed_records_missing": 0, "n_theta_checked": 0,
               "n_theta_mismatch": 0, "by_group": {}, "by_stratum": {},
               "by_batch_seed_present": {}, "temporal_original": 0,
               "temporal_observed": 0, "temporal_agreement": 0,
               "temporal_disagreement": 0, "temporal_comparable": 0,
               "state_counts": {}}
    for record in records:
        summary["state_counts"][record["state"]] = \
            summary["state_counts"].get(record["state"], 0) + 1
        if not record.get("has_original_features"):
            summary["n_no_original_features"] += 1
        elif record["n_features_compared"] == 0:
            summary["n_missing_observed"] += 1
        else:
            summary["n_with_observed"] += 1
            summary["n_exact_explicit"] += int(bool(record["explicit_exact"]))
            summary["n_within_5pct_explicit"] += int(
                bool(record["explicit_within_5pct"]))
        job1_style = record.get("job1_style") or {}
        summary["n_exact_job1_style"] += int(bool(job1_style.get("reproduced_exact")))
        summary["n_within_5pct_job1_style"] += int(bool(job1_style.get("within_5pct")))
        if record.get("job1_style") is not None:
            summary["n_job1_style_compared"] += 1
        seeds = record.get("seeds") or {}
        summary["n_seed_mismatch"] += len(seeds.get("seed_mismatches") or [])
        summary["n_seed_records_missing"] += len(seeds.get("missing_seed_records") or [])
        if seeds.get("theta_checked"):
            summary["n_theta_checked"] += 1
            if not seeds.get("theta_matches"):
                summary["n_theta_mismatch"] += 1
        temporal = record.get("temporal") or {}
        original_flag = (temporal.get("original") or {}).get("temporal_compatible")
        observed_flag = (temporal.get("observed") or {}).get("temporal_compatible")
        if original_flag is not None and observed_flag is not None:
            summary["temporal_comparable"] += 1
            summary["temporal_original"] += int(bool(original_flag))
            summary["temporal_observed"] += int(bool(observed_flag))
            if temporal.get("agreement"):
                summary["temporal_agreement"] += 1
            else:
                summary["temporal_disagreement"] += 1
        for key in ("by_group", "by_stratum"):
            bucket = summary[key].setdefault(
                record["group_label"] if key == "by_group" else record["stratum"],
                {"n": 0, "n_with_observed": 0, "n_exact_explicit": 0,
                 "n_within_5pct_explicit": 0, "n_exact_job1_style": 0,
                 "n_within_5pct_job1_style": 0})
            bucket["n"] += 1
            if record["n_features_compared"]:
                bucket["n_with_observed"] += 1
                bucket["n_exact_explicit"] += int(bool(record["explicit_exact"]))
                bucket["n_within_5pct_explicit"] += int(
                    bool(record["explicit_within_5pct"]))
            bucket["n_exact_job1_style"] += int(
                bool(job1_style.get("reproduced_exact")))
            bucket["n_within_5pct_job1_style"] += int(
                bool(job1_style.get("within_5pct")))
        present = "present" if (record.get("seeds") or {}).get(
            "batch_seed_task_json") is not None else "missing"
        bucket = summary["by_batch_seed_present"].setdefault(
            present, {"n": 0, "n_exact_explicit": 0, "n_within_5pct_explicit": 0})
        bucket["n"] += 1
        bucket["n_exact_explicit"] += int(bool(record["explicit_exact"]))
        bucket["n_within_5pct_explicit"] += int(bool(record["explicit_within_5pct"]))
    summary["n_exact_explicit_over_with_observed"] = [
        int(summary["n_exact_explicit"]), int(summary["n_with_observed"])]
    summary["n_within_5pct_explicit_over_with_observed"] = [
        int(summary["n_within_5pct_explicit"]), int(summary["n_with_observed"])]
    summary["feature_error_histograms"] = feature_histograms(records)
    return summary


def _log_bins(values, count=24):
    """Bordi logaritmici dichiarati per gli istogrammi degli errori."""
    array = np.asarray([value for value in values if value is not None], dtype=float)
    array = array[np.isfinite(array)]
    if not array.size:
        return np.linspace(0.0, 1.0, count + 1)
    upper = float(array.max())
    if upper <= 0:
        return np.linspace(0.0, 1.0, count + 1)
    return np.logspace(np.log10(max(upper / 1e3, 1e-12)), np.log10(upper), count + 1)


def feature_histograms(records):
    """Istogrammi compatti (per feature, misura e strato) usati dalle figure."""
    output = {}
    for name in fc.FEATURES_6:
        entry = {"n_near_zero": 0, "n_missing": 0}
        for metric in ("abs_error", "screening_error_contract"):
            per_group = {}
            for record in records:
                for row in record["features"]:
                    if row["feature"] != name or row[metric] is None:
                        continue
                    per_group.setdefault(record["group_label"], []).append(
                        float(row[metric]))
            values = [value for group in per_group.values() for value in group]
            edges = _log_bins(values)
            entry[metric] = {
                "bin_edges": [float(value) for value in edges],
                "n": len(values),
                "by_group": {group: np.histogram(group_values, bins=edges)[0].tolist()
                             for group, group_values in per_group.items()},
            }
        for record in records:
            for row in record["features"]:
                if row["feature"] != name:
                    continue
                entry["n_near_zero"] += int(bool(row["near_zero_original"]))
                entry["n_missing"] += int(row["observed"] is None
                                          or row["original"] is None)
        output[name] = entry
    return output


def compare_with_prior(summary, prior_reproduction):
    """Confronto dichiarato con i conteggi verificati del Job 1."""
    if not prior_reproduction:
        return {"state": "prior_report_not_available"}
    pairs = (("n_compared", "n_job1_style_compared"),
             ("n_reproduced_exact", "n_exact_job1_style"),
             ("n_within_5pct", "n_within_5pct_job1_style"))
    report = {"state": "compared", "prior": {}, "audit": {}, "matches": {}}
    for prior_key, audit_key in pairs:
        prior_value = prior_reproduction.get(prior_key)
        report["prior"][prior_key] = prior_value
        report["audit"][prior_key] = summary.get(audit_key)
        report["matches"][prior_key] = (prior_value is not None
                                        and prior_value == summary.get(audit_key))
    report["all_match"] = all(report["matches"].values())
    return report


def top_examples(records, limit=None):
    """Prime discrepanze per scala del contratto e, separatamente, in assoluto."""
    limit = int(limit or ac.REPRODUCTION["top_examples"])
    by_contract, by_absolute, by_explicit_relative = [], [], []
    for record in records:
        if record["n_features_compared"] == 0:
            continue
        entry = {"task": record["task"], "group_label": record["group_label"],
                 "stratum": record["stratum"], "state": record["state"],
                 "worst_feature_contract": None, "worst_feature_absolute": None,
                 "worst_feature_relative": None}
        contract_rows = [row for row in record["features"]
                         if row["screening_error_contract"] is not None]
        if contract_rows:
            worst = max(contract_rows, key=lambda row: row["screening_error_contract"])
            entry["worst_feature_contract"] = {
                "feature": worst["feature"], "original": worst["original"],
                "observed": worst["observed"],
                "screen_error_contract": worst["screening_error_contract"],
                "abs_error": worst["abs_error"],
                "near_zero_original": worst["near_zero_original"]}
            by_contract.append(entry)
        absolute_rows = [row for row in record["features"]
                         if row["abs_error"] is not None]
        if absolute_rows:
            worst = max(absolute_rows, key=lambda row: row["abs_error"])
            entry["worst_feature_absolute"] = {
                "feature": worst["feature"], "original": worst["original"],
                "observed": worst["observed"], "abs_error": worst["abs_error"],
                "relative_error": worst["relative_error"],
                "near_zero_original": worst["near_zero_original"]}
            by_absolute.append(entry)
        relative_rows = [row for row in record["features"]
                         if row["relative_error"] is not None
                         and not row["near_zero_original"]]
        if relative_rows:
            worst = max(relative_rows, key=lambda row: row["relative_error"])
            entry["worst_feature_relative"] = {
                "feature": worst["feature"], "original": worst["original"],
                "observed": worst["observed"], "relative_error": worst["relative_error"],
                "relative_error_denominator": worst["relative_error_denominator"],
                "abs_error": worst["abs_error"], "near_zero_original": False}
            by_explicit_relative.append(entry)
    def _rank(items, key):
        return sorted(items, key=lambda item: -abs(
            (item[key] or {}).get(
                "screen_error_contract" if key == "worst_feature_contract"
                else ("abs_error" if key == "worst_feature_absolute"
                      else "relative_error"), 0.0)))[:limit]
    return {"by_contract_screening_error": _rank(by_contract, "worst_feature_contract"),
            "by_absolute_error": _rank(by_absolute, "worst_feature_absolute"),
            "by_explicit_relative_error_excluding_near_zero":
                _rank(by_explicit_relative, "worst_feature_relative"),
            "note": ("un errore relativo esploso su un originale vicino a zero NON e' "
                     "presentato come errore assoluto grande; le tre liste sono "
                     "separate e riportano il denominatore")}


def write_rows_csv(path, records):
    """CSV per task con le sei feature in colonne esplicite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["task", "group", "group_label", "stratum", "split", "row_id",
               "circuit", "replicate", "sigma", "center_rank", "state",
               "burst_count", "n_features_compared", "max_explicit_relative_error",
               "max_abs_error", "max_contract_screening_error", "explicit_exact",
               "explicit_within_5pct", "job1_exact", "job1_within_5pct",
               "near_zero_features", "temporal_original_compatible",
               "temporal_observed_compatible", "temporal_agreement",
               "seed_mismatches", "theta_checked", "theta_matches"]
    for name in fc.FEATURES_6:
        for prefix in ("original_", "observed_", "signed_error_", "abs_error_",
                       "relative_error_", "relative_error_denominator_",
                       "screening_error_contract_"):
            columns.append(prefix + name)
        columns.append("near_zero_original_" + name)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in columns}
            row["job1_exact"] = (record.get("job1_style") or {}).get("reproduced_exact")
            row["job1_within_5pct"] = (record.get("job1_style") or {}).get("within_5pct")
            row["near_zero_features"] = "|".join(record.get("near_zero_features") or [])
            temporal = record.get("temporal") or {}
            row["temporal_original_compatible"] = \
                (temporal.get("original") or {}).get("temporal_compatible")
            row["temporal_observed_compatible"] = \
                (temporal.get("observed") or {}).get("temporal_compatible")
            row["temporal_agreement"] = temporal.get("agreement")
            seeds = record.get("seeds") or {}
            row["seed_mismatches"] = len(seeds.get("seed_mismatches") or [])
            row["theta_checked"] = seeds.get("theta_checked")
            row["theta_matches"] = seeds.get("theta_matches")
            for item in record["features"]:
                for prefix in ("original", "observed", "signed_error", "abs_error",
                               "relative_error", "relative_error_denominator",
                               "screening_error_contract", "near_zero_original"):
                    row[prefix + "_" + item["feature"]] = item[prefix]
            writer.writerow(row)
    return path


def audit_round(round_run, out_dir, limit=None, prior_summary=None,
                max_tasks=None):
    """Esegue l'audit di riproduzione sul run salvato e scrive gli artefatti.

    Solo JSON del run: nessuna traccia, nessun ricalcolo delle feature ufficiali.
    """
    round_run = Path(round_run)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = read_json(round_run / "plan.json")
    if not isinstance(plan, dict) or not plan.get("tasks"):
        raise ReproductionError("plan.json assente o senza task in " + str(round_run))
    reference = read_json(round_run / "reference_features.json", {}) or {}
    reference_official = reference.get("official") or {}
    features_dir = round_run / "features"
    tasks = plan["tasks"]
    if max_tasks:
        tasks = tasks[:int(max_tasks)]
    records = []
    for index, plan_task in enumerate(tasks, start=1):
        task = plan_task.get("task")
        features_json = read_json(features_dir / (str(task) + ".json"))
        task_json = read_json(round_run / "tasks" / str(task) / "task.json")
        analysis_json = read_json(round_run / "tasks" / str(task) / "analysis.json")
        records.append(audit_task(plan_task, features_json, task_json, analysis_json,
                                  reference_official=reference_official))
        if index % 500 == 0:
            print("riproduzione: %d/%d task" % (index, len(tasks)))
    summary = aggregate(records)
    summary["inputs"] = {"round_run": str(round_run),
                         "plan_tasks": len(plan["tasks"]),
                         "analyzed": len(records),
                         "reference_official_present": bool(reference_official)}
    prior = prior_summary if prior_summary is not None else read_json(
        round_run / "round_mirato_summary.json", {})
    summary["prior_report_check"] = compare_with_prior(
        summary, (prior or {}).get("reproduction"))
    summary["limitation"] = ac.REPRODUCTION["official_recompute"]
    write_rows_csv(out_dir / "reproduction_rows.csv", records)
    examples = top_examples(records, limit)
    return {"records": records, "summary": summary, "examples": examples,
            "rows_csv": str(out_dir / "reproduction_rows.csv")}
