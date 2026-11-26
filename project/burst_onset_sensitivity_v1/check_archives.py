"""Recount archived scores and trace-retention metadata directly from reports."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import tarfile

from run_audit import as_number, counts
from onset_analysis import temporal_distance

ARCHIVES = {
    "round_mirato": "round_mirato_da_condividere.tar.gz",
    "multiseed": "report_multiseed_da_condividere.tar.gz",
    "round_locale": "report_round_locale0018_da_condividere.tar.gz",
    "adattamento": "report_adattamento_da_condividere.tar.gz",
    "ppc_4plus3": "report_posterior_4plus3_da_condividere.tar.gz",
}


def extract_metadata(path):
    tables, analyses, traces, analysis_lines = {}, {}, [], {}
    with tarfile.open(path, "r|gz") as archive:
        for m in archive:
            if not m.isfile():
                continue
            name = Path(m.name).name
            if name == "rate_trace.npz":
                traces.append(m.name)
            elif name == "analysis.json" and ("/tasks/" in m.name or "/ppc/" in m.name):
                raw = archive.extractfile(m).read().decode("utf-8-sig")
                analyses[Path(m.name).parent.name] = json.loads(raw)
                analysis_lines[Path(m.name).parent.name] = next((i for i, line in enumerate(raw.splitlines(), 1)
                    if '"trace_saved"' in line), None)
            elif name in ("per_task_new_features.csv", "shape_ranking.csv", "per_task_multiseed.csv",
                          "per_task_screening.csv", "per_task_validation.csv"):
                handle = io.StringIO(archive.extractfile(m).read().decode("utf-8-sig"), newline="")
                tables[name] = list(csv.DictReader(handle))
    return tables, analyses, traces, analysis_lines


def baseline_summary(analyses, excluded):
    """Historical baseline ratio is observable in metadata even without a trace."""
    stored = [entry for key, entry in analyses.items() if key not in excluded]
    quality = [entry["quality"] for entry in stored if "quality" in entry]
    events = [e for q in quality for e in q.get("rows", [])]

    def classify(rows):
        measurable = [(as_number(e.get("baseline_rate")), as_number(e.get("peak_rate")), e)
                      for e in rows]
        measurable = [(b,p,e) for b,p,e in measurable if b is not None and p is not None and p > 0]
        high = [e for b,p,e in measurable if b > .2 * p]
        return {"epochs": len(rows), "baselines_measurable": len(measurable), "above_20pct": len(high),
                "fraction_above_20pct": len(high) / len(measurable) if measurable else None,
                "missing_rise": sum(e.get("rise_10_90_s") is None for _,_,e in measurable),
                "high_baseline_missing_rise": sum(e.get("rise_10_90_s") is None for e in high)}

    return {"trace_records": len(stored), "records_with_quality_rows": len(quality),
            "all_archived_epochs": classify(events),
            "qc_accepted_epochs": classify([e for e in events if e.get("qc_accepted")])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archives", type=Path, required=True)
    ap.add_argument("--reference-summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    official = json.loads(args.reference_summary.read_text(encoding="utf-8"))["reference_features"]["official"]
    results, all_rows = {}, []
    for label, filename in ARCHIVES.items():
        path = (args.archives / filename).resolve()
        tables, analysis, traces, lines = extract_metadata(path)
        excluded = set()
        if label == "round_mirato":
            ranks = {r["task"]: r for r in tables["shape_ranking.csv"]}
            entries = []
            for r in tables["per_task_new_features.csv"]:
                t_score = temporal_distance({k: r.get("official_" + k) for k in official}, official)
                entries.append({"T": t_score, "historical": {"S": as_number(ranks.get(r["task"], {}).get("shape_distance"))}})
        elif label != "ppc_4plus3":
            entries = []
            for table, rows in tables.items():
                for r in rows:
                    if ((label == "multiseed" and r.get("label") != "new") or
                        (label == "adattamento" and table == "per_task_screening.csv" and r.get("config_id") == "center_0018")):
                        excluded.add(r["task"])
                        continue
                    entries.append({"T": as_number(r.get("temporal_max")),
                                    "historical": {"S": as_number(r.get("shape_distance"))}})
        else:
            entries = []
        states = Counter(row.get("state") for key, row in analysis.items() if key not in excluded and row.get("trace_saved") is True)
        results[label] = {"archive": str(path), "traces_in_archive": len(traces), "analysis_files": len(analysis),
                          "trace_saved_metadata_excluding_replays": sum(states.values()), "trace_states": dict(states),
                          "trace_metadata_line_numbers": dict(Counter(lines.values())),
                          "archived_scores": counts(entries, "historical"), "replays_excluded": len(excluded),
                          "historical_baseline": baseline_summary(analysis, excluded)}
        all_rows.extend(entries)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump({"datasets": results, "archive_T_S_recount": counts(all_rows, "historical")}, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
