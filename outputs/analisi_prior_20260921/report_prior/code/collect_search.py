#!/usr/bin/env python3
"""Raccoglie anche un run parziale senza caricare AutoMIND o pickle."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import tarfile


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {} if default is None else default


def validation_groups(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r.get("source_candidate_id", "unknown")].append(r)
    result = []
    for cid, group in sorted(grouped.items()):
        valid = [r for r in group if r.get("eligible") and r.get("state") == "evaluated"]
        record = {"source_candidate_id":cid, "runs":len(group), "evaluable":len(valid),
                  "states":dict(Counter(r.get("state", "unknown") for r in group)),
                  "note":"Mediane solo sui run valutabili; leggere sempre il conteggio di fallimenti/arresti."}
        for key in ("timing_score", "height_score", "shape_score", "augmented_score", "peak_rate_median", "normalized_profile_rmse"):
            values = [r[key] for r in valid if r.get(key) is not None]
            record[key+"_median"] = median(values) if values else None
        result.append(record)
    return result


def write_table(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r if not isinstance(r[k], (dict,list))))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value):
    return "—" if value is None else f"{value:.4g}"


def collect(run):
    run=run.resolve()
    state=read(run/"run_status.json")
    job=read(run/"job_exit.json")
    discovery=[read(path) for path in sorted((run/"discovery").glob("*/status.json"))]
    validation=[read(path) for path in sorted((run/"validation").glob("*/status.json"))]
    selection=read(run/"selection.json")
    groups=validation_groups(validation)
    result={"run_status":state, "job_exit":job, "selection":selection, "discovery":discovery, "validation":validation, "validation_groups":groups}
    (run/"REPORT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n",encoding="utf-8")
    lines=["# Esplorazione diretta del prior — pilota morfologico", "",
        f"Stato: {state.get('state','non disponibile')}; exit script: {state.get('exit_code')}; exit job: {job.get('exit_code')}.",
        f"Discovery con stato disponibile: {len(discovery)}/200. Run di verifica con nuovi seed: {len(validation)}.",
        "200 campioni indipendenti dal prior originale, senza condizionamento sul target. Nessun addestramento, nessun dato UTSA.",
        "La forma normalizzata ha una graduatoria dedicata; vengono mantenuti anche controlli sui tempi e sul compromesso tra le tre misure.", "",
        "## Contratto del confronto", "",
        "Il riferimento e quello ufficiale della Demo 2. Le misure di valutazione sono ricalcolate per target e circuiti nella stessa finestra 5.1-200 s con preprocessing armonizzato. Nessuna inferenza dal posterior.",
        "Tre blocchi: tempi (quattro feature), altezza e forma normalizzata. I tre blocchi hanno peso uguale; 25% e 0.1 sono scale convenzionali dichiarate prima dei risultati, NON soglie di validita.",
        "Un punteggio esteso minore puo nascondere un compromesso: leggere sempre i tre componenti. Nessuna graduatoria validata automaticamente come miglioramento scientifico.",
        "Il rate del target e per elettrodo e quello simulato per neurone registrato: il confronto di altezza resta esplorativo.", "",
        "## Discovery", "", "| Braccio | Run | Valutabili | Stati |", "|---|---:|---:|---|"]
    for arm in ("prior",):
        rs=[r for r in discovery if r.get("arm")==arm]
        lines.append(f"| {arm} | {len(rs)} | {sum(bool(r.get('eligible')) for r in rs)} | {dict(Counter(r.get('state') for r in rs))} |")
    lines += ["", "## Selezione congelata prima dei nuovi seed", "", "| Circuito | Braccio | Criteri che lo hanno selezionato |", "|---|---|---|"]
    for r in selection.get("selected_before_validation",[]):
        lines.append(f"| {r['candidate_id']} | {r['arm']} | {', '.join(r['selected_by'])} |")
    lines += ["", "Controlli: old_001 del benchmark e high_density_018 / high_density_043 dello step 2. Parametri congelati, risimulati con gli stessi tre nuovi semi dei selezionati dal prior.", "",
        "## Ripetizione con tre nuovi seed", "", "Mediane dei soli run valutabili; il numero valutabile/3 e parte del risultato e non va ignorato.", "",
        "| Circuito | Valutabili/3 | Tempi | Altezza | Forma | Esteso |", "|---|---:|---:|---:|---:|---:|"]
    for g in groups:
        vals=[fmt(g[k+"_median"]) for k in ("timing_score","height_score","shape_score","augmented_score")]
        lines.append(f"| {g['source_candidate_id']} | {g['evaluable']}/3 | "+" | ".join(vals)+" |")
    lines += ["", "Tre seed misurano solo stabilita stocastica su questa registrazione; non dimostrano generalizzazione o una probabilita di successo robusta. Non selezionare nuovi vincitori sui seed di verifica.",
        "Se un braccio non fornisce circuiti valutabili, questo esito va riportato: non vengono sostituiti a posteriori con campioni extra.",
        "Gli arresti anticipati originali restano attivi: non sappiamo se quei circuiti avrebbero sviluppato burst piu tardi. Duecento campioni in 28 dimensioni non esauriscono il prior; un risultato negativo non dimostra impossibilita del simulatore. Nessuna probabilita posteriore e stimata da questo screening.",
        f"Input protetti controllati: {state.get('protected_inputs_checked')}; modificati: {state.get('changed_inputs',[])}.",
        "Figure e profili mostrano i selezionati e i run di verifica. Pickle delle simulazioni, parametri e log completi restano sull'HPC.", ""]
    if state.get("error"):
        lines += ["```text", state["error"], "```"]
    (run/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (run/"tables").mkdir(exist_ok=True)
    write_table(run/"tables/discovery_summary.csv",discovery)
    write_table(run/"tables/validation_summary.csv",validation)
    write_table(run/"tables/validation_groups.csv",groups)
    log_paths=list(run.glob("*.err"))+list(run.glob("*.out"))
    for directory in ("discovery","validation"):
        log_paths += list((run/directory).glob("*/*.log"))
    tails=[]
    for path in sorted(log_paths):
        with path.open("rb") as f:
            f.seek(max(0,path.stat().st_size-2500))
            tails.append(str(path.relative_to(run))+"\n"+f.read().decode("utf-8",errors="replace"))
    (run/"log_tails.txt").write_text("\n\n".join(tails),encoding="utf-8")
    chosen=[]
    for directory in (run,run/"code",run/"tables",run/"provenance",run/"target",run/"figures",run/"historical_baseline"):
        chosen += [f for f in directory.glob("*") if f.suffix in (".json",".csv",".md",".txt",".py",".sh",".slurm",".png",".pdf",".npz") or f.name=="SHA256SUMS"]
    selected_ids={r['candidate_id'] for r in selection.get("selected_before_validation",[])}
    for directory in ("discovery","validation"):
        for folder in (run/directory).glob("*"):
            chosen += list(folder.glob("*.json"))
            if directory=="validation" or folder.name in selected_ids:
                chosen += list(folder.glob("profile.npz"))
    archive=run/"report_prior_da_condividere.tar.gz"
    with tarfile.open(archive,"w:gz") as tar:
        for f in sorted(set(chosen)):
            if f.is_file() and not f.is_symlink():
                tar.add(f,arcname="report_prior/"+f.relative_to(run).as_posix(),recursive=False)
    print("ARCHIVIO:",archive)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    collect(parser.parse_args().run)
