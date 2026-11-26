#!/usr/bin/env python3
"""Preflight sul nodo di login: nessuna simulazione, nessun addestramento.

Controlla, con errori espliciti e senza percorsi "best effort":

* integrita del pacchetto (SHA256 + terminatori LF) e degli helper congelati;
* presenza e hash del prior, del **dizionario MK1 dell'autore** e dell'arte fatto
  derivato del run NSF;
* **cablaggio delle opzioni**: il backend MK1 deve costruirsi sull'artefatto
  dell'autore e deve RIFIUTARE l'`analysis_options.pickle` derivato (che ha
  `analysis_window` esplicita e `do_pca` disattivato): se il derivato venisse
  accettato il preflight si ferma, perche significherebbe che il backend sta
  leggendo l'artefatto sbagliato;
* presenza dei tre file di staging della piscina QC (102.526 righe attese);
* censimento del run B originale (un solo candidato valido) e presenza dei raw;
* presenza degli otto ingressi UTSA (meta.toml) e dei 60 canali;
* import reali di AutoMIND, Brian2, torch, sbi, scipy e matplotlib;
* facoltativo: confronto con l'impronta degli ingressi di un run esistente
  (`--compare-fingerprint`), che il launcher usa PRIMA di inviare un job di ripresa.
"""
import argparse
import json
from pathlib import Path

import cohort
import feature_contract as fc
import mk1_backend
import observation
import prior_guard
import run_identity
import sbi_env
import verifica_pacchetto

BASE_DEFAULT = "/scratch1/fmanisi/automind_sara_test"
NSF_RUN_DEFAULT = "nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o"
PARAMS_RELATIVE = "demo2_data/5065886_MK1_params_dict_analysis_updated.pickle"
PARAMS_SHA = "fed9705649ad395e495491f534a94977368fdbc7759495f318f13bc83420f38f"
PRIOR_RELATIVE = "demo2_data/5065886_prior.pickle"
PRIOR_SHA = "a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279"
NSF_OPTIONS_RELATIVE = "target/analysis_options.pickle"
POOL_ROWS_EXPECTED = 102526
EXIT_FINGERPRINT_MISMATCH = 4


class PreflightError(RuntimeError):
    pass


def fingerprint_paths(base, nsf_run, prior, mk1_options, nsf_options, b_run, entries):
    paths = {
        "staged/train.npz": Path(nsf_run) / "staged" / "train.npz",
        "staged/validation.npz": Path(nsf_run) / "staged" / "validation.npz",
        "staged/test.npz": Path(nsf_run) / "staged" / "test.npz",
        "prior": Path(prior), "mk1_options": Path(mk1_options),
        "nsf_options_provenance": Path(nsf_options),
    }
    if b_run:
        paths["band_b_selection"] = Path(b_run) / cohort.SELECTION_FILE
    for index, entry in enumerate(entries):
        paths["utsa/%s/meta.toml" % ("UTSA%02d" % index)] = \
            Path(entry["path"]) / "meta.toml"
    del base
    return paths


def check(base, package, nsf_run, prior, prior_sha256, mk1_options, nsf_options,
          b_run=None, check_imports=True, n_cohort=cohort.N_COHORT,
          n_reuse=cohort.N_REUSE, compare_fingerprint=None, config=None):
    base = Path(base).resolve()
    package = Path(package).resolve()
    report = {"base": str(base), "package": str(package), "checks": {}, "ok": False}
    verifica_pacchetto.verify(package)
    report["checks"]["package_sha256"] = "verificato (SHA256 + LF)"

    for label, path, expected in (("prior", Path(prior), prior_sha256),
                                 ("mk1_options", Path(mk1_options), PARAMS_SHA)):
        if not path.is_file():
            raise PreflightError(label + " assente: " + str(path))
        if not expected:
            raise PreflightError("Hash obbligatorio assente per " + label)
        observed = prior_guard.sha256(path)
        if observed != expected:
            raise PreflightError("SHA256 di " + label + " diverso dall'atteso: " +
                                 observed)
        report["checks"][label] = {"path": str(path), "sha256": observed}

    backend = mk1_backend.Backend(mk1_options)
    report["checks"]["mk1_backend"] = {"options_sha256": backend.options_sha256,
                                       "dt_s": backend.dt, "dt_bin_s": backend.dt_bin,
                                       "configurazione": "caricabile"}
    nsf_options = Path(nsf_options)
    if not nsf_options.is_file():
        raise PreflightError("analysis_options.pickle del run NSF assente: " +
                             str(nsf_options))
    derived = {}
    with nsf_options.open("rb") as handle:
        import pickle
        derived = mk1_backend.derived_options_reason(pickle.load(handle))
    rejected = False
    try:
        mk1_backend.Backend(nsf_options)
    except mk1_backend.BackendError:
        rejected = True
    if not rejected:
        raise PreflightError(
            "Il backend MK1 ha accettato l'artefatto DERIVATO del run NSF: il "
            "cablaggio delle opzioni e sbagliato (il derivato ha " +
            (derived or "modifiche non dichiarate") + ").")
    report["checks"]["nsf_options_provenance"] = {
        "path": str(nsf_options), "sha256": prior_guard.sha256(nsf_options),
        "derived_reason": derived,
        "role": "solo provenienza: NON e un'opzione MK1 valida",
        "rejected_as_backend_source": True}

    staged = cohort.load_staged(nsf_run)
    rows = len(staged["row_id"])
    if rows != POOL_ROWS_EXPECTED:
        raise PreflightError("Piscina QC con " + str(rows) + " righe invece di " +
                             str(POOL_ROWS_EXPECTED))
    chosen = cohort.choose_rows(staged, int(n_cohort))
    run_b, description = cohort.find_b_run(base, b_run, int(n_reuse))
    payload = json.loads((run_b / cohort.SELECTION_FILE).read_text(encoding="utf-8"))
    verification = cohort.verify_prefix_against_b_selection(chosen, payload,
                                                           int(n_reuse))
    report["checks"]["cohort"] = {"pool_rows": rows, "cohort_rows": len(chosen),
                                  "b_run": description, "prefix": verification,
                                  "census": cohort.census(chosen, staged)}

    entries, source = observation.load_utsa_inputs(Path(package) / "UTSA_INPUTS.json")
    recordings = []
    import spiq_io
    for index, entry in enumerate(entries):
        folder = Path(entry["path"])
        if not (folder / "meta.toml").is_file():
            raise PreflightError("meta.toml assente per " + entry["id"])
        meta = spiq_io.read_meta(folder)
        blocks = len(observation.block_starts(meta["duration_s"]))
        recordings.append({"label": "UTSA%02d" % index, "id": entry["id"],
                           "nchans": meta["nchans"], "fs": meta["fs"],
                           "duration_s": meta["duration_s"], "blocks": blocks,
                           "has_primary_block": blocks > observation.PRIMARY_BLOCK_INDEX,
                           "condition_provisional":
                               observation.condition_label(entry["id"])})
    report["checks"]["utsa_inputs"] = {"source": source, "recordings": recordings,
                                       "all_sixty_channels": all(
                                           item["nchans"] == 60 for item in recordings),
                                       "grids": {item["label"]: {"real_hz": item["fs"],
                                                                 "simulations_hz":
                                                                     observation.SIM_SPIKE_FS}
                                                 for item in recordings}}
    if not all(item["nchans"] == 60 for item in recordings):
        raise PreflightError("Expected 60 channels for every Sara recording")
    if check_imports:
        import brian2  # noqa: F401
        import automind  # noqa: F401
        from automind.sim import b2_interface, runners  # noqa: F401
        from automind.utils import analysis_utils, data_utils  # noqa: F401
        from automind.analysis import spikes_summary  # noqa: F401
        import scipy  # noqa: F401
        import matplotlib  # noqa: F401
        modules = sbi_env.require_sbi()
        if modules["sbi_version"] != "0.22.0":
            raise PreflightError("sbi " + str(modules["sbi_version"]) +
                                 " invece di 0.22.0")
        report["checks"]["imports"] = "AutoMIND, Brian2, scipy, matplotlib, torch, sbi"
    else:
        report["checks"]["imports"] = "saltati (--no-imports)"
    report["checks"]["feature_contract"] = {"features": fc.FEATURES_4,
                                           "theta_dim": fc.THETA_DIM}

    fingerprint = run_identity.build_fingerprint(
        fingerprint_paths(base, nsf_run, prior, mk1_options, nsf_options, run_b,
                          entries), config or {}, b_run=None, reuse_tasks=())
    report["fingerprint"] = {"digest": fingerprint["digest"],
                             "inputs": sorted(fingerprint["inputs"])}
    report["ok"] = True
    if compare_fingerprint:
        stored = run_identity.load(compare_fingerprint, {})
        if stored:
            differences = run_identity.compare_fingerprints(
                stored, fingerprint, ignore=("band_b_selection",))
            report["fingerprint_comparison"] = {"differences": differences,
                                                "matches": not differences}
        else:
            report["fingerprint_comparison"] = {"differences": [],
                                                "matches": None,
                                                "note": "nessuna impronta registrata"}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Preflight del pilota v4.2.")
    parser.add_argument("--base", default=BASE_DEFAULT)
    parser.add_argument("--package", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--nsf-run", default=None)
    parser.add_argument("--b-run", default=None)
    parser.add_argument("--prior", default=None)
    parser.add_argument("--prior-sha256", default=PRIOR_SHA)
    parser.add_argument("--mk1-options", default=None)
    parser.add_argument("--nsf-options", default=None)
    parser.add_argument("--n-cohort", type=int, default=cohort.N_COHORT)
    parser.add_argument("--n-reuse", type=int, default=cohort.N_REUSE)
    parser.add_argument("--no-imports", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--fingerprint-out", type=Path, default=None)
    parser.add_argument("--compare-fingerprint", type=Path, default=None)
    args = parser.parse_args(argv)
    base = Path(args.base)
    nsf_run = args.nsf_run or str(base / NSF_RUN_DEFAULT)
    prior = args.prior or str(base / PRIOR_RELATIVE)
    mk1_options = args.mk1_options or str(base / PARAMS_RELATIVE)
    nsf_options = args.nsf_options or str(Path(nsf_run) / NSF_OPTIONS_RELATIVE)
    report = check(base, args.package, nsf_run, prior, args.prior_sha256, mk1_options,
                   nsf_options, args.b_run, not args.no_imports, args.n_cohort,
                   args.n_reuse, args.compare_fingerprint)
    if args.out:
        run_identity.write(args.out, report)
    if args.fingerprint_out:
        run_identity.write(args.fingerprint_out, {
            "digest": report["fingerprint"]["digest"],
            "inputs": report["fingerprint"]["inputs"]})
    comparison = report.get("fingerprint_comparison") or {}
    print(json.dumps({"ok": report["ok"],
                      "cohort_rows": report["checks"]["cohort"]["cohort_rows"],
                      "b_run": report["checks"]["cohort"]["b_run"]["run"],
                      "recordings": len(report["checks"]["utsa_inputs"]["recordings"]),
                      "derived_options_rejected": True,
                      "fingerprint_digest": report["fingerprint"]["digest"],
                      "fingerprint_matches": comparison.get("matches")}, indent=2))
    if comparison.get("matches") is False:
        print("IMPRONTA DIVERSA: il run non riprenderebbe con questi ingressi.",
              flush=True)
        return EXIT_FINGERPRINT_MISMATCH
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
