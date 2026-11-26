#!/usr/bin/env python3
"""Adattatore verso l'API sbi reale (SNPE a singolo round, MAF predefinito).

L'API non e inventata: la classe usata dall'installazione AutoMIND verificata e
`from sbi.inference import SNPE` (copia congelata di automind/inference/inferer.py,
hash in FROZEN_SOURCES.json). L'adattatore:

- introspeziona le firme di `SNPE.__init__`, `train`, `sample`, `log_prob` e passa
  solo gli argomenti che l'installazione dichiara davvero, registrando cosa e stato
  passato e cosa e stato scartato;
- verifica esplicitamente che i campioni abbiano i 28 parametri fisici attesi
  (non la dimensione di x, che vale 4 o 6);
- addestra con una singola chiamata sbi e split train/validation dichiarati;
- calcola i punteggi del density estimator con `log_prob(theta, condition=x)` a
  blocchi, su coppie (theta, x) corrispondenti: e un diagnostico del **conditional
  density estimator**, NON normalizzato rispetto alla troncatura del prior;
- calcola, su un sottoinsieme limitato e dichiarato, la densita posteriore
  **propria** osservazione per osservazione.

I due tipi di punteggio non vengono mai fusi in un unico numero.
"""
import inspect
import json
import os
import pickle
import platform
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

import timeout_guard

SPLIT_SEED = 2026092499  # seme condiviso dalla split interna di sbi: uguale per le due varianti

PROPER_SUBSET_DEFAULT = 0  # costo per-osservazione: disattivato per default (vedi proper_subset_plan)
PROPER_SUBSET_WALLTIME_DEFAULT = 300.0


class SbiUnavailable(RuntimeError):
    pass


class ShapeContractError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# Funzioni pure: verificate dai test offline, senza torch/sbi.
# --------------------------------------------------------------------------- #
def validate_sample_shape(array, n_samples, expected_theta_dim):
    """I campioni sono theta fisici: la dimensione attesa e 28, non quella di x."""
    array = np.asarray(array)
    if array.ndim != 2:
        raise ShapeContractError("Campioni non bidimensionali: " + str(array.shape))
    if array.shape[0] != int(n_samples):
        raise ShapeContractError("Numero di campioni inatteso: " + str(array.shape[0]))
    if array.shape[1] != int(expected_theta_dim):
        raise ShapeContractError(
            "Dimensione theta inattesa: " + str(array.shape[1]) +
            " invece di " + str(int(expected_theta_dim)) +
            " (la dimensione di x non e la dimensione di theta)")
    return True


def validate_paired_x(theta, x):
    """Le coppie (theta, x) devono avere lo stesso numero di righe."""
    theta = np.asarray(theta)
    x = np.asarray(x)
    if theta.ndim != 2 or x.ndim != 2:
        raise ShapeContractError("theta/x non bidimensionali")
    if theta.shape[0] != x.shape[0]:
        raise ShapeContractError(
            "Coppie (theta, x) non allineate: " + str(theta.shape[0]) +
            " contro " + str(x.shape[0]))
    return True


def resolve_condition_kwarg(parameters):
    """Nome della parola chiave per il contesto nel density estimator."""
    if "condition" in parameters:
        return "condition"
    if "context" in parameters:
        return "context"
    if "x" in parameters:
        return "x"
    return None


def filter_supported_kwargs(signature, desired):
    """Tiene solo gli argomenti dichiarati dalla firma installata."""
    parameters = set(signature.parameters)
    accepted = {key: value for key, value in desired.items() if key in parameters}
    dropped = sorted(key for key in desired if key not in parameters)
    return accepted, dropped


def subset_indices(total, subset_size, seed):
    """Sottoinsieme deterministico e dichiarato di righe."""
    total = int(total)
    subset_size = int(max(0, min(subset_size, total)))
    if subset_size == 0:
        return np.zeros(0, dtype=int)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(total, size=subset_size, replace=False)).astype(int)


# --------------------------------------------------------------------------- #
# Ambiente
# --------------------------------------------------------------------------- #
def environment_report():
    report = {"python": sys.version, "executable": sys.executable,
              "platform": platform.platform(), "packages": {}}
    for package in ("numpy", "pandas", "scipy", "torch", "sbi", "automind", "brian2"):
        try:
            report["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            report["packages"][package] = "non installato"
    return report


def require_sbi():
    """Import reali; nessun import finto e nessun ripiego silenzioso."""
    try:
        import torch
        import sbi
        from sbi.inference import SNPE
    except ImportError as exc:
        raise SbiUnavailable(
            "sbi/torch non disponibili in questo ambiente: " + str(exc) +
            ". L'addestramento reale avviene solo nell'ambiente HPC esistente.") from exc
    try:
        from sbi.inference import SNPE_C  # alias storico, usato solo se SNPE manca
        fallback = "SNPE_C"
    except ImportError:
        fallback = None
    return {"torch": torch, "sbi": sbi, "SNPE": SNPE, "fallback": fallback,
            "sbi_version": getattr(sbi, "__version__", "sconosciuta")}


def _torch_float_tensor(torch, array, device):
    tensor = torch.as_tensor(np.asarray(array, dtype=np.float32), dtype=torch.float32)
    return tensor.to(device) if device else tensor


# --------------------------------------------------------------------------- #
# Addestramento
# --------------------------------------------------------------------------- #
def _build_inference(modules, prior, config):
    torch = modules["torch"]
    device = "cpu" if config.get("device", "cpu") == "cpu" else config["device"]
    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Device richiesto non disponibile: nessun ripiego implicito")
    builder = modules["SNPE"]
    desired = {"prior": prior, "density_estimator": config.get("density_estimator", "maf"),
               "show_progress_bars": False, "device": device}
    accepted, dropped = filter_supported_kwargs(inspect.signature(builder.__init__), desired)
    if "prior" not in accepted or "density_estimator" not in accepted:
        raise RuntimeError(
            "Firma di SNPE inattesa: prior/density_estimator non dichiarati. "
            "Nessun adattamento automatico.")
    try:
        inference = builder(**accepted)
    except TypeError:
        if modules["fallback"] is None:
            raise
        from sbi.inference import SNPE_C
        builder = SNPE_C
        accepted, dropped = filter_supported_kwargs(inspect.signature(builder.__init__), desired)
        inference = builder(**accepted)
    attempt = {"class": builder.__name__, "init_kwargs": sorted(accepted),
               "init_kwargs_dropped": dropped, "device": device}
    return inference, attempt


def conditional_log_prob_chunked(density_estimator, theta, x, chunk=4096):
    """log q(theta | x) del density estimator, a blocchi e su coppie allineate.

    NON e la densita posteriore normalizzata: e il conditional density estimator,
    senza la correzione di troncatura del prior. Il valore non va confuso con
    `log_prob` del posterior.
    """
    validate_paired_x(theta, x)
    modules = require_sbi()
    torch = modules["torch"]
    signature = inspect.signature(density_estimator.log_prob)
    kwarg = resolve_condition_kwarg(signature.parameters)
    theta = np.asarray(theta, dtype=float)
    x = np.asarray(x, dtype=float)
    values = np.empty(theta.shape[0], dtype=float)
    chunk = max(1, int(chunk))
    for start in range(0, theta.shape[0], chunk):
        stop = min(start + chunk, theta.shape[0])
        theta_t = torch.as_tensor(theta[start:stop], dtype=torch.float32)
        x_t = torch.as_tensor(x[start:stop], dtype=torch.float32)
        with torch.no_grad():
            if kwarg:
                raw = density_estimator.log_prob(theta_t, **{kwarg: x_t})
            else:
                raw = density_estimator.log_prob(theta_t, x_t)
        values[start:stop] = np.asarray(raw.detach().cpu().numpy(), dtype=float).reshape(-1)
    return values, {"estimator_log_prob_signature": str(signature),
                    "condition_kwarg": kwarg, "chunk_rows": chunk,
                    "normalized_posterior": False,
                    "note": ("Conditional density estimator: non include la correzione di "
                             "troncatura del prior. Diagnostico, non densita posteriore.")}


def proper_subset_plan(size, walltime_s=None):
    """Piano esplicito del diagnostico costoso (densita posteriore propria).

    Con `size` 0 (default del pacchetto) il diagnostico NON viene calcolato: il
    report lo dichiara come "not_computed" invece di lasciare un campo assente o
    un NaN ambiguo. Con un valore richiesto, il calcolo e limitato nel tempo.
    """
    size = int(size or 0)
    if size <= 0:
        return {"enabled": False, "size": 0, "status": "not_computed", "walltime_s": None,
                "note": ("Diagnostica costosa (una chiamata per osservazione) disattivata "
                         "per default: nessun valore di densita posteriore normalizzata "
                         "viene calcolato in questo run.")}
    return {"enabled": True, "size": size, "status": "requested",
            "walltime_s": float(PROPER_SUBSET_WALLTIME_DEFAULT if walltime_s is None
                                else walltime_s),
            "note": ("Diagnostica richiesta esplicitamente: calcolo limitato nel tempo, "
                     "nessun fallback silenzioso se il limite scade.")}


def proper_posterior_log_prob_subset(posterior, theta, x, subset_size, seed,
                                     walltime_s=None):
    """Densita posteriore PROPRIA su un sottoinsieme limitato di osservazioni.

    sbi valuta il posteriore per una singola osservazione x per volta: questo
    diagnostico costa una chiamata per riga, quindi viene limitato a un
    sottoinsieme dichiarato. Con `subset_size` pari a 0 (default del pacchetto)
    il diagnostico non viene calcolato: vedi `proper_subset_plan`.
    """
    plan = proper_subset_plan(subset_size, walltime_s)
    if not plan["enabled"]:
        return np.zeros(0, dtype=float), {
            "posterior_log_prob_signature": None, "subset_size": 0, "seed": int(seed),
            "normalized_posterior": True, "computed": False, "plan": plan,
            "note": ("Nessuna chiamata a posterior.log_prob: diagnostico disattivato "
                     "per default (sottoinsieme 0). Il campo non e un errore e non e "
                     "un valore mancante mascherato."),
        }
    validate_paired_x(theta, x)
    modules = require_sbi()
    torch = modules["torch"]
    index = subset_indices(len(theta), subset_size, seed)
    signature = inspect.signature(posterior.log_prob)
    values = np.full(len(index), np.nan, dtype=float)
    with timeout_guard.stopwatch(plan["walltime_s"], name="proper_posterior_log_prob") as armed:
        for position, row in enumerate(index):
            theta_t = torch.as_tensor(np.asarray(theta[row:row + 1], dtype=np.float32),
                                      dtype=torch.float32)
            x_t = torch.as_tensor(np.asarray(x[row:row + 1], dtype=np.float32),
                                  dtype=torch.float32)
            kwargs = {"x": x_t} if "x" in signature.parameters else {}
            with torch.no_grad():
                value = posterior.log_prob(theta_t, **kwargs)
            values[position] = float(np.asarray(value.detach().cpu().numpy()).reshape(-1)[0])
    return values, {
        "posterior_log_prob_signature": str(signature),
        "subset_size": int(len(index)), "seed": int(seed),
        "normalized_posterior": True,
        "computed": True, "plan": plan, "walltime_armed_in_process": bool(armed),
        "note": ("Una chiamata per osservazione, sottoinsieme dichiarato: la densita "
                 "posteriore propria resta costosa su decine di migliaia di righe."),
    }


def fixed_split_indices(n_train, n_validation):
    if n_train < 2 or n_validation < 2:
        raise ValueError("Train/validation troppo piccoli")
    return np.arange(n_train), np.arange(n_train, n_train + n_validation)


def train_snpe_external(theta_fit, x_fit, theta_validation, x_validation, prior, config):
    """Single sbi 0.22 training call with exact externally declared group splits.

    get_dataloaders is the documented base-class hook. Its train_indices are
    also used by sbi to fit neural-net standardizers, so validation is excluded.
    No resumed epoch blocks and no second random validation split.
    """
    from types import MethodType
    modules = require_sbi()
    if modules["sbi_version"] != "0.22.0":
        raise RuntimeError("Adapter verified for sbi 0.22.0 only; found " + modules["sbi_version"])
    torch = modules["torch"]
    if config.get("device", "cpu") != "cpu":
        raise RuntimeError("This experimental adapter supports CPU only")
    torch.set_num_threads(int(config.get("threads", 2)))
    torch.manual_seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    validate_paired_x(theta_fit, x_fit)
    validate_paired_x(theta_validation, x_validation)
    n_train, n_val = len(theta_fit), len(theta_validation)
    train_idx, val_idx = fixed_split_indices(n_train, n_val)
    inference, attempt = _build_inference(modules, prior, config)
    theta_t = torch.as_tensor(np.concatenate([theta_fit, theta_validation]), dtype=torch.float32)
    x_t = torch.as_tensor(np.concatenate([x_fit, x_validation]), dtype=torch.float32)
    if not torch.isfinite(theta_t).all() or not torch.isfinite(x_t).all():
        raise ValueError("Nonfinite training/validation data")
    inference.append_simulations(theta_t, x_t)

    def declared_loaders(self, starting_round=0, training_batch_size=256,
                         validation_fraction=0.15, resume_training=False,
                         dataloader_kwargs=None):
        from torch.utils.data import TensorDataset, DataLoader, SubsetRandomSampler
        if resume_training or dataloader_kwargs:
            raise RuntimeError("Unexpected loader override/resume")
        theta, x, masks = self.get_simulations(starting_round)
        if len(theta) != n_train + n_val:
            raise RuntimeError("sbi changed the declared dataset rows")
        self.train_indices = torch.as_tensor(train_idx, dtype=torch.long)
        self.val_indices = torch.as_tensor(val_idx, dtype=torch.long)
        dataset = TensorDataset(theta, x, masks)
        return (DataLoader(dataset, batch_size=min(training_batch_size, n_train),
                           sampler=SubsetRandomSampler(train_idx.tolist()), drop_last=False),
                DataLoader(dataset, batch_size=min(training_batch_size, n_val),
                           sampler=val_idx.tolist(), drop_last=False))

    inference.get_dataloaders = MethodType(declared_loaders, inference)
    max_epochs = int(config.get("chunk_epochs",20)) * int(config.get("max_rounds",10))
    patience = int(config.get("chunk_epochs",20)) * int(config.get("early_stopping_patience",3))
    estimator = inference.train(training_batch_size=int(config.get("batch_size",256)),
        learning_rate=float(config.get("learning_rate",5e-4)),
        max_num_epochs=max_epochs, stop_after_epochs=patience,
        validation_fraction=n_val/(n_train+n_val), show_train_summary=False)
    summary = _summary_to_json(inference.summary)
    if not hasattr(inference, "_best_model_state_dict"):
        raise RuntimeError("Missing best-validation model state")
    estimator.load_state_dict(inference._best_model_state_dict)
    estimator.eval()
    posterior = inference.build_posterior(estimator)
    scores = summary.get("validation_log_probs", [])
    curves = {"external_declared_split":True, "external_early_stopping":False,
              "selection_objective":"sbi early stopping on declared validation only",
              "train_rows":n_train,"validation_rows":n_val,"internal_random_split":False,
              "all_train_rows_used":True,"max_epochs":max_epochs,"patience_epochs":patience,
              "best_value":max(scores) if scores else None,"summary":summary,
              "best_validation_weights_restored":True}
    return {"inference":inference,"posterior":posterior,"density_estimator":estimator,
            "curves":curves,"attempt":attempt,"sbi_version":modules["sbi_version"],
            "api":{"train":str(inspect.signature(inference.train)),
                   "loader_hook":"sbi.inference.base.NeuralInference.get_dataloaders v0.22.0"}}


def _summary_to_json(summary):
    if not isinstance(summary, dict):
        return {}
    out = {}
    for key, value in summary.items():
        if isinstance(value, (list, tuple)):
            out[key] = [float(v) for v in value if np.isfinite(float(v))]
        elif isinstance(value, (int, float)):
            out[key] = float(value)
        else:
            out[key] = str(value)
    return out


# --------------------------------------------------------------------------- #
# Campionamento e salvataggio
# --------------------------------------------------------------------------- #
def sample_posterior(posterior, x_o, n_samples, seed, expected_theta_dim):
    """Campiona theta fisici e ne verifica la dimensione attesa (28)."""
    modules = require_sbi()
    torch = modules["torch"]
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    signature = inspect.signature(posterior.sample)
    kwargs = {}
    if "sample_shape" in signature.parameters:
        kwargs["sample_shape"] = (int(n_samples),)
    if "x" in signature.parameters:
        kwargs["x"] = x_o
    if "show_progress_bars" in signature.parameters:
        kwargs["show_progress_bars"] = False
    if "sample_shape" in kwargs:
        samples = posterior.sample(**kwargs)
    else:
        samples = posterior.sample((int(n_samples),),
                                   **{k: v for k, v in kwargs.items()})
    array = np.asarray(samples.detach().cpu().numpy(), dtype=float)
    validate_sample_shape(array, n_samples, expected_theta_dim)
    return array, {"sample_signature": str(signature), "kwargs_keys": sorted(kwargs),
                   "expected_theta_dim": int(expected_theta_dim)}


PROPOSAL_MODE_NFLOWS = "nflows_num_samples_context"
PROPOSAL_MODE_SAMPLE_SHAPE = "sample_shape_condition"


def proposal_call_plan(signature_parameters, n_samples, context_rows):
    """Piano di chiamata della proposal, ricavato SOLO dalla firma installata.

    Due forme documentate:

    - pyknos.nflows (`flows.Flow`, quello che `build_maf` restituisce in sbi 0.22):
      `sample(num_samples: int, context=None, batch_size=None)`. `num_samples` e un
      INTERO, non una tuple; con un contesto di una sola osservazione l'uscita ha
      una dimensione batch singleton documentata: `[1, num_samples, dim]`.
    - forma moderna sbi: `sample(sample_shape, condition/context/x)`.

    Funzione pura: usata dai test offline e da `raw_proposal_sample`. Un flow
    incondizionato, un contesto con piu di una osservazione o una firma non
    riconosciuta sono errori espliciti: nessun adattamento arbitrario.
    """
    parameters = list(signature_parameters)
    n = int(n_samples)
    if n < 1:
        raise ShapeContractError("num_samples deve essere >= 1: " + str(n))
    rows = int(context_rows)
    if rows != 1:
        raise ShapeContractError(
            "Il contesto della proposal deve essere UNA osservazione; ricevute " +
            str(rows) + " righe (multi-context non ammesso).")
    kwarg = resolve_condition_kwarg(parameters)
    if kwarg is None:
        raise ShapeContractError(
            "sample() non dichiara un contesto (condition/context/x): flow "
            "incondizionato non ammesso. Firma: " + str(parameters))
    if "num_samples" in parameters:
        return {"mode": PROPOSAL_MODE_NFLOWS, "num_samples": n, "context_kwarg": kwarg,
                "sample_shape_kwarg": None,
                "batch_size_kwarg": ("batch_size" if "batch_size" in parameters else None),
                "expected_raw_shape": [1, n, "theta_dim"],
                "squeeze_leading_singleton": True,
                "note": ("pyknos.nflows: num_samples intero, contesto singolo, uscita "
                         "[1, num_samples, dim] con dimensione batch singleton.")}
    if "sample_shape" in parameters:
        return {"mode": PROPOSAL_MODE_SAMPLE_SHAPE, "num_samples": n, "context_kwarg": kwarg,
                "sample_shape_kwarg": "sample_shape",
                "batch_size_kwarg": ("batch_size" if "batch_size" in parameters else None),
                "expected_raw_shape": [n, "theta_dim"],
                "squeeze_leading_singleton": False,
                "note": "API moderna sbi: sample_shape come tuple/Size."}
    raise ShapeContractError(
        "Firma di sample non riconosciuta (ne num_samples ne sample_shape): " +
        str(parameters))


def normalize_proposal_array(array, n_samples, expected_theta_dim, plan=None):
    """Forme ammesse: `(n, dim)` oppure la dimensione singleton documentata
    `(1, n, dim)`. Nessun flatten arbitrario; ogni altra forma e un errore."""
    array = np.asarray(array, dtype=float)
    n, dim = int(n_samples), int(expected_theta_dim)
    if array.ndim == 2:
        if array.shape != (n, dim):
            raise ShapeContractError(
                "Forma delle proposal inattesa: " + str(array.shape) +
                " invece di " + str((n, dim)))
        return array, {"raw_shape": list(array.shape), "leading_singleton_squeezed": False}
    if array.ndim == 3:
        if array.shape[0] != 1:
            raise ShapeContractError(
                "Dimensione batch non singleton nelle proposal: " + str(array.shape) +
                " (solo [1, n, dim] e documentata)")
        if array.shape[1:] != (n, dim):
            raise ShapeContractError(
                "Forma delle proposal inattesa: " + str(array.shape) +
                " invece di " + str((1, n, dim)))
        if plan is not None and not plan.get("squeeze_leading_singleton", False):
            raise ShapeContractError(
                "Forma 3D " + str(array.shape) + " non dichiarata dalla firma: " +
                str(plan.get("mode")))
        return array[0], {"raw_shape": list(array.shape),
                          "leading_singleton_squeezed": True}
    raise ShapeContractError(
        "Forma delle proposal non ammessa: " + str(array.shape) +
        " (attese (n, dim) o (1, n, dim))")


def proposal_samples_from_estimator(density_estimator, context, n_samples,
                                    expected_theta_dim, torch_module):
    """Nucleo di `raw_proposal_sample`: torch iniettato, nessun import implicito.

    Separato per poter esercitare offline (con un finto modulo tensoriale) la
    stessa logica usata con torch reale: piano di chiamata dalla firma, forma
    dell'uscita, controllo dei 28 parametri fisici.
    """
    context_array = np.asarray(context, dtype=np.float32)
    context_was_1d = context_array.ndim == 1
    if context_was_1d:
        context_array = context_array[None, :]  # singola osservazione, non ambigua
    if context_array.ndim != 2:
        raise ShapeContractError("Contesto della proposal non 2D: " +
                                 str(context_array.shape))
    signature = inspect.signature(density_estimator.sample)
    plan = proposal_call_plan(signature.parameters, n_samples, context_array.shape[0])
    context_tensor = torch_module.as_tensor(context_array, dtype=torch_module.float32)
    kwargs = {plan["context_kwarg"]: context_tensor}
    if plan["mode"] == PROPOSAL_MODE_NFLOWS:
        kwargs["num_samples"] = int(plan["num_samples"])
    else:
        kwargs[plan["sample_shape_kwarg"]] = (int(n_samples),)
    raw = density_estimator.sample(**kwargs)
    raw_array = np.asarray(raw.detach().cpu().numpy(), dtype=float)
    array, shape_info = normalize_proposal_array(raw_array, n_samples,
                                                expected_theta_dim, plan)
    validate_sample_shape(array, n_samples, expected_theta_dim)
    return array, {"sample_signature": str(signature),
                   "call_plan": plan, "context_was_1d": bool(context_was_1d),
                   "context_shape": list(context_array.shape),
                   "context_passed_as": "keyword:" + plan["context_kwarg"],
                   "kwargs_passed": sorted(kwargs),
                   "num_samples_passed_as": ("int" if plan["mode"] == PROPOSAL_MODE_NFLOWS
                                             else "sample_shape_tuple"),
                   "raw_shape": shape_info["raw_shape"],
                   "leading_singleton_squeezed": shape_info["leading_singleton_squeezed"],
                   "expected_theta_dim": int(expected_theta_dim),
                   "rejection_sampling": False, "prior_truncation_applied": False,
                   "note": ("Proposal grezza del density estimator: nessun ciclo di "
                            "accettazione/rifiuto e nessuna troncatura del prior. "
                            "Diagnostico del selftest, mai campione scientifico.")}


def raw_proposal_sample(density_estimator, x_o, n_samples, seed, expected_theta_dim):
    """Campione GREZZO del density estimator (proposal), senza cicli di accettazione.

    E' esattamente il passo che il rejection sampling di `DirectPosterior.sample`
    accetta o rifiuta: nessun ciclo accetta/rifiuta e nessuna correzione di
    troncatura del prior, quindi il costo e un solo passaggio in avanti. Non e una
    posterior e non viene mai scritto come campione scientifico.

    La forma della chiamata e dell'uscita e decisa dalla firma installata
    (`proposal_call_plan`) e verificata strettamente (`normalize_proposal_array`):
    `num_samples` intero per pyknos.nflows con la sola dimensione singleton
    documentata `[1, n, dim]`, `sample_shape` per l'API moderna. Nessun flatten
    arbitrario e nessuna forma posizionale improvvisata.
    """
    modules = require_sbi()
    torch = modules["torch"]
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    context = x_o.detach().cpu().numpy() if hasattr(x_o, "detach") else x_o
    return proposal_samples_from_estimator(density_estimator, context, n_samples,
                                           expected_theta_dim, torch)


def update_meta(directory, **fields):
    """Aggiorna `model.json` senza riscrivere i pickle del modello."""
    directory = Path(directory)
    meta = load_meta(directory)
    meta.update(fields)
    (directory / "model.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8")
    return meta


MODEL_META_KEYS = ("name", "label", "features", "n_features", "theta_order", "rows",
                   "transform", "kinds", "standardizer", "seed", "sbi", "curves", "metrics",
                   "diagnostics", "sampling_api", "log_prob_api", "api", "exploratory",
                   "provenance_verified", "official_posterior_overwritten", "schema_version")


def save_model(directory, payload):
    """Salva un modello fresco con schema piatto e coerente.

    `model.json` contiene i campi al livello superiore (nessun wrapper 'meta'):
    `load_model` restituisce lo stesso dizionario.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meta = {key: value for key, value in payload.items()
            if key not in ("posterior", "density_estimator", "prior")}
    meta.setdefault("schema_version", "posterior_morfologico_1")
    with (directory / "posterior.pickle").open("wb") as handle:
        pickle.dump({"posterior": payload["posterior"], "prior": payload.get("prior"),
                     "schema_version": meta["schema_version"]}, handle,
                    protocol=pickle.HIGHEST_PROTOCOL)
    if payload.get("density_estimator") is not None:
        modules = require_sbi()
        modules["torch"].save(payload["density_estimator"].state_dict(),
                              directory / "density_estimator_state.pt")
        # Il conditional density estimator viene salvato anche intero: serve al
        # diagnostico log q(theta|x) e non e ricostruibile dal solo state_dict.
        with (directory / "density_estimator.pickle").open("wb") as handle:
            pickle.dump(payload["density_estimator"], handle, protocol=pickle.HIGHEST_PROTOCOL)
    (directory / "model.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return meta


def load_meta(directory):
    return json.loads((Path(directory) / "model.json").read_text(encoding="utf-8"))


def load_estimator(directory):
    """Carica il conditional density estimator salvato accanto al posterior."""
    path = Path(directory) / "density_estimator.pickle"
    if not path.is_file():
        raise FileNotFoundError(
            "Density estimator assente (" + str(path) + "): il modello non contiene il "
            "file necessario al diagnostico log q(theta|x).")
    with path.open("rb") as handle:
        return pickle.load(handle)


def load_model(directory):
    directory = Path(directory)
    require_sbi()
    with (directory / "posterior.pickle").open("rb") as handle:
        payload = pickle.load(handle)
    meta = load_meta(directory)
    return payload["posterior"], payload.get("prior"), meta


def write_environment(directory):
    report = environment_report()
    report["slurm"] = {k: v for k, v in os.environ.items() if k.startswith("SLURM_")}
    try:
        modules = require_sbi()
        report["sbi_import_ok"] = True
        report["sbi_api"] = {"SNPE_init": str(inspect.signature(modules["SNPE"].__init__)),
                             "has_SNPE_C": bool(modules["fallback"])}
    except SbiUnavailable as exc:
        report["sbi_import_ok"] = False
        report["sbi_error"] = str(exc)
    (Path(directory) / "environment.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return report
