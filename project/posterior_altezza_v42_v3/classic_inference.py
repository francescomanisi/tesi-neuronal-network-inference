"""Inferenza Demo2 con checkpoint ufficiale: nessun fit e nessuna sostituzione."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

import feature_contract as fc
import json_safe
import official_control as oc
import prior_guard


def network_fingerprint(posterior):
    net, attribute = None, None
    for name in ("posterior_estimator", "net", "_neural_net"):
        candidate = getattr(posterior, name, None)
        if candidate is not None:
            net, attribute = candidate, name
            break
    if net is None or not callable(getattr(net, "named_parameters", None)):
        raise oc.OfficialControlError("Rete del checkpoint non identificabile: nessun modello sostitutivo")
    digest, count = hashlib.sha256(), 0
    collections = [("parameter", net.named_parameters())]
    if callable(getattr(net, "named_buffers", None)):
        collections.append(("buffer", net.named_buffers()))
    for kind, items in collections:
        for name, tensor in items:
            values = np.ascontiguousarray(tensor.detach().cpu().numpy())
            digest.update((kind+"/"+name+"/"+str(values.dtype)+"/"+str(values.shape)).encode())
            digest.update(values.tobytes())
            count += int(values.size)
    if not count:
        raise oc.OfficialControlError("Checkpoint senza pesi verificabili")
    return {"sha256":digest.hexdigest(), "values":count, "class":type(net).__name__,
            "checkpoint_attribute":attribute}


def classic_sample(posterior, features, prior, spec):
    """Stesso preprocessing e helper della Demo2, incluso ranking factor200."""
    import torch
    from automind.inference import inferer
    from automind.utils import data_utils, dist_utils

    contract = oc.validate_official(posterior)
    order = list(posterior.x_bounds_and_transforms)
    raw = np.asarray([features[name] for name in order], dtype=float)
    if not np.isfinite(raw).all():
        raise oc.OfficialControlError("Statistiche del target non finite")
    transformed_expected = oc.apply_official_transform(raw, posterior.x_bounds_and_transforms, order)
    if not np.isfinite(transformed_expected).all():
        raise oc.OfficialControlError("Target fuori dal dominio ufficiale; nessun clipping")
    frame = pd.DataFrame([features], columns=order)
    transformed_frame = dist_utils.preproc_dataframe(frame,
        posterior.x_bounds_and_transforms, drop_nans=False, replace_infs=True)[0]
    transformed = transformed_frame.loc[0][order].to_numpy(dtype=float)
    if not np.allclose(transformed, transformed_expected, rtol=0, atol=1e-10):
        raise oc.OfficialControlError("Trasformazione installata diversa dal contratto Demo2")
    original_prior = prior_guard.validate_prior(prior)
    original_bounds = np.asarray(original_prior["bounds"], dtype=float)
    posterior_bounds = oc.theta_minmax(oc.physical_prior(posterior))
    if original_bounds.shape != posterior_bounds.shape or not np.allclose(
            original_bounds, posterior_bounds, rtol=1e-6, atol=1e-9):
        raise oc.OfficialControlError("Prior del checkpoint diverso dal prior originale")
    before = network_fingerprint(posterior)
    # Tensor, scaler salvato e configurazione sono quelli della notebook Demo2.
    with torch.no_grad():
        xo = posterior.x_standardizing_func(torch.Tensor(transformed[None, :]))
        standard = np.asarray(xo.detach().cpu().numpy(), dtype=float)
        if standard.shape != (1,4) or not np.isfinite(standard).all():
            raise oc.OfficialControlError("Condizionamento ufficiale non valido")
        data_utils.set_all_seeds(spec["sampling"]["seed"])
        samples, _ = inferer.sample_from_posterior(
            posterior=posterior, prior=posterior,
            num_samples=spec["sampling"]["num_samples"], x_o=xo,
            cfg_algorithm=dict(spec["sampling"]["cfg_algorithm"]))
    after = network_fingerprint(posterior)
    if before != after:
        raise oc.OfficialControlError("Pesi/buffer cambiati durante l'inferenza")
    expected_n = spec["sampling"]["num_samples"]
    if len(samples) != expected_n or not all(name in samples for name in fc.THETA_NAMES):
        raise oc.OfficialControlError("Campioni mancanti o dimensione diversa da20x28")
    physical = samples.loc[:, fc.THETA_NAMES].to_numpy(dtype=float)
    unit = oc.physical_to_unit(physical, original_bounds)
    if not np.isfinite(unit).all() or np.any(unit < -1e-6) or np.any(unit > 1+1e-6):
        raise oc.OfficialControlError("Campioni fuori prior: nessuna sostituzione o clipping")
    if "infer.log_prob" not in samples:
        raise oc.OfficialControlError("Helper ufficiale senza densita dei campioni")
    probabilities = samples["infer.log_prob"].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or np.any(np.diff(probabilities) > 1e-6):
        raise oc.OfficialControlError("Campioni non nell'ordine di densita della Demo2")
    return samples, {"checkpoint_contract":contract, "feature_order":order,
        "raw":raw, "transformed":transformed, "standardized":standard[0],
        "weights_before":before, "weights_after":after,
        "cfg_algorithm":spec["sampling"]["cfg_algorithm"],
        "selected_high_density_representatives":True,
        "not_unbiased_posterior_draws":True,
        "unit_min":float(unit.min()), "unit_max":float(unit.max()),
        "retraining":False, "measurement_shift_validated":False}


def run(output, spec):
    output = Path(output)
    folder = output/"sampling"
    folder.mkdir(exist_ok=True)
    posterior_file = spec["inputs"]["posterior"]
    posterior, digest = oc.load_official(posterior_file["path"], posterior_file["sha256"])
    prior_file = spec["inputs"]["prior"]
    prior, _, _ = prior_guard.load_prior(prior_file["path"], prior_file["sha256"])
    import json
    target = json.loads((output/"target/target.json").read_text(encoding="utf-8"))
    samples, report = classic_sample(posterior, target["features"], prior, spec)
    samples.to_csv(folder/"samples_physical.csv", index=False)
    report.update(posterior_file_sha256=digest, selected_rows=len(samples))
    json_safe.write_json(folder/"sampling_report.json", report)
    if oc.sha256(posterior_file["path"]) != digest:
        raise oc.OfficialControlError("Il file del posterior e stato modificato")
