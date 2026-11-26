"""Real gradient/sample contract on a disposable official clone, HPC only."""
import copy
from pathlib import Path
import numpy as np
import feature_contract as fc
import native_core as core
import prior_guard
import transfer_contract as transfer


def run(spec, cfg):
    import torch
    torch.set_num_threads(1)
    pi = spec['inputs']['prior']
    prior, _, _ = prior_guard.load_prior(pi['path'], pi['sha256'])
    bounds = prior_guard.validate_prior(prior)['minmax']
    source = spec['inputs']['posterior']
    official, meta = transfer.load_source(source['path'], source['sha256'], bounds)
    path = Path(cfg['raw_cohort']['staged'])/'train.npz'
    core.check(path, cfg['raw_cohort']['staged_pins']['train.npz'])
    with np.load(path, allow_pickle=False) as z:
        raw, theta = np.asarray(z['features'][:8,:4],float), np.asarray(z['theta'][:8],float)
    x = transfer.apply_scaler(raw, fc.FEATURES_4, official.x_standardizing_func,
                              official.x_bounds_and_transforms, torch)
    x = torch.as_tensor(x,dtype=torch.float32)
    theta = torch.as_tensor((theta-bounds[:,0])/(bounds[:,1]-bounds[:,0]),dtype=torch.float32)
    clone = transfer.clone_source(official)
    initial = copy.deepcopy(clone.state_dict())
    for parameter in clone.parameters(): parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(clone.parameters(), lr=1e-4)
    clone.train()
    weights = torch.linspace(.5,1.5,len(theta),dtype=torch.float32)
    loss = -(clone.log_prob(theta,context=x)*weights).mean()
    if not bool(torch.isfinite(loss)): raise ValueError('Nonfinite technical adaptation loss')
    optimizer.zero_grad(); loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(clone.parameters(),5.,error_if_nonfinite=True)
    if not bool(grad_norm > 0): raise ValueError('No gradient in official clone')
    optimizer.step()
    if transfer.fingerprint(clone) == meta['network']: raise ValueError('Technical optimizer step did not change clone')
    clone.load_state_dict(initial); transfer.clear_caches(clone); clone.eval()
    if transfer.fingerprint(clone) != meta['network']: raise ValueError('Clone was not exactly restored')
    if transfer.fingerprint(transfer.net_of(official)) != meta['network']:
        raise ValueError('Technical probe changed official source object')
    torch.manual_seed(202610221)
    with torch.no_grad():
        draws = clone.sample(2,context=x[:1])
    if draws.shape[-1] != 28 or not bool(torch.isfinite(draws).all()):
        raise ValueError('Unexpected sample shape or nonfinite samples')
    core.check(source['path'],source['sha256'])
    return {'gradient_update_verified':True,'nonuniform_weighted_loss_verified':True,'clone_restored':True,'official_source_unchanged':True,
            'sample_shape':list(draws.shape),'technical_only':True,
            'scientific_training_started':False}
