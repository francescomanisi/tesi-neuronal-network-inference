"""Matched detector/adaptation comparison; four official temporal inputs."""
import feature_contract as fc

HEIGHT = 'burst_peak_fr_mean'
FEATURES_4 = list(fc.FEATURES_4)
FEATURES_5 = FEATURES_4 + [HEIGHT]
ARMS = {name: list(FEATURES_4) for name in
        ('official_v42', 'official_v43', 'finetuned_v42', 'finetuned_v43')}
METHOD = {name: name.rsplit('_', 1)[1] for name in ARMS}
LABEL = {
    'official_v42': 'Pesi ufficiali invariati + ingresso v4.2 (sperimentale)',
    'official_v43': 'Pesi ufficiali invariati + ingresso v4.3 (sperimentale)',
    'finetuned_v42': 'Posterior adattato e misurato con v4.2',
    'finetuned_v43': 'Posterior adattato e misurato con v4.3 completa',
}
MEASUREMENT_METHODS = ('originale', 'v42', 'v43')
STAGE_METHODS = ('v42', 'v43')
STAGE_FEATURES = list(FEATURES_5)
HEIGHT_SPEC = {'kind': 'log10', 'lower': 1e-6, 'upper': None}


def is_control(arm):
    if arm not in ARMS:
        raise ValueError('Unplanned arm: ' + str(arm))
    return arm.startswith('official_')


def install():
    """Aggiunge l'altezza alle trasformazioni del contratto congelato (solo in memoria)."""
    current = fc.TRANSFORMS.get(HEIGHT)
    if current is not None and current != HEIGHT_SPEC:
        raise fc.ContractError('Trasformazione altezza gia definita in modo diverso')
    fc.TRANSFORMS[HEIGHT] = dict(HEIGHT_SPEC)
    return fc


install()
