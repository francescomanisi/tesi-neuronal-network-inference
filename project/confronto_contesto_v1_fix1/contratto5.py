"""Quattro posterior freschi: originale/v4.2, ciascuno con quattro/cinque statistiche.

I bracci usano gli stessi circuiti e split; l'estrattore e coerente fra training,
bersaglio e verifica predittiva. Quinta statistica = media delle altezze di tutti
i picchi ancorati, rate ufficiale per unita registrata. Non e un fit morfologico.
"""
import feature_contract as fc

HEIGHT = 'burst_peak_fr_mean'
FEATURES_4 = list(fc.FEATURES_4)
FEATURES_5 = FEATURES_4 + [HEIGHT]
ARMS = {'nsf4': FEATURES_4, 'nsf5': FEATURES_5,
        'v42_4': FEATURES_4, 'v42_5': FEATURES_5}
METHOD = {'nsf4': 'originale', 'nsf5': 'originale', 'v42_4': 'v42', 'v42_5': 'v42'}
LABEL = {'nsf4': 'Originale - 4 statistiche', 'nsf5': 'Originale - 4 + altezza',
         'v42_4': 'v4.2 - 4 statistiche', 'v42_5': 'v4.2 - 4 + altezza'}
# La coorte congiunta usa cinque misure ricalcolate da entrambi gli estrattori.
STAGE_FEATURES = list(FEATURES_5)
HEIGHT_SPEC = {'kind': 'log10', 'lower': 1e-6, 'upper': None}


def install():
    """Aggiunge l'altezza alle trasformazioni del contratto congelato (solo in memoria)."""
    current = fc.TRANSFORMS.get(HEIGHT)
    if current is not None and current != HEIGHT_SPEC:
        raise fc.ContractError('Trasformazione altezza gia definita in modo diverso')
    fc.TRANSFORMS[HEIGHT] = dict(HEIGHT_SPEC)
    return fc


install()
