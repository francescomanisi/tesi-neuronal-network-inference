"""Controllo ufficiale e due posterior v4.2: fresco e fine tuning (quattro ingressi).

I bracci usano gli stessi circuiti e split; l'estrattore e coerente fra training,
bersaglio e verifica predittiva. Quinta statistica = media delle altezze di tutti
i picchi ancorati, rate ufficiale per unita registrata. Non e un fit morfologico.
"""
import feature_contract as fc

HEIGHT = 'burst_peak_fr_mean'
FEATURES_4 = list(fc.FEATURES_4)
FEATURES_5 = FEATURES_4 + [HEIGHT]
ARMS = {'official': FEATURES_4, 'fresh_v42': FEATURES_4, 'finetuned_v42': FEATURES_4}
METHOD = {'official': 'originale', 'fresh_v42': 'v42', 'finetuned_v42': 'v42'}
LABEL = {'official': 'Posterior ufficiale invariato - analisi originale',
         'fresh_v42': 'v4.2 - nuovo posterior da zero',
         'finetuned_v42': 'v4.2 - fine tuning del posterior ufficiale'}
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
