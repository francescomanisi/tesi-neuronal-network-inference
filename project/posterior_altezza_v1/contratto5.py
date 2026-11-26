"""Contratto dell'ablazione 4 contro 5 statistiche (analisi originale degli autori).

Braccio nsf4: le quattro statistiche temporali del checkpoint 5065886.
Braccio nsf5: le stesse quattro piu' l'altezza media dei picchi (burst_peak_fr_mean), cioe'
la media del rate smussato agli istanti dei picchi (spike/s per unita' osservata).
Stesse righe, stesso split per gruppo, stesso QC, stesso budget e semi dichiarati.
Il dominio dell'altezza (log10, valore > 0) e' una scelta dichiarata di questo esperimento.
"""
import feature_contract as fc

HEIGHT = 'burst_peak_fr_mean'
FEATURES_4 = list(fc.FEATURES_4)
FEATURES_5 = FEATURES_4 + [HEIGHT]
ARMS = {'nsf4': FEATURES_4, 'nsf5': FEATURES_5}
# Colonne lette dalla tabella degli autori: quelle del QC del pool NSF (6 feature) + altezza.
STAGE_FEATURES = list(fc.FEATURES_6) + [HEIGHT]
HEIGHT_SPEC = {'kind': 'log10', 'lower': 1e-6, 'upper': None}


def install():
    """Aggiunge l'altezza alle trasformazioni del contratto congelato (solo in memoria)."""
    current = fc.TRANSFORMS.get(HEIGHT)
    if current is not None and current != HEIGHT_SPEC:
        raise fc.ContractError('Trasformazione altezza gia definita in modo diverso')
    fc.TRANSFORMS[HEIGHT] = dict(HEIGHT_SPEC)
    return fc


install()
