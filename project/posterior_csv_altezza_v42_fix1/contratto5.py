"""Due posterior sul CSV originale, condizionati con misure sperimentali v4.2.

I bracci usano gli stessi circuiti e split. Training: statistiche originali CSV;
bersaglio e verifica primaria: v4.2. Compatibilita NON presupposta. Quinta statistica = media delle altezze di tutti
i picchi ancorati, rate ufficiale per unita registrata. Non e un fit morfologico.
"""
import feature_contract as fc

HEIGHT = 'burst_peak_fr_mean'
FEATURES_4 = list(fc.FEATURES_4)
FEATURES_5 = FEATURES_4 + [HEIGHT]
ARMS = {'csv4_v42': FEATURES_4, 'csv5_v42': FEATURES_5}
METHOD = {'csv4_v42': 'v42', 'csv5_v42': 'v42'}
LABEL = {'csv4_v42': 'CSV originale 4 -> ingresso v4.2', 'csv5_v42': 'CSV originale 4 + altezza -> ingresso v4.2'}
ANALYSIS_CONTRACT = {'training_extractor': 'original_authors_csv',
                     'conditioning_extractor': 'v42', 'ppc_extractor': 'v42',
                     'mixed_extractor_exploratory': True}
# Stesse righe nei due fit: QC sulle sole cinque misure necessarie.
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
