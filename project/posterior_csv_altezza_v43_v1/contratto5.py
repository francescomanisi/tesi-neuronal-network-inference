"""Due posterior sul CSV originale, condizionati con misure sperimentali v4.3.

I bracci usano gli stessi circuiti e split. Training: statistiche originali CSV
(fit del job 147742, riusati senza riaddestrare); bersaglio e verifica primaria: v4.3.
Compatibilita NON presupposta. Quinta statistica = media delle altezze di tutti i picchi
ancorati, rate ufficiale per unita registrata. Non e un fit morfologico.

I nomi dei bracci ('csv4_v42', 'csv5_v42') e ANALYSIS_CONTRACT sono l'IDENTITA dei fit
importati: sono scritti nei loro fit_identity/stage_complete e servono a verificarli.
Non descrivono il rilevatore di questo run, che e in MEASUREMENT_CONTRACT.
"""
import feature_contract as fc

HEIGHT = 'burst_peak_fr_mean'
FEATURES_4 = list(fc.FEATURES_4)
FEATURES_5 = FEATURES_4 + [HEIGHT]
ARMS = {'csv4_v42': FEATURES_4, 'csv5_v42': FEATURES_5}
METHOD = {'csv4_v42': 'v43', 'csv5_v42': 'v43'}
LABEL = {'csv4_v42': 'Classico: 4 statistiche -> ingresso v4.3',
         'csv5_v42': 'Con altezza: 4 + altezza -> ingresso v4.3'}
SHORT = {'csv4_v42': '4 statistiche (classico)', 'csv5_v42': '4 + altezza'}
# Identita del training importato (invariata: verificata contro i file del job 147742).
ANALYSIS_CONTRACT = {'training_extractor': 'original_authors_csv',
                     'conditioning_extractor': 'v42', 'ppc_extractor': 'v42',
                     'mixed_extractor_exploratory': True}
# Rilevatore effettivamente usato in questo run per bersaglio reale e PPC.
MEASUREMENT_CONTRACT = {'training_extractor': 'original_authors_csv',
                        'conditioning_extractor': 'v43', 'ppc_extractor': 'v43',
                        'mixed_extractor_exploratory': True,
                        'imported_fit_identity': dict(ANALYSIS_CONTRACT)}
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
