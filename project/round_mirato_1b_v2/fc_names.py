"""Nomi delle feature e delle metriche di forma usati dall'esplorazione."""
import feature_contract as fc

FEATURES_6 = list(fc.FEATURES_6)
FEATURES_EXTRA = ["burst_onset_time_mean", "burst_corr_mean", "burst_corr_std",
                  "burst_width_std", "burst_interval_std", "burst_numsubpeaks_std",
                  "burst_mean_fr_std"]
FEATURES_ALL = FEATURES_6 + FEATURES_EXTRA
# Feature su cui si legge l'effetto della misura (quelle fuori o al bordo del training).
KEY_FEATURES = ["burst_mean_fr_mean", "burst_numsubpeaks_mean", "burst_width_std",
                "burst_mean_fr_std", "burst_corr_mean"]
SHAPE_KEYS = ["rise_10_90_s", "decay_90_10_s", "width_50_s", "late_area_fraction",
              "occupancy80_first_second", "time_above50_postpeak_s", "tail_level_2p5_3"]
