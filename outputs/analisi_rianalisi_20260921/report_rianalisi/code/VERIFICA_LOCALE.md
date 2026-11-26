# Verifica locale

Helper legacy identico a quello del pilota, fine riga normalizzati.

Test sintetici di QC, attraversamenti, aree, casi limite, esclusioni e report parziale realmente eseguiti; compilazione Python riuscita.

Controllo sui DIECI profili mediani reali salvati: riferimento, tre repliche 045, tre 108 e tre 043. Il 045 viene escluso; gli altri accettati. Questi controlli su mediane NON sostituiscono il QC delle singole epoche, disponibili nei raw soltanto su HPC.

Non eseguiti localmente: flusso scientifico HPC completo, ricostruzione dai raw, rendering delle nuove figure, script Bash (dipendenze HPC e Bash non disponibili). Nessuna convalida biologica delle soglie; sensibilita esplicita nel report HPC.

```json
{
  "reference": {
    "qc_accepted": true,
    "relative_amplitude": 1.0,
    "qc_reasons": []
  },
  "prior_045_920001": {
    "qc_accepted": false,
    "relative_amplitude": 0.006087734417767639,
    "qc_reasons": [
      "small_excursion_relative_to_peak",
      "small_excursion_relative_to_local_fluctuations"
    ]
  },
  "prior_045_920002": {
    "qc_accepted": false,
    "relative_amplitude": 0.0034959233313061533,
    "qc_reasons": [
      "small_excursion_relative_to_peak",
      "small_excursion_relative_to_local_fluctuations"
    ]
  },
  "prior_045_920003": {
    "qc_accepted": false,
    "relative_amplitude": 0.005184744992930134,
    "qc_reasons": [
      "small_excursion_relative_to_peak",
      "small_excursion_relative_to_local_fluctuations"
    ]
  },
  "prior_108_920001": {
    "qc_accepted": true,
    "relative_amplitude": 1.0,
    "qc_reasons": []
  },
  "prior_108_920002": {
    "qc_accepted": true,
    "relative_amplitude": 0.9999507234176127,
    "qc_reasons": []
  },
  "prior_108_920003": {
    "qc_accepted": true,
    "relative_amplitude": 0.9998210272748886,
    "qc_reasons": []
  },
  "high_density_043_920001": {
    "qc_accepted": true,
    "relative_amplitude": 0.9993880414042943,
    "qc_reasons": []
  },
  "high_density_043_920002": {
    "qc_accepted": true,
    "relative_amplitude": 0.999439890693969,
    "qc_reasons": []
  },
  "high_density_043_920003": {
    "qc_accepted": true,
    "relative_amplitude": 0.9990857962795158,
    "qc_reasons": []
  }
}
```

```text
REPORT: C:\Users\franc\AppData\Local\Temp\tmp1uh7m04y\report_rianalisi_da_condividere.tar.gz
test_driver_has_no_simulator_or_posterior_sampling_call (test_quality.Tests.test_driver_has_no_simulator_or_posterior_sampling_call) ... ok
test_empty_events_preserved (test_quality.Tests.test_empty_events_preserved) ... ok
test_fluctuations_can_exclude_large_relative_excursion (test_quality.Tests.test_fluctuations_can_exclude_large_relative_excursion) ... ok
test_identical_comparison_zero (test_quality.Tests.test_identical_comparison_zero) ... ok
test_incomplete_and_overlapping_epochs (test_quality.Tests.test_incomplete_and_overlapping_epochs) ... ok
test_insufficient_epochs_not_scored (test_quality.Tests.test_insufficient_epochs_not_scored) ... ok
test_near_machine_precision_amplitude (test_quality.Tests.test_near_machine_precision_amplitude) ... ok
test_negative_nonfinite_wrong_shape_rejected (test_quality.Tests.test_negative_nonfinite_wrong_shape_rejected) ... ok
test_no_clipping_of_normalized_negative_values (test_quality.Tests.test_no_clipping_of_normalized_negative_values) ... ok
test_nonpositive_amplitude (test_quality.Tests.test_nonpositive_amplitude) ... ok
test_partial_report_includes_censored_and_excludes_full_rate (test_quality.Tests.test_partial_report_includes_censored_and_excludes_full_rate) ... ok
test_periodic_events_do_not_block_morphology (test_quality.Tests.test_periodic_events_do_not_block_morphology) ... ok
test_sensitivity_stricter_cannot_increase_acceptance (test_quality.Tests.test_sensitivity_stricter_cannot_increase_acceptance) ... ok
test_tail_fraction_and_missing_crossing (test_quality.Tests.test_tail_fraction_and_missing_crossing) ... ok
test_tonic_small_excursion_excluded (test_quality.Tests.test_tonic_small_excursion_excluded) ... ok
test_triangle_analytic_widths (test_quality.Tests.test_triangle_analytic_widths) ... ok
test_zero_mad_is_explicit_no_division (test_quality.Tests.test_zero_mad_is_explicit_no_division) ... ok

----------------------------------------------------------------------
Ran 17 tests in 0.117s

OK

```
