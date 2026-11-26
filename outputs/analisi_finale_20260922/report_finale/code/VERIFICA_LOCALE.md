# Verifica locale

35 test superati: formule temporali, aree cumulative, risalite, casi limite del QC, assenza di compensazione tra domini, dati mancanti, copertura insufficiente, sensibilita, controllo interno del riferimento, gestione repliche e report parziale. Anche il percorso rate sintetico -> QC -> feature -> calibrazione -> confronto -> JSON/NPZ e stato eseguito.

Tre helper sono identici alle versioni precedenti; fine riga normalizzati. Tutti i file Python compilano. Il driver non chiama simulatore, training o campionamento dal posterior. Il preflight HPC controlla soltanto i percorsi, non avvia analisi pesanti sul nodo di login.

Applicazione locale realmente eseguita alle 118 esecuzioni con epoche disponibili: 89 dal rapporto della rianalisi prior e 29 dalla ricerca mirata. Il protocollo e la calibrazione erano gia congelati e i loro hash sono rimasti invariati. Questa e una rianalisi retrospettiva su un sottoinsieme selezionato dagli archivi disponibili, NON una conclusione sui 583 casi.

```json
{
  "local_subset_only": true,
  "cases": 118,
  "counts": {
    "strict": {
      "not_jointly_compatible": 50,
      "inconclusive": 68
    },
    "primary": {
      "not_jointly_compatible": 50,
      "inconclusive": 68
    },
    "lenient": {
      "not_jointly_compatible": 50,
      "inconclusive": 68
    }
  },
  "protocol_sha256": "63afd67d0fb341024d792ff55521ec61051945e72a293698c25a92279fe2e05a",
  "calibration_sha256": "d5886f6550a05345d0cce2c245ae277f44caebdebb2d2a1a0a38235adaea4a28"
}
```

Controllo interno riferimento: 4/7 entro tutti i limiti costruiti sugli altri sei eventi. Questo NON convalida la copertura predittiva. Alcuni criteri della coda e delle risalite dipendono dai pochi eventi disponibili. Nessuna soglia e stata ritoccata dopo questo risultato.

Non eseguiti localmente: caricamento e rianalisi dei raw HPC completi, Slurm, Bash e rendering Matplotlib. Non sono disponibili qui tutte le dipendenze scientifiche del cluster. I controlli del codice e del riferimento saranno ripetuti dal job prima dei candidati. Il nuovo programma non e ancora stato eseguito integralmente sull'HPC.

```text
Report: C:\Users\franc\AppData\Local\Temp\tmp8psyj44r\report_finale_da_condividere.tar.gz
test_good_shape_cannot_compensate_timing (test_final.GateTests.test_good_shape_cannot_compensate_timing) ... ok
test_good_timing_cannot_compensate_missing_tail (test_final.GateTests.test_good_timing_cannot_compensate_missing_tail) ... ok
test_identity_and_no_reference_mutation (test_final.GateTests.test_identity_and_no_reference_mutation) ... ok
test_leave_one_out_reveals_outlier_no_retuning (test_final.GateTests.test_leave_one_out_reveals_outlier_no_retuning) ... ok
test_low_sample_count_and_low_coverage_inconclusive (test_final.GateTests.test_low_sample_count_and_low_coverage_inconclusive) ... ok
test_median_cannot_hide_mixture (test_final.GateTests.test_median_cannot_hide_mixture) ... ok
test_missing_crossing_not_silently_ignored (test_final.GateTests.test_missing_crossing_not_silently_ignored) ... ok
test_sensitivity_monotonic (test_final.GateTests.test_sensitivity_monotonic) ... ok
test_band_negative_values_preserved (test_final.TemporalTests.test_band_negative_values_preserved) ... ok
test_flat_tail_has_late_mass (test_final.TemporalTests.test_flat_tail_has_late_mass) ... ok
test_indices_qc_checked (test_final.TemporalTests.test_indices_qc_checked) ... ok
test_mass_analytic_triangle (test_final.TemporalTests.test_mass_analytic_triangle) ... ok
test_risings_detected_not_noise_clamped (test_final.TemporalTests.test_risings_detected_not_noise_clamped) ... ok
test_decision_requires_complete_audit (test_final.WorkflowTests.test_decision_requires_complete_audit) ... ok
test_inventory_distinguishes_xo_and_missing (test_final.WorkflowTests.test_inventory_distinguishes_xo_and_missing) ... ok
test_no_simulation_training_sampling_calls_in_driver (test_final.WorkflowTests.test_no_simulation_training_sampling_calls_in_driver) ... ok
test_partial_report_created_without_figures (test_final.WorkflowTests.test_partial_report_created_without_figures) ... ok
test_reference_instability_overrides_negative_model_conclusion (test_final.WorkflowTests.test_reference_instability_overrides_negative_model_conclusion) ... ok
test_save_case_end_to_end_from_rate (test_final.WorkflowTests.test_save_case_end_to_end_from_rate) ... ok
test_three_replicas_required_all_seeds_distinct (test_final.WorkflowTests.test_three_replicas_required_all_seeds_distinct) ... ok
test_empty_events_preserved (test_quality.Tests.test_empty_events_preserved) ... ok
test_fluctuations_can_exclude_large_relative_excursion (test_quality.Tests.test_fluctuations_can_exclude_large_relative_excursion) ... ok
test_identical_comparison_zero (test_quality.Tests.test_identical_comparison_zero) ... ok
test_incomplete_and_overlapping_epochs (test_quality.Tests.test_incomplete_and_overlapping_epochs) ... ok
test_insufficient_epochs_not_scored (test_quality.Tests.test_insufficient_epochs_not_scored) ... ok
test_near_machine_precision_amplitude (test_quality.Tests.test_near_machine_precision_amplitude) ... ok
test_negative_nonfinite_wrong_shape_rejected (test_quality.Tests.test_negative_nonfinite_wrong_shape_rejected) ... ok
test_no_clipping_of_normalized_negative_values (test_quality.Tests.test_no_clipping_of_normalized_negative_values) ... ok
test_nonpositive_amplitude (test_quality.Tests.test_nonpositive_amplitude) ... ok
test_periodic_events_do_not_block_morphology (test_quality.Tests.test_periodic_events_do_not_block_morphology) ... ok
test_sensitivity_stricter_cannot_increase_acceptance (test_quality.Tests.test_sensitivity_stricter_cannot_increase_acceptance) ... ok
test_tail_fraction_and_missing_crossing (test_quality.Tests.test_tail_fraction_and_missing_crossing) ... ok
test_tonic_small_excursion_excluded (test_quality.Tests.test_tonic_small_excursion_excluded) ... ok
test_triangle_analytic_widths (test_quality.Tests.test_triangle_analytic_widths) ... ok
test_zero_mad_is_explicit_no_division (test_quality.Tests.test_zero_mad_is_explicit_no_division) ... ok

----------------------------------------------------------------------
Ran 35 tests in 0.203s

OK

```
