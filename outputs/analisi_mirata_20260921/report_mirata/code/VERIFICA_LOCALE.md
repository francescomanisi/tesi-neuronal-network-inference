# Verifica locale

31 test superati: QC e casi limite; proposte riproducibili entro il prior; selezione/Pareto; gestione arresti/errori; reporting parziale e confronti appaiati. I test del worker sostituiscono il simulatore e non sono simulazioni biologiche.

Compilazione di tutti i file Python riuscita; sei helper conservati identici ai pacchetti verificati, normalizzati solo i fine riga.

Ricalcolato realmente il QC delle epoche archiviate di quattro casi precedenti e verificata la coincidenza delle mediane dei profili, occupancy e coda. Verificate le 150 proposte locali sui veri parametri numerici dei tre centri e limiti del prior documentati dal run HPC. Questo controllo non sostituisce la verifica delle unita Brian2 eseguita dal nuovo job.

```json
{
  "saved_data_checks": [
    {
      "case": "reference",
      "saved_epochs_checked": 7,
      "accepted": 7
    },
    {
      "case": "prior_108",
      "saved_epochs_checked": 7,
      "accepted": 7
    },
    {
      "case": "prior_187",
      "saved_epochs_checked": 5,
      "accepted": 5
    },
    {
      "case": "high_density_043_seed920001",
      "saved_epochs_checked": 8,
      "accepted": 8
    }
  ],
  "proposal_checks": [
    {
      "anchor": "high_density_043",
      "valid_local_proposals": 50
    },
    {
      "anchor": "prior_108",
      "valid_local_proposals": 50
    },
    {
      "anchor": "prior_187",
      "valid_local_proposals": 50
    }
  ]
}
```

Non eseguiti localmente: simulazioni AutoMIND/Brian2, caricamento dei pickle HPC con PyTorch/SBI, invio Slurm, Bash e rendering Matplotlib (dipendenze/accesso non disponibili qui). Nessuna garanzia di tempo o miglioramento scientifico. I controlli di integrita e del riferimento verranno rieseguiti prima della discovery sull'HPC.

```text
Archivio: C:\Users\franc\AppData\Local\Temp\tmpf7psyqci\report_mirata_da_condividere.tar.gz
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
test_analysis_error_recorded (test_targeted.ExecutionTests.test_analysis_error_recorded) ... ok
test_completed_worker_status_merge (test_targeted.ExecutionTests.test_completed_worker_status_merge) ... ok
test_early_stop_never_evaluated (test_targeted.ExecutionTests.test_early_stop_never_evaluated) ... ok
test_error_is_preserved (test_targeted.ExecutionTests.test_error_is_preserved) ... ok
test_local_near_boundary (test_targeted.ProtocolTests.test_local_near_boundary) ... ok
test_local_reproducible_bounded_sparse (test_targeted.ProtocolTests.test_local_reproducible_bounded_sparse) ... ok
test_pareto_tradeoff (test_targeted.ProtocolTests.test_pareto_tradeoff) ... ok
test_reflection_large_steps (test_targeted.ProtocolTests.test_reflection_large_steps) ... ok
test_reject_invalid_center (test_targeted.ProtocolTests.test_reject_invalid_center) ... ok
test_selection_budget_and_exclusion (test_targeted.ProtocolTests.test_selection_budget_and_exclusion) ... ok
test_target_scores_zero_and_tradeoff (test_targeted.ProtocolTests.test_target_scores_zero_and_tradeoff) ... ok
test_validation_seeds_disjoint_and_budget (test_targeted.ProtocolTests.test_validation_seeds_disjoint_and_budget) ... ok
test_zero_cv_is_valid (test_targeted.ProtocolTests.test_zero_cv_is_valid) ... ok
test_failed_seeds_not_hidden (test_targeted.ReportTests.test_failed_seeds_not_hidden) ... ok
test_pairs_do_not_impute_missing (test_targeted.ReportTests.test_pairs_do_not_impute_missing) ... ok
test_partial_archive_excludes_spikes_and_cache (test_targeted.ReportTests.test_partial_archive_excludes_spikes_and_cache) ... ok

----------------------------------------------------------------------
Ran 31 tests in 0.207s

OK

```
