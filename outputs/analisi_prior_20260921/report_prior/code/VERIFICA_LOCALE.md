# Verifica locale

benchmark_core.py: identico al precedente helper verificato, normalizzati solo i fine riga.
morphology_core.py: identico al precedente helper verificato, normalizzati solo i fine riga.

Test di matematica, selezione e reporting realmente eseguiti. Due test di gestione errori usano un simulatore sostituito per verificare esclusione degli arresti e conservazione degli errori; non sono test del modello biologico.

Il nuovo flusso completo non e stato eseguito qui: AutoMIND, Brian2, PyTorch/SBI, Matplotlib e i dati originali sono sull'HPC. Nessuna garanzia di fit, tempo di esecuzione o generalizzazione. La sintassi Python e compilabile. Script Bash revisionati, non eseguiti localmente (Bash non disponibile).

```text
ARCHIVIO: C:\Users\franc\AppData\Local\Temp\tmpstb_sp11\report_prior_da_condividere.tar.gz
test_budget_and_seed_separation (test_search.SearchTests.test_budget_and_seed_separation) ... ok
test_constant_intervals_unusable_for_log_cv (test_search.SearchTests.test_constant_intervals_unusable_for_log_cv) ... ok
test_declared_scales_and_equal_blocks (test_search.SearchTests.test_declared_scales_and_equal_blocks) ... ok
test_early_stop_excluded_before_analysis (test_search.SearchTests.test_early_stop_excluded_before_analysis) ... ok
test_exact_match_zero_scores (test_search.SearchTests.test_exact_match_zero_scores) ... ok
test_invalid_inputs_never_ranked (test_search.SearchTests.test_invalid_inputs_never_ranked) ... ok
test_log_scales_symmetric_for_inverse_ratios (test_search.SearchTests.test_log_scales_symmetric_for_inverse_ratios) ... ok
test_pareto_retains_tradeoffs (test_search.SearchTests.test_pareto_retains_tradeoffs) ... ok
test_partial_report_archive_contains_no_raw_pickle (test_search.SearchTests.test_partial_report_archive_contains_no_raw_pickle) ... ok
test_prior_names_mismatch_rejected (test_search.SearchTests.test_prior_names_mismatch_rejected) ... ok
test_prior_sampler_uses_only_unconditional_sample (test_search.SearchTests.test_prior_sampler_uses_only_unconditional_sample) ... ok
test_repeated_simulator_failure_not_reclassified_as_no_bursts (test_search.SearchTests.test_repeated_simulator_failure_not_reclassified_as_no_bursts) ... ok
test_sampling_source_has_no_posterior_sampling_call (test_search.SearchTests.test_sampling_source_has_no_posterior_sampling_call) ... ok
test_selection_deduplicates_and_respects_prior_arm (test_search.SearchTests.test_selection_deduplicates_and_respects_prior_arm) ... ok
test_selection_keeps_timing_control_and_augmented_winners (test_search.SearchTests.test_selection_keeps_timing_control_and_augmented_winners) ... ok
test_shape_penalty_not_percent (test_search.SearchTests.test_shape_penalty_not_percent) ... ok
test_shape_selection_keeps_different_morphology_despite_bad_timing (test_search.SearchTests.test_shape_selection_keeps_different_morphology_despite_bad_timing) ... ok
test_three_peaks_required_and_common_window (test_search.SearchTests.test_three_peaks_required_and_common_window) ... ok
test_validation_does_not_hide_failures (test_search.SearchTests.test_validation_does_not_hide_failures) ... ok

----------------------------------------------------------------------
Ran 19 tests in 0.134s

OK
```
