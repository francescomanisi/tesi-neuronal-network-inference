# Verifica locale del pacchetto

Test matematici e controlli degli input eseguiti con Python e NumPy locali.
Nessuna analisi su nuovi dati sperimentali eseguita: i pickle sono sull'HPC.
SciPy, Matplotlib, Brian2 e AutoMIND non sono disponibili nell'ambiente locale;
integrazione con queste librerie e rendering delle figure restano da verificare nel job.
Nessuna shell Bash locale disponibile: script di lancio revisionati, non eseguiti qui.

```text
test_hash_ledger_readonly (test_diagnostica.DiagnosticTests.test_hash_ledger_readonly) ... ok
test_height_changes_without_shape_change (test_diagnostica.DiagnosticTests.test_height_changes_without_shape_change) ... ok
test_missing_decay_is_not_zero (test_diagnostica.DiagnosticTests.test_missing_decay_is_not_zero) ... ok
test_nan_rate_rejected (test_diagnostica.DiagnosticTests.test_nan_rate_rejected) ... ok
test_no_bursts_is_not_zero_error (test_diagnostica.DiagnosticTests.test_no_bursts_is_not_zero_error) ... ok
test_no_writes_to_source (test_diagnostica.DiagnosticTests.test_no_writes_to_source) ... ok
test_partial_duration_rejected (test_diagnostica.DiagnosticTests.test_partial_duration_rejected) ... ok
test_shape_changes_without_height_change (test_diagnostica.DiagnosticTests.test_shape_changes_without_height_change) ... ok
test_triangle_known_times (test_diagnostica.DiagnosticTests.test_triangle_known_times) ... ok
test_window_and_overlapping_peaks (test_diagnostica.DiagnosticTests.test_window_and_overlapping_peaks) ... ok

----------------------------------------------------------------------
Ran 10 tests in 0.135s

OK
```
