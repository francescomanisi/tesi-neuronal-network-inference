# HPC submission

From the extracted ZIP root:

```bash
bash project/v42_fondo_recupero_20261020_v1/hpc/submit.sh \
  /scratch1/fmanisi/tesi_automind/env_automind/bin/python
```

The script verifies the frozen project, creates a unique `mktemp` run root,
copies and re-verifies the snapshot, and submits a `ulow` Slurm job with 4 CPUs,
16 GB and a 12 h limit. Four independent worker processes run with BLAS forced
to one thread. The job re-verifies the bundle and recomputes calibration `q`
before any case runs; a calibration mismatch stops the job.

Outputs:

- `SUMMARY.json`, `progress.json`, `CALIBRATION_VERIFY.json`;
- `HPC_METRICS.json/csv`;
- `cases/<id>/status.json`, `result.json`, `arrays.npz`, `worker.log`;
- `gallery/APRI_QUI.html` and images;
- `report_v42_recovery.tar.gz`, created by the EXIT trap even on failure.

The legacy controls (`NULL_tonic`, `NULL_single_channel`, `A13`) are rerun
directly and, when the true backend exists, checked against cached author
counts. Count mismatch is a failure; missing backend is explicit pending and is
not a zero-event success. A11, UTSA and Demo2 are pending if their pinned raw
inputs are unavailable. A11 is read only after SHA verification and is cropped
to `[80,200)` s.
