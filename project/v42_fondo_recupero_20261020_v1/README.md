# v4.2 background verification and short-packet recovery

Frozen contract: `docs/agent-work/v42_fondo_recupero_20261020/PLAN.md`.

The direct `detect_counts` implementation of v4.1/v4.2 is NumPy only. This
package runs that actual implementation locally and on HPC; the author/hybrid
backend is required only for official80 and hybrid_drop80.

## Frozen design

- Raw aggregate 0.1 s integer counts; Haar is display only.
- New background studentized score uses full 5 s winsorized flanks, 0.2 s
  guards, five Bartlett lags, variance floor 0.25 and widths 0.2-5 s.
- Calibration is 128 recordings in each of the five nuisance families with
  seed root `2026122000`; `q` is saved in `data/CALIBRATION.json` before any
  fresh evaluation.
- Fresh evaluation has 192 cases (12 families x 16) with seed root
  `2026122100`; the previous 192 cases remain development/regression.
- Local direct v41/v42 and ablations cover the two legacy controls, A13, and a
  predeclared 24-case subset (replicate 0/1 per family). New standalone scan
  and recovery cover all 192 fresh cases.
- `hybrid_drop80` and `official80` are pending locally without the true
  backend; missing data/dependency is never converted to zero.

## Local

The frozen calibration can be reused only when its config and maxima hashes
match:

```
python src/run_local.py --workspace <workspace> \
  --out ../../outputs/v42_fondo_recupero_20261020_v1 \
  --reuse-calibration --reuse-base
```

See `FAMILY_METRICS.json`, `CALIBRATION_HOLDOUT.json`, `cases/`,
`DEVELOPMENT_RESULTS.json`, `REAL_RESULTS.json`, `DIAGNOSI.md` and
`gallery/APRI_QUI.html`.

## HPC

`hpc/submit.sh` freezes a unique snapshot, verifies the manifest and submits
`hpc/job.slurm` (ulow, 4 CPUs, 16 GB, 12 h, four independent workers, one BLAS
thread each). The job recomputes the calibration maxima and verifies q before
running fresh/development/control/real cases, archives every run in an EXIT
trap, and resumes only complete cases with identical run identity.
