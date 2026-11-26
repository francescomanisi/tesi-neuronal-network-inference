# HPC A11 replay

The local experiment has no A11 raw pickle. This directory contains the
optional HPC replay and no result from it.

Pinned input:

```
/scratch1/fmanisi/automind_sara_test/fattibilita_riaddestramento/20261014T143132Z_mQROmL/B_simulazioni/riga_0900705/simulation_raw.pickle
sha256 1a5e08de3aa66ee39cef813878060d02453915122bc4cae62aaed5dddc8ac80f
```

The replay selects `exc_spikes` only, requires exactly 200 native excitatory
units, and checks the 200.1 s duration. It bins the full source, then analyzes
the crop [80,200) s and reports the target zoom [160,180) s in absolute source
times. A missing file, a changed hash, or a different population produces an
explicit failed report. Synthetic data is not a fallback.

The extracted layout is:

```text
studio_rumore_burst_v1/
  project/studio_rumore_burst_v1/
  outputs/studio_rumore_burst_v1/
  ARCHIVE_MANIFEST.json
```

Extract and launch:

```bash
unzip studio_rumore_burst_v1.zip
cd studio_rumore_burst_v1
bash project/studio_rumore_burst_v1/hpc/run_a11.sh /scratch1/fmanisi/tesi_automind/env_automind/bin/python
```

The launcher verifies `SOURCE_MANIFEST.json` and `HPC_THRESHOLDS.json`, then
submits `job_a11.slurm` (4 CPU, 16 GB, one hour) and prints the job ID, unique
run directory, and report archive path. Before submission, the launcher copies
and verifies a snapshot of source, config and thresholds in a unique `mktemp`
directory; queued jobs therefore use the submitted snapshot. The job verifies
it again, caps BLAS/OpenMP threads, and traps failure so
that logs and `report_a11_replay.tar.gz` are archived with the exit code.
There is no synchronous login-node replay and no submission from the local
workstation.
