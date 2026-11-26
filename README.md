# Inference of Neuronal Network Mechanisms from Multisite Electrophysiological Recordings

Research code for Francesco Manisi's master's thesis. The study evaluates whether simulation-based inference can recover parameter configurations of a neuronal network model that reproduce selected aspects of activity recorded with microelectrode arrays. It uses AutoMIND's clustered AdEx network and compares burst detectors, analyses burst morphology and peak height, and adapts the posterior estimator to statistics extracted with the v4.3 detector.

## Run a synthetic example

Python 3.11 or 3.12 is sufficient for these checks. The example uses generated spike trains and a generated population rate.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-smoke.txt
python examples/synthetic_bursts.py
```

On Windows PowerShell, activate the environment with ` .\.venv\Scripts\Activate.ps1 `. The example runs the archived v4.2 and v4.3 implementations and checks an onset estimate made with the quiet-baseline procedure.

## Find an experiment

| Workflow | Starting point |
| --- | --- |
| Spike extraction and conversion from SpiQ | [Data and formats](docs/data-access.md) · [conversion script](scripts/spiq_to_npz.py) |
| Original AutoMIND workflow and Demo 2 benchmark | [Benchmark package](outputs/benchmark_demo2_v1/) |
| Network burst detection and version comparisons | [v4.3 package](project/rimisura_v43_v1/) · [detector benchmark](project/benchmark_rilevatori_20261020_v1/) |
| Burst morphology with a quiet baseline and onset alignment | [Protocol](docs/agent-work/burst-onset-sensitivity/PROTOCOLLO.md) · [implementation](project/burst_onset_sensitivity_v1/) |
| Training, posterior predictive simulations and figure generation | [Experiment index and reconstruction instructions](docs/reproduction.md) |
| Exploratory mean-field model | [Gigante SBI package](project/gigante_sbi_v1/) · [external source requirements](docs/data-access.md#mean-field-exploration) |

Historical source files keep their package names and original bytes. Some source directories retain an `outputs/` prefix so historical relative imports still resolve. The [source manifest](docs/source-manifest.tsv) identifies these copies by path and SHA-256. Read the [reproduction instructions](docs/reproduction.md) before using a Slurm launcher. Several launchers refer to the original Aries account, input archives, or run directories.

The repository contains the research scripts and selected study configuration files. Access to experimental recordings, historical simulation traces, checkpoints and third-party files is described in [Data and formats](docs/data-access.md). The synthetic example can be run independently of those inputs.

Use [the citation metadata](CITATION.cff) to cite the thesis code. The AutoMIND source copies retain their upstream license notices. See the [attribution notes](docs/data-access.md#attribution-and-reuse) for the remaining code.
