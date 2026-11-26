# Reproducing the thesis analyses

Use this index to locate the original entry point, configuration and required inputs. The small synthetic example in the [README](../README.md) verifies the detector and onset analysis on independent data. Reproducing the historical figures and scores requires the inputs listed below.

## Environment

The main Aries AutoMIND environment recorded Python 3.11.14, Brian2 2.9.0, sbi 0.22.0, PyTorch 2.10.0, nflows 0.14, NumPy 1.26.4, SciPy 1.17.1, pandas 3.0.1 and Matplotlib 3.10.8. The historical cluster environment is distinct from the small NumPy-only example. The recorded AutoMIND commit is `36624ef9ea07652a21a8631d9c38c79462b810c4`. The [Demo 2 benchmark protocol](../outputs/benchmark_demo2_v1/PROTOCOLLO.md) also records the revision of the reference notebook. Use the snapshot and version recorded for each experiment when comparing numerical results.

Install the [upstream AutoMIND package](https://github.com/mackelab/automind) in a separate environment for simulator and inference work. See each package README for its input layout and dependency versions. PyTorch builds depend on whether the cluster uses CPU or CUDA. The recorded versions describe the historical environment and do not constitute a full lockfile.

## Methods and results index

| Analysis | Entry point and configuration | Inputs and outputs |
| --- | --- | --- |
| Spike extraction and conversion | [Data and formats](data-access.md#spiq-inputs-and-conversion) | MCS HDF5, SpiQ `.dat` folders, spike NPZ |
| Original posterior predictive benchmark | [Benchmark launcher and protocol](../outputs/benchmark_demo2_v1/) · [executed script](../outputs/analisi_benchmark_demo2_20260920/report_hpc/provenance/benchmark_script.py) | Official checkpoint, prior and Demo 2 reference. Retain the candidate parameters and seeds, complete and finite rankings, and population traces. |
| Original workflow on experimental recordings | [UTSA run](../project/prova_automind_originale_sara_v1/) · [Top10 experiment](../project/top10_layout_demo2_v1/) · [§3.1 figure export](../outputs/figure_31_tre_dataset/esporta.py) | Experimental spike trains and official checkpoint. The historical UTSA reference spike trains or rates and the original complete run are needed to reconstruct the exact old figure. |
| Detector development | [v1](../project/rilevatore_rete_utsa_v1/) · [v2](../project/rilevatore_rete_utsa_v2/) · [v3](../project/rilevatore_rete_utsa_v3/) · [v4](../project/rilevatore_rete_utsa_v4/) · [v4.1](../project/rilevatore_v41_v1/) · [v4.2 verification](../project/rilevatore_v42_verifica_fix_v1/) · [v4.3](../project/rimisura_v43_v1/detector_v43.py) | Reference and annotated windows, synthetic cases and calibration settings. Spike times are in seconds. The v4.3 package contains the frozen v4.2 comparator. |
| Detector audits and benchmarks | [Comparison pilot](../project/benchmark_rilevatori_20261020_v1/) · [v4.2 background recovery](../project/v42_fondo_recupero_20261020_v1/) · [detector audit](../project/audit_rilevatori_v1/) · [filter comparison](../project/confronto_v43_filtro_v1/) | Package configurations and synthetic generators, with separate recorded inputs for tests on real and selected simulated traces. |
| Original-model morphology search | [Posterior search](../outputs/analisi_ricerca_20260921/) · [prior search](../outputs/analisi_prior_20260921/) · [targeted search](../outputs/analisi_mirata_20260921/) · [final reconstruction](../outputs/analisi_finale_20260922/) | Prior, posterior and original simulator. Use retained traces for profile and shape analysis. |
| Remeasuring simulated neurons as MEA-like units | [Morphology exploration](../project/esplorazione_morfologia_v1/) · [targeted-round observation code](../project/round_mirato_v1/misura_mea.py) | Resimulated or saved population spikes and recording metadata. |
| Six-statistic NSF and predictive checks | [Training and PPC](../project/posterior_morfologico_v4/) · [NSF reconstruction](../project/nsf_ricostruzione_v1/) · [PPC](../project/ppc_morfologico_v1/) | Official training data and the experiment's quality filter and split. Save normalization, checkpoint and split manifest. |
| Targeted shape cohort | [Selection, simulation and shape features](../project/round_mirato_v1/) | 1,500 selected training rows and 500 local parameter perturbations. Save row identity, seeds, temporal statistics and full population-rate traces. |
| Explicit shape changes in conditioning | [4 vs. 4+3 weighted pilot](../project/posterior_4plus3_v1/) | Targeted round, inclusion weights and common split. The historical training features use peak alignment. Onset-aligned scores and PPC diagnostics are a separate reanalysis. |
| Seed and adaptation sensitivity | [Multi-seed runs](../project/verifica_multiseed_v1/) · [adaptation](../project/verifica_adattamento_v1/) · [local round](../project/round_locale_0018_v1/) | Fixed configurations, seed schedule and perturbation settings. Save temporal and morphological summaries, including missing estimates. |
| Onset-based morphology and comparison with peak alignment | [Frozen onset protocol](agent-work/burst-onset-sensitivity/PROTOCOLLO.md) · [replay](../project/burst_onset_sensitivity_v1/run_audit.py) · [thesis figure scripts](../outputs/morfologia_onset_tesi/) | Existing population-rate traces, saved peaks and the comparison reference. Recomputes outcomes in a fresh output directory. |
| Burst peak height | [v4.2 workflow](../project/posterior_csv_altezza_v42_fix1/) · [v4.3 workflow](../project/posterior_csv_altezza_v43_v1/) | Official training CSV, temporal or temporal-plus-height feature sets, candidate seeds and real observations for PPC. |
| Extended fine-tuning | [Run package](../project/adattamento_v43_esteso_v1/) · [ArviZ recovery](../project/ripresa_adattamento_v43_arviz_v1/) · [Brian2 diagnostic recovery](../project/ripresa_adattamento_v43_inh_fix1/) | Official checkpoint and simulation table, the recoverable raw runs and newly simulated rows. Both comparisons use v4.3 statistics. The adapted arm updates the estimator weights. |
| Exploratory mean-field alternative | [SBI](../project/gigante_sbi_v1/) · [multi-seed PPC](../project/gigante_ppc_multiseed_v1/) · [regime expansion](../project/gigante_training_regimi5_v1/) | External C simulator, recorded parameter sets and compatible observations. The AdEx training archive belongs to a different generator. |

## Replay saved traces

The onset replay has a standalone Python entry point. To list available traces before processing them, set the absolute path to the directory containing the historical runs, then use a new output directory.

```bash
python project/burst_onset_sensitivity_v1/run_audit.py \
  --base /path/to/historical-runs \
  --out local-runs/onset-inventory \
  --inventory-only
```

Use `--override DATASET=PATH` for moved runs. See `--help` and the package README for the supported dataset labels and the reference override. Use another output directory and omit `--inventory-only` for the actual replay. Inspect the inventory for missing traces before interpreting the counts. Analyses that select retained or evaluable simulations must report their own denominator.

## Re-run an experiment with Slurm

1. Start from the package linked above. Read its protocol and identify the required inputs. Obtain any missing inputs using [Data and formats](data-access.md).
2. In a separate working copy, set the account-specific paths, Slurm partition and resources for your site. Preserve copies of the original package and scientific configuration. Many entry points refer to a specific previous run, checkpoint, archive, or sequence of restart checkpoints.
3. Keep package hash checks enabled. The historical checksum manifests include referenced fixtures and configuration files, including some external to this repository. [Package input inventory](package-inputs.md) lists missing files and checksum differences for manifests in this export. Restore the matching inputs, and record any local edits and their checksums in a new run manifest.
4. Run the package checks first. Record the source commit, input and output checksums, random seeds, package versions, and Slurm submission parameters. Save per-candidate outcomes, including incomplete and early-stopped simulations. Figure scripts may require publication-specific paths and saved arrays.

When assessing agreement with a recording, look at posterior predictive simulations across candidates and seeds. A close fit for a selected candidate is evidence about the stated comparison features under that simulator and observation procedure.
