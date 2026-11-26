# Data, formats and external sources

Store local inputs under `local-data/` and generated results under `local-runs/`, or point the experiment configuration to equivalent external directories. Keep an input inventory with provenance, checksum, duration, channel metadata, analysis window and any permission that applies to redistribution.

## AutoMIND archives

The upstream [AutoMIND repository](https://github.com/mackelab/automind) links to the [authors' training data, parameter files, observations and checkpoints](https://figshare.com/s/3f1467f8fb0f328aed16). Use the filenames and expected checksums in the corresponding experiment protocol. The Demo 2 reference is identified in the archived benchmark package. Check both the format and the observation window before comparing its summary statistics.

Load historical pickle and object-array NPZ files only from known sources. Some archived scripts use these formats for checkpoints and raw simulation data.

## Experimental recordings

UTSA organoid recordings and the Wistar i23252 recording series were supplied for this research. Obtain them from the original data holders under the applicable access terms. The workflows expect preprocessed spikes, metadata and explicit observation windows. The original acquisition and historical simulation archives are held separately from this code repository.

## SpiQ inputs and conversion

[SpiQ](https://github.com/mgiugliano/SpiQ) produces `.dat` directories containing `meta.toml` and `SPK/spk_*.txt`. The historical production launcher used Julia 1.11.4 and SpQEphysTools 1.1.4. It ran `julia --project=. crunch.jl "$h5"` from the SpiQ checkout, followed by the cluster-side `spk2npz.py` converter. Preserve the recording-specific `config.toml` and metadata alongside the extracted spike files. Use the parameters recorded for each acquisition and processing run.

The script below is a portable converter built around the thesis analysis reader. It writes the sample-index format used by the analysis, with `spikes`, `fs`, `t_end` and `recording_name`.

```bash
python scripts/spiq_to_npz.py local-data/recording.dat local-data/recording.npz
```

The converter gets the sampling rate from `Tick` in microseconds and the duration from `Nsamples`. It reads times in seconds from the first column of the spike text files and converts them to indices by rounding `time * fs`. Only timestamps are exported. The input directory remains available when spike polarities or acquisition metadata are needed.

## Mean-field exploration

The Gigante integration scripts and configurations are included. The C sources supplied separately for those trials require the original files and permission to redistribute them. The needed filenames and hashes are documented in [source provenance](../project/gigante_sbi_v1/source/PROVENANCE.json). The variant used for the rare-burst experiments is identified by that provenance. For any recovered copy, check its SHA-256 before building.

## Attribution and reuse

The thesis code is attributed to Francesco Manisi. AutoMIND and AutoMEA copies retain their original license files. Other upstream tools and datasets follow their respective licenses and terms. For redistribution of thesis code or separately supplied materials, confirm permission with the relevant rights holders. This review copy does not assign a new license to the thesis code.
