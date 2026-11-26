"""Convert a SpiQ .dat directory to the sample-index format used in the analysis."""

import argparse
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[1] / "project" / "rimisura_v43_v1"
sys.path.insert(0, str(SOURCE))
from spiq_io import read_meta, read_spikes, write_npz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="SpiQ output directory with meta.toml and SPK/")
    parser.add_argument("output", type=Path, help="Destination .npz file")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz":
        parser.error("output must end in .npz")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    meta = read_meta(args.folder)
    trains, report = read_spikes(args.folder, meta)
    for warning in report["problems"]:
        print(f"Warning: {warning}", file=sys.stderr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        write_npz(output, trains, meta["fs"], meta["duration_s"], args.folder.stem)
    print(f"{len(trains)} channels, {report['n_spikes']} spikes, {meta['duration_s']:g} s")


if __name__ == "__main__":
    main()
