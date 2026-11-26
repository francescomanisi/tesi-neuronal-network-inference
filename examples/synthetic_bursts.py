"""Run the archived detectors and the onset method on synthetic data."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project" / "rimisura_v43_v1"))
import detector_v42
import detector_v43

sys.path.insert(0, str(ROOT / "project" / "burst_onset_sensitivity_v1"))
import onset_analysis


def main():
    rng = np.random.default_rng(17)
    duration = 90.0
    burst_times = (20.0, 45.0, 70.0)
    trains = []
    for _ in range(32):
        background = rng.uniform(0, duration, rng.poisson(duration * 0.13))
        bursts = [rng.uniform(t - 0.22, t + 0.22, size=9) for t in burst_times]
        trains.append(np.sort(np.concatenate([background, *bursts])))

    for version, detector in (("v4.2", detector_v42), ("v4.3", detector_v43)):
        result = detector.detect(trains, duration)
        peaks = [event["peak_s"] for event in result["events"]]
        if not all(any(abs(peak - t) <= 0.4 for peak in peaks) for t in burst_times):
            raise RuntimeError(f"{version} missed an injected event: {peaks}")
        print(f"{version}: peaks (s) {peaks}")

    t = np.arange(12_000) * 0.001
    rate = 2.0 + 10.0 * np.interp(t, [0, 5, 5.4, 6, 12], [0, 0, 1, 0, 0])
    onset, reason = onset_analysis.estimate_onset(
        t, rate, onset_analysis.load_smoothed(rate), 5.4, -np.inf, 0.0
    )
    if onset is None:
        raise RuntimeError(f"Could not estimate the synthetic onset: {reason}")
    if not 5.03 < onset["onset_s"] < 5.05 or onset["quiet_baseline"] != 2.0:
        raise RuntimeError(f"Unexpected onset or baseline: {onset}")
    print(f"Onset: {onset['onset_s']:.3f} s, quiet baseline: {onset['quiet_baseline']:.1f}")


if __name__ == "__main__":
    main()
