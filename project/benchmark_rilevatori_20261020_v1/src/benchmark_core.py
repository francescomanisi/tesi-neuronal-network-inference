"""Frozen rules for the detector comparison pilot.

NumPy only. This module generates the fresh synthetic cohort and computes the
three frozen NumPy evidence scans. It never fits a threshold to a count.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


DT = 0.1
DURATION = 120.0
N_BINS = 1200
N_CHANNELS = 60
FLANK_S = 5.0
GUARD_S = 0.2
WIDTHS_S = (0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0, 5.0)
COMMON_START = 5.25
COMMON_STOP = 114.75
MATCH_TOLERANCE_S = 0.2
SEED_ROOT = 2026112000
BOOTSTRAP_SEED = 2026102001
BOOTSTRAP_REPLICATES = 2000

CUTOFF_POISSON_BASELINE = 16.74731110491667
CUTOFF_POISSON_BROAD = 329.91999472013845
CUTOFF_VARIANCE_HAC = 9.938270125468742

METHODS = (
    "v42",
    "hybrid_drop80",
    "poisson_baseline",
    "poisson_broad",
    "variance_hac",
    "official80",
)
PRIMARY = ("v42", "hybrid_drop80", "poisson_baseline", "poisson_broad",
           "variance_hac")
REFERENCE = "official80"
LOCAL_NUMPY_METHODS = ("poisson_baseline", "poisson_broad", "variance_hac")
LOCAL_PENDING = ("v42", "hybrid_drop80", "official80")

METHOD_LABELS = {
    "v42": "v4.2",
    "hybrid_drop80": "Ibrido calo 80%",
    "poisson_baseline": "Poisson base",
    "poisson_broad": "Poisson allargato",
    "variance_hac": "Varianza-media HAC",
    "official80": "AutoMIND 80% (riferimento)",
}


FAMILIES = (
    dict(id=1, key="tonic_poisson", group="nuisance",
         title="Fondo Poisson tonico 3 Hz/canale (18 conteggi/bin)",
         note="Nuisance: canali indipendenti a tasso costante."),
    dict(id=2, key="independent_bin_overdispersion", group="nuisance",
         title="Sovradispersione a bin indipendenti (NB media 18, dispersione 4)",
         note="Nuisance generativa dichiarata, non verita biologica."),
    dict(id=3, key="correlated_cox", group="nuisance",
         title="Fondo Cox correlato (media 18, sigma 0.35, tau 1.5 s)",
         note="L'attivita condivisa e correlazione, non assenza di raffiche biologiche."),
    dict(id=4, key="linear_drift", group="nuisance",
         title="Deriva lineare 6 -> 18 conteggi/bin",
         note="Nuisance senza eventi finiti iniettati."),
    dict(id=5, key="permanent_step", group="nuisance",
         title="Gradino permanente 6 -> 18 a 60 s",
         note="Nuisance senza eventi finiti iniettati."),
    dict(id=6, key="single_strong", group="positive",
         title="Pacchetti monocanale forti (100 spike in 0.5 s)",
         note="Un canale, sfondo 0.1 Hz/canale; i pacchetti chiari contano come positivi."),
    dict(id=7, key="single_weak", group="positive",
         title="Pacchetti monocanale deboli (6 spike in 0.5 s)",
         note="Basso SNR: i fallimenti sono un risultato atteso."),
    dict(id=8, key="multi_strong", group="positive",
         title="Pacchetti su 12 canali, stessi spike aggregati di single_strong",
         note="Stessi tempi aggregati e sfondo; isola il supporto multi-canale."),
    dict(id=9, key="long_plateau", group="positive",
         title="Plateau lunghi toy (4 s, eccesso 18 conteggi/bin)",
         note="Definizione generativa toy, MAI un burst A11 reale."),
    dict(id=10, key="close_pairs", group="positive",
         title="Coppie ravvicinate (0.5 s di pacchetto, pausa 0.3 s)",
         note="La pausa di 0.3 s fa parte della regola nota a due eventi."),
    dict(id=11, key="irregular_packets", group="positive",
         title="Pacchetti irregolari (intervalli uniformi 3-9 s)",
         note="Numero di eventi dipende dal seme; nessuna selezione per esito."),
    dict(id=12, key="double_peak_episode", group="ambiguity",
         title="Episodio a due lobi con valle non nulla",
         note="Verita operativa: UN episodio da 1.5 s; convenzione dichiarata."),
)
FAMILY_BY_KEY = {row["key"]: row for row in FAMILIES}
REPLICATES_PER_FAMILY = 16


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def trains_hash(trains):
    digest = hashlib.sha256()
    for train in trains:
        values = np.ascontiguousarray(np.asarray(train, dtype="<f8"))
        digest.update(np.asarray([values.size], dtype="<i8").tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def case_id(family_key, replicate):
    return "%s__r%03d" % (family_key, int(replicate))


def family_seed(family_id, replicate):
    return np.random.SeedSequence([SEED_ROOT, int(family_id), int(replicate)])


def generator(family_id, replicate):
    return np.random.default_rng(family_seed(family_id, replicate))


def bin_times(trains, duration=DURATION, dt=DT):
    n_bins = int(round(duration / dt))
    counts = np.zeros(n_bins, dtype=np.int64)
    for train in trains:
        values = np.asarray(train, dtype=float)
        if values.size == 0:
            continue
        if (not np.isfinite(values).all() or (values < 0).any()
                or (values >= duration).any()):
            raise ValueError("spike times outside [0, duration)")
        indices = np.floor(values / dt).astype(np.int64)
        np.add.at(counts, indices, 1)
    return counts


def per_channel_counts(trains, duration=DURATION, dt=DT):
    rows = []
    for train in trains:
        rows.append(bin_times([train], duration, dt))
    return (np.vstack(rows) if rows
            else np.zeros((0, int(round(duration / dt))), dtype=np.int64))


def _uniform_in_bin(rng, count, bin_index, dt=DT):
    if count <= 0:
        return np.zeros(0)
    low = bin_index * dt
    high = (bin_index + 1) * dt - 1e-12
    return rng.uniform(low, high, int(count))


def _allocate_bins(counts, rng, channels):
    channels = list(channels)
    pieces = [[] for _ in range(N_CHANNELS)]
    probability = np.full(len(channels), 1.0 / len(channels))
    for index in np.flatnonzero(np.asarray(counts, dtype=np.int64)):
        total = int(counts[index])
        if total <= 0:
            continue
        allocation = rng.multinomial(total, probability)
        for channel, number in zip(channels, allocation):
            if number:
                pieces[channel].append(
                    _uniform_in_bin(rng, int(number), int(index)))
    trains = []
    for channel in range(N_CHANNELS):
        if pieces[channel]:
            trains.append(np.sort(np.concatenate(pieces[channel])))
        else:
            trains.append(np.zeros(0))
    return trains


def _trains_from_matrix(matrix, rng):
    """Per-channel bin counts to raw times, one explicit allocation per channel."""
    trains = []
    for channel in range(matrix.shape[0]):
        pieces = []
        for index in np.flatnonzero(matrix[channel]):
            pieces.append(_uniform_in_bin(rng, int(matrix[channel, index]),
                                          int(index)))
        trains.append(np.sort(np.concatenate(pieces)) if pieces
                      else np.zeros(0))
    return trains


def _merge_channel_trains(*groups):
    merged = []
    for channel in range(N_CHANNELS):
        arrays = [group[channel] for group in groups if group[channel].size]
        merged.append(np.sort(np.concatenate(arrays)) if arrays
                      else np.zeros(0))
    return merged


def _background_trains(rng, counts_per_bin, channels=None):
    channel_list = (list(range(N_CHANNELS)) if channels is None
                    else list(channels))
    return _allocate_bins(counts_per_bin, rng, channel_list)


def _single_background_and_packets(rng, n_extra):
    """Mirror the frozen two-control generator, driven by a SeedSequence RNG."""
    trains = []
    packet_times = []
    for channel in range(N_CHANNELS):
        number = int(rng.poisson(0.1 * DURATION))
        train = np.sort(rng.uniform(0.0, DURATION, number))
        if channel == 0:
            starts = np.arange(5.0, DURATION - 5.0, 5.0)
            for start in starts:
                packet_times.append(rng.uniform(start, start + 0.5, n_extra))
        trains.append(train)
    windows = [dict(start_s=float(start), end_s=float(start + 0.5),
                    label="packet_0.5s")
               for start in np.arange(5.0, DURATION - 5.0, 5.0)]
    return trains, packet_times, windows


def _single_channel_packet_case(rng, n_extra):
    trains, packet_times, windows = _single_background_and_packets(rng, n_extra)
    trains = list(trains)
    extra = np.concatenate(packet_times)
    trains[0] = np.sort(np.r_[trains[0], extra])
    return trains, windows


def _packet_case(rng, n_extra, assignment_rng, n_channels=12):
    trains, packet_times, windows = _single_background_and_packets(rng, n_extra)
    if assignment_rng is None:
        return trains, windows
    spread = [[np.asarray(train, dtype=float)] for train in trains]
    recruited = list(range(n_channels))
    probability = np.full(n_channels, 1.0 / n_channels)
    for times in packet_times:
        allocation = assignment_rng.multinomial(len(times), probability)
        offset = 0
        for channel, number in zip(recruited, allocation):
            if number:
                spread[channel].append(
                    np.asarray(times[offset:offset + number], dtype=float))
            offset += number
    merged = []
    for channel in range(N_CHANNELS):
        parts = [item for item in spread[channel] if item.size]
        merged.append(np.sort(np.concatenate(parts)) if parts
                      else np.zeros(0))
    return merged, windows


def _irregular_starts(rng):
    starts = [12.0]
    while True:
        nxt = starts[-1] + float(rng.uniform(3.0, 9.0))
        if nxt + 0.5 > 108.0:
            break
        starts.append(nxt)
    return starts


def generate_case(family_key, replicate):
    family = FAMILY_BY_KEY[family_key]
    family_id = family["id"]
    rng = generator(family_id, replicate)
    truth = []
    meta = {}

    if family_key == "tonic_poisson":
        matrix = rng.poisson(np.full((N_CHANNELS, N_BINS), 0.3))
        trains = _trains_from_matrix(matrix, rng)
        meta.update(hz_per_channel=3.0, mean_counts_per_bin=18.0)
    elif family_key == "independent_bin_overdispersion":
        dispersion, mean = 4.0, 18.0
        probability = dispersion / (dispersion + mean)
        aggregate = rng.negative_binomial(dispersion, probability, N_BINS)
        trains = _allocate_bins(aggregate, rng, list(range(N_CHANNELS)))
        meta.update(mean=mean, dispersion=dispersion,
                    allocation="multinomial over 60 channels, explicit per bin")
    elif family_key == "correlated_cox":
        mean, sigma, tau = 18.0, 0.35, 1.5
        rho = math.exp(-DT / tau)
        innovations = rng.normal(size=N_BINS)
        latent = np.empty(N_BINS, dtype=float)
        latent[0] = innovations[0]
        scale = math.sqrt(max(1.0 - rho * rho, 1e-12))
        for index in range(1, N_BINS):
            latent[index] = rho * latent[index - 1] + scale * innovations[index]
        intensity = mean * np.exp(sigma * latent - 0.5 * sigma * sigma)
        aggregate = rng.poisson(intensity)
        trains = _allocate_bins(aggregate, rng, list(range(N_CHANNELS)))
        meta.update(mean=mean, sigma=sigma, tau_s=tau,
                    interpretation="shared latent intensity; correlated activity")
    elif family_key == "linear_drift":
        intensity = np.linspace(6.0, 18.0, N_BINS)
        aggregate = rng.poisson(intensity)
        trains = _allocate_bins(aggregate, rng, list(range(N_CHANNELS)))
        meta.update(start_mean=6.0, end_mean=18.0)
    elif family_key == "permanent_step":
        intensity = np.full(N_BINS, 6.0)
        intensity[int(round(60.0 / DT)):] = 18.0
        aggregate = rng.poisson(intensity)
        trains = _allocate_bins(aggregate, rng, list(range(N_CHANNELS)))
        meta.update(low_mean=6.0, high_mean=18.0, step_s=60.0)
    elif family_key == "single_strong":
        trains, truth = _single_channel_packet_case(rng, 100)
        meta.update(background_hz=0.1, n_extra=100, width_s=0.5,
                    recruitment="one channel (channel 0)")
    elif family_key == "single_weak":
        trains, truth = _single_channel_packet_case(rng, 6)
        meta.update(background_hz=0.1, n_extra=6, width_s=0.5,
                    recruitment="one channel (channel 0)")
    elif family_key == "multi_strong":
        paired_rng = generator(6, replicate)
        assignment = generator(8, replicate)
        trains, truth = _packet_case(paired_rng, 100, assignment)
        meta.update(background_hz=0.1, n_extra=100, width_s=0.5,
                    recruitment="12 channels, separate RNG stream",
                    paired_family="single_strong",
                    paired_rule="identical aggregate spike times and background")
    elif family_key == "long_plateau":
        base = 0.6
        background = rng.poisson(base, N_BINS)
        background_trains = _background_trains(rng, background)
        extra = np.zeros(N_BINS, dtype=np.int64)
        for start in np.arange(12.0, 108.0 + 1e-9, 12.0):
            a = int(round(start / DT))
            b = int(round((start + 4.0) / DT))
            extra[a:b] += rng.poisson(18.0, b - a)
            truth.append(dict(start_s=float(start), end_s=float(start + 4.0),
                              label="plateau_4s"))
        extra_trains = _allocate_bins(extra, rng, list(range(12)))
        trains = _merge_channel_trains(background_trains, extra_trains)
        meta.update(base_counts_per_bin=base, excess_counts_per_bin=18.0,
                    width_s=4.0, period_s=12.0,
                    recruitment="12 channels for the excess",
                    warning="toy generative plateau, never an A11 burst")
    elif family_key == "close_pairs":
        base = 0.6
        background = rng.poisson(base, N_BINS)
        background_trains = _background_trains(rng, background)
        extra = np.zeros(N_BINS, dtype=np.int64)
        for start in (20.0, 20.8, 40.0, 40.8, 60.0, 60.8, 80.0, 80.8,
                      100.0, 100.8):
            a = int(round(start / DT))
            b = int(round((start + 0.5) / DT))
            extra[a:b] += 100
            truth.append(dict(start_s=float(start), end_s=float(start + 0.5),
                              label="packet_pair_member"))
        extra_trains = _allocate_bins(extra, rng, list(range(12)))
        trains = _merge_channel_trains(background_trains, extra_trains)
        meta.update(base_counts_per_bin=base, n_extra=100, width_s=0.5,
                    gap_s=0.3, recruitment="12 channels",
                    rule="the 0.3 s gap is part of the known two-event rule")
    elif family_key == "irregular_packets":
        base = 0.6
        background = rng.poisson(base, N_BINS)
        background_trains = _background_trains(rng, background)
        extra = np.zeros(N_BINS, dtype=np.int64)
        starts = _irregular_starts(rng)
        for start in starts:
            a = int(round(start / DT))
            b = int(round((start + 0.5) / DT))
            extra[a:b] += 100
            truth.append(dict(start_s=float(start), end_s=float(start + 0.5),
                              label="irregular_packet"))
        extra_trains = _allocate_bins(extra, rng, list(range(12)))
        trains = _merge_channel_trains(background_trains, extra_trains)
        meta.update(base_counts_per_bin=base, n_extra=100, width_s=0.5,
                    gap_uniform_s=[3.0, 9.0], start_s=12.0,
                    latest_complete_end_s=108.0,
                    starts_s=[float(x) for x in starts],
                    recruitment="12 channels")
    elif family_key == "double_peak_episode":
        base = 0.6
        background = rng.poisson(base, N_BINS)
        background_trains = _background_trains(rng, background)
        extra = np.zeros(N_BINS, dtype=np.int64)
        profile_seconds = np.arange(0.0, 1.5, DT) + DT / 2.0
        shape = (np.exp(-0.5 * ((profile_seconds - 0.35) / 0.115) ** 2)
                 + np.exp(-0.5 * ((profile_seconds - 1.15) / 0.115) ** 2))
        shape = shape / shape.sum() * 100.0
        for start in (20.0, 40.0, 60.0, 80.0, 100.0):
            a = int(round(start / DT))
            extra[a:a + shape.size] += rng.poisson(shape)
            truth.append(dict(start_s=float(start), end_s=float(start + 1.5),
                              label="episode_double_peak"))
        extra_trains = _allocate_bins(extra, rng, list(range(12)))
        trains = _merge_channel_trains(background_trains, extra_trains)
        meta.update(base_counts_per_bin=base, width_s=1.5,
                    lobe_centers_s=[0.35, 1.15], lobe_sd_s=0.115,
                    expected_excess_per_episode=100.0,
                    recruitment="12 channels",
                    convention="operational truth is ONE episode per 1.5 s window")
    else:
        raise KeyError(family_key)

    for train in trains:
        if (not np.isfinite(train).all() or (train < 0).any()
                or (train >= DURATION).any()):
            raise ValueError("invalid generated spike time")
        if np.any(np.diff(train) < 0):
            raise ValueError("unsorted generated train")
    counts = bin_times(trains)
    matrix = per_channel_counts(trains)
    total = int(counts.sum())
    if int(matrix.sum()) != total or total != int(sum(t.size for t in trains)):
        raise ValueError("spike conservation failed")
    case = dict(
        id=case_id(family_key, replicate),
        family=family_key,
        family_id=int(family_id),
        group=family["group"],
        title=family["title"],
        note=family["note"],
        replicate=int(replicate),
        seed_entropy=[int(SEED_ROOT), int(family_id), int(replicate)],
        dt_s=DT,
        duration_s=DURATION,
        channels=N_CHANNELS,
        counts=[int(x) for x in counts],
        counts_total=total,
        n_spikes=int(sum(train.size for train in trains)),
        truth=truth,
        truth_hash=canonical_hash(truth),
        trains_hash=trains_hash(trains),
        generator_parameters=meta,
    )
    return case, trains, matrix


def generate_cohort():
    cases = []
    payload = {}
    for family in FAMILIES:
        for replicate in range(REPLICATES_PER_FAMILY):
            case, trains, matrix = generate_case(family["key"], replicate)
            cases.append(case)
            payload[case["id"]] = dict(trains=trains, matrix=matrix, case=case)
    if len(cases) != 192:
        raise AssertionError("expected 192 fresh cases")
    return cases, payload


def assert_paired_case(single, multi):
    if list(single["counts"]) != list(multi["counts"]):
        raise AssertionError("paired aggregate counts differ")
    if single["counts_total"] != multi["counts_total"]:
        raise AssertionError("paired spike totals differ")


def legacy_control_trains(seed, single):
    """Exact raw trains of the frozen two-control generator.

    The RNG order mirrors rumore_core.old_control_counts: one Poisson draw
    followed by one uniform draw per channel, then the optional packets.
    """
    rng = np.random.default_rng(int(seed))
    trains = []
    for channel in range(N_CHANNELS):
        hz = 0.1 if single else 3.0
        number = int(rng.poisson(hz * DURATION))
        train = np.sort(rng.uniform(0.0, DURATION, number))
        if single and channel == 0:
            packets = [rng.uniform(start, start + 0.5, 100)
                       for start in np.arange(5.0, DURATION - 5.0, 5.0)]
            train = np.sort(np.r_[train, np.concatenate(packets)])
        trains.append(train)
    windows = ([dict(start_s=float(start), end_s=float(start + 0.5),
                     label="legacy_packet")
                for start in np.arange(5.0, DURATION - 5.0, 5.0)]
               if single else [])
    return trains, windows


def regions(profile, threshold, dt=DT):
    """One candidate per contiguous run of profile > threshold.

    Representative = scan centre with maximum evidence. Exactly the frozen
    segmentation of outputs/prova_due_tracce_poisson_20261020/esegui_prova.py.
    """
    indices = np.flatnonzero(np.asarray(profile, float) > float(threshold))
    groups = (np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
              if indices.size else [])
    result = []
    for group in groups:
        peak = int(group[np.argmax(profile[group])])
        result.append(dict(
            representative_s=float((peak + 0.5) * dt),
            score=float(profile[peak]),
            first_center_s=float((int(group[0]) + 0.5) * dt),
            last_center_s=float((int(group[-1]) + 0.5) * dt),
            centre_index=peak,
        ))
    return result


def run_new_methods(aggregate_counts, core, thresholds, config):
    """Exact frozen NumPy scans on the aggregate counts only."""
    values = np.asarray(aggregate_counts, dtype=float)[None, :]
    common = dict(widths_s=tuple(config["widths_s"]),
                  dt_s=float(config["dt_s"]),
                  flank_s=float(config["flank_s"]),
                  guard_s=float(config["guard_s"]), profile=True)
    poisson = core.scan_poisson(values, **common)
    variance = core.scan_variance(
        values, hac_bandwidth_s=float(config["variance"]["hac_bandwidth_s"]),
        **common)
    out = {}
    for name, scan, key in (
        ("poisson_baseline", poisson, "poisson_baseline"),
        ("poisson_broad", poisson, "poisson_broad"),
        ("variance_hac", variance, "variance_hac"),
    ):
        cutoff = float(thresholds[key])
        out[name] = dict(
            status="complete",
            max_score=float(scan["best_score"][0]),
            best=scan["best_scores"][0],
            cutoff=cutoff,
            candidates=regions(scan["profile"], cutoff,
                               float(config["dt_s"])),
            profile=[float(x) for x in scan["profile"]],
        )
    return out


def trial_prediction_times(method_row):
    if method_row.get("status") != "complete":
        return None
    return [float(event["representative_s"])
            for event in method_row.get("candidates", [])]


def resume_allowed(saved_identity, current_identity, state):
    """Reuse only a completed case with an exactly identical run identity."""
    return bool(state == "complete" and saved_identity == current_identity)

