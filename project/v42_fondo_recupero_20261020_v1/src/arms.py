"""Build the frozen baseline and recovery ablations from saved results."""
from __future__ import annotations

import robust_score as rs
import numpy as np
import prior_benchmark_core as prior
import rumore_core
from metrics import METHODS


def _base_row(events, extra=None):
    row = dict(status="complete", events=list(events), n=len(events))
    if extra:
        row.update(extra)
    return row


def _pending(reason):
    return dict(status="pending", reason=reason, events=[], n=0)


def build_arms(diagnostics, robust_scan, recovery, q, external=None):
    """Construct all arms; a missing base never becomes an empty success."""
    external = external or {}
    rows = {}
    if robust_scan is not None:
        scan = rumore_core.scan_poisson(
            np.asarray(robust_scan["counts"])[None, :],
            widths_s=prior.WIDTHS_S, dt_s=.1, flank_s=5., guard_s=.2,
            profile=True)
        proposals = prior.regions(scan["profile"], rs.POISSON_CUTOFF)
        rows["poisson_baseline"] = _base_row([
            dict(peak_s=e["representative_s"],
                 start_s=e["first_center_s"] - .05,
                 end_s=e["last_center_s"] + .05,
                 score=e["score"], time_rule="maximum_evidence_scan_center")
            for e in proposals])
    if diagnostics is None:
        for method in ("v41", "v42", "hybrid_drop80", "official80",
                       "v42_guard", "v42_recover", "v42_guard_recover",
                       "v42_guard_recover_split"):
            rows[method] = _pending(
                "frozen NumPy base not evaluated for this case")
        rows["standalone_recovery"] = _base_row(recovery["groups"])
        for method in ("hybrid_drop80", "official80"):
            if method in external:
                rows[method] = external[method]
            else:
                rows[method] = _pending(
                    "true author/hybrid backend not available locally")
        return rows

    base_v41 = diagnostics["v41"]["events"]
    base_v42 = diagnostics["v42"]["events"]
    rows["v41"] = _base_row(base_v41)
    rows["v42"] = _base_row(base_v42)
    gate = rs.gate_events(base_v42, robust_scan, q)
    rows["v42_guard"] = _base_row(
        gate["accepted"],
        dict(n_untestable=len(gate["untestable"]),
             n_rejected=len(gate["rejected"]),
             rejected=gate["rejected"], untestable=gate["untestable"]))

    recovery_groups = recovery["groups"]
    rows["v42_recover"] = _base_row(
        rs.merge_recovery_and_base(base_v42, recovery_groups),
        dict(recovery_groups=len(recovery_groups)))
    guarded_merge = rs.merge_recovery_and_base(
        gate["accepted"], recovery_groups)
    rows["v42_guard_recover"] = _base_row(
        guarded_merge,
        dict(n_untestable=len(gate["untestable"]),
             n_rejected=len(gate["rejected"]),
             recovery_groups=len(recovery_groups)))
    split_events, split_decisions = rs.recovery_split(
        guarded_merge, recovery_groups, counts=robust_scan["counts"])
    rows["v42_guard_recover_split"] = _base_row(
        split_events,
        dict(n_untestable=len(gate["untestable"]),
             n_rejected=len(gate["rejected"]),
             split_decisions=split_decisions,
             recovery_groups=len(recovery_groups),
             n_splits=len(split_decisions)))
    rows["standalone_recovery"] = _base_row(recovery_groups)

    for method in ("hybrid_drop80", "official80"):
        if method in external:
            rows[method] = external[method]
        else:
            rows[method] = _pending(
                "true author/hybrid backend not available in this run")
    for method in METHODS:
        rows.setdefault(method, _pending("arm not evaluated"))
    return rows

