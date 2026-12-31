"""Common action interface, class dynamics and PRISM-inspired decision rules."""
from dataclasses import dataclass, replace

import numpy as np

from .traffic import Arrival


@dataclass(frozen=True, slots=True)
class Policy:
    name: str
    rule: str
    risk: bool = False
    recategorize: bool = False
    hierarchy: bool = False
    shield: bool = False
    fallback: bool = False
    fairness_weight: float = 0.0
    uncertainty_cutoff: float = 1.0
    reserve_channels: int = 0


@dataclass(slots=True)
class Pending:
    arrival: Arrival
    last_tx_slot: int
    current_class: int
    attempts: int = 0
    proposed_class: int = 0
    since: int = -1
    last_observed: int = -2


@dataclass(slots=True)
class View:
    pending: Pending
    wban: int
    base_class: int
    trusted: bool
    terms: tuple
    score: float

    @property
    def node(self):
        return self.pending.arrival.node

    @property
    def verified(self):
        return self.pending.arrival.traffic_class == 1


TERM_NAMES = ("risk", "deadline_pressure", "relevance", "queue_pressure", "freshness", "fairness_debt")


def policies(cfg):
    p = cfg["prototype"]
    main = Policy("prism", "priority", True, True, True, True, True, p["fairness_weight"],
                  p["uncertainty_cutoff"], p["reserve_channels"])
    baseline = (
        Policy("round_robin", "round_robin"),
        Policy("static", "static"),
        Policy("edf", "edf"),
        Policy("shielded_edf", "edf", shield=True, fallback=True,
               uncertainty_cutoff=p["uncertainty_cutoff"], reserve_channels=p["reserve_channels"]),
    )
    ablation = {label: replace(main, name=label, **changes) for label, changes in (
        ("prism_no_risk", {"risk": False}),
        ("prism_no_recategorization", {"recategorize": False}),
        ("prism_no_fairness", {"fairness_weight": 0.0}),
        ("prism_flat", {"hierarchy": False}),
        ("prism_no_shield", {"shield": False}),
        ("prism_no_fallback", {"fallback": False}),
    )}
    return main, baseline, ablation


def sensitivity_policies(cfg, main):
    for factor, values in cfg["sensitivity"].items():
        for value in values:
            alternative = main
            if value != getattr(main, factor):
                alternate_name = f"prism_{factor}_{value:g}"
                alternative = replace(main, name=alternate_name, **{factor: value})
            yield factor, value, alternative


def priority_terms(score_cfg, policy, risk, pressure, relevance, occupancy, freshness, debt):
    return (score_cfg["risk_weight"] * risk if policy.risk else 0.0,
            score_cfg["deadline_weight"] * pressure, score_cfg["relevance_weight"] * relevance,
            score_cfg["queue_weight"] * occupancy, score_cfg["freshness_weight"] * freshness,
            policy.fairness_weight * debt)


def next_thresholds(previous, scores, cfg):
    if len(scores) < 4:
        return previous
    anchors = np.asarray(cfg["thresholds_c2_c3_c4"])
    quantiles = np.quantile(scores, cfg["threshold_quantiles"])
    target = (1.0 - cfg["threshold_blend"]) * anchors + cfg["threshold_blend"] * quantiles
    return previous + cfg["threshold_smoothing"] * (target - previous)


def update_class(pending, score, trusted, time, base, thresholds, cfg):
    """Return the signed change in class, with temporary promotion gated by trust."""
    current = pending.current_class
    if current == 1:
        return 0
    if not trusted and current < base:
        pending.current_class = base
        pending.last_observed = time
        pending.proposed_class = 0
        return base - current
    margin = cfg["hysteresis_margin"]
    upward = 2 + sum(score < value + margin for value in thresholds)
    downward = 2 + sum(score < value - margin for value in thresholds)
    desired = current
    if trusted and upward < current:
        desired = upward
    elif downward > current:
        desired = downward
    if desired == current:
        pending.proposed_class = 0
    else:
        if desired != pending.proposed_class or pending.last_observed != time - 1:
            pending.proposed_class = desired
            pending.since = time
        if time - pending.since + 1 >= cfg["dwell_slots"]:
            pending.current_class = desired
            pending.proposed_class = 0
    pending.last_observed = time
    return pending.current_class - current


def _rank(v, rule, rr_cursor, n):
    p = v.pending
    if rule == "round_robin":
        return ((v.node - rr_cursor) % n, p.last_tx_slot, p.arrival.packet_id)
    if rule == "static":
        return (v.base_class, p.last_tx_slot, p.arrival.packet_id)
    if rule == "edf":
        return (p.last_tx_slot, p.arrival.packet_id)
    if rule == "fallback":
        return (not v.verified, p.last_tx_slot, p.arrival.packet_id)
    return (p.current_class, -v.score, p.last_tx_slot, p.arrival.packet_id)


def _allowed(trace, t, view, channel, cfg):
    return (trace.predicted[t, view.node, channel] >= cfg["min_predicted_delivery"]
            and trace.interference[t, view.wban, channel] <= cfg["max_interference_index"])


def choose(views, available, trace, t, policy, cfg, rr_cursor, n, rule, safe_only=False):
    """Select a node-head/channel pair. Per-body nomination is optional."""
    candidates = []
    for view in views:
        okay = [c for c in available if not safe_only or _allowed(trace, t, view, c, cfg)]
        if okay:
            best = max(okay, key=lambda c: (trace.predicted[t, view.node, c], -c))
            candidates.append((view, best))
    if not candidates:
        return None
    if rule != "priority":
        return min(candidates, key=lambda pair: _rank(pair[0], rule, rr_cursor, n))
    if policy.hierarchy:
        nominees = {}
        for view, channel in candidates:
            if view.wban not in nominees or _rank(view, rule, rr_cursor, n) < _rank(
                    nominees[view.wban][0], rule, rr_cursor, n):
                nominees[view.wban] = (view, channel)
        candidates = nominees.values()
    return min(candidates, key=lambda pair: (
        pair[0].pending.current_class,
        -pair[0].score - cfg["link_weight"] * trace.predicted[t, pair[0].node, pair[1]],
        pair[0].pending.last_tx_slot, pair[0].pending.arrival.packet_id, pair[1]
    ))


def screen(proposal, views, channels, trace, t, policy, cfg, rr_cursor, n, rule, used):
    """Check emergency reservation and predicted radio limits before an attempt."""
    if not policy.shield or proposal is None:
        return proposal, "accepted", False
    urgent = [
        v for v in views if v.verified and
        (used < policy.reserve_channels or v.pending.last_tx_slot - t < cfg["c1_guard_slots"])
    ]
    p, channel = proposal
    needs_emergency = bool(urgent) and all(p is not v for v in urgent)
    bad_link = not _allowed(trace, t, p, channel, cfg)
    if not needs_emergency and not bad_link:
        return proposal, "accepted", False
    candidates = urgent or views
    new_rule = "fallback" if urgent else rule
    safe = choose(candidates, channels, trace, t, policy, cfg, rr_cursor, n, new_rule, safe_only=True)
    if safe is not None:
        return safe, "emergency_guard" if needs_emergency else "radio_screen", False
    best = choose(candidates, channels, trace, t, policy, cfg, rr_cursor, n, new_rule)
    return best, "radio_limits_infeasible", True
