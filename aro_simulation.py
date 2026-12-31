"""Packet and service accounting for one immutable exogenous trace and policy."""
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from .config import attempt_energy
from .policies import Pending, View, choose, screen, priority_terms, update_class, next_thresholds
from .traffic import Arrival
from .aro import plan, reliability_table, AROConfig


@dataclass(frozen=True, slots=True)
class Outcome:
    arrival: Arrival
    terminal_slot: int
    status: str
    attempts: int
    final_class: int
    energy_mj: float


@dataclass(slots=True)
class Trial:
    summary: dict
    by_class: list
    packets: list
    actions: list


def simulate(cfg, trace, policy, keep_packets=False, keep_actions=False, aro_params=None):
    network, p_cfg, radio = cfg["network"], cfg["prototype"], cfg["radio"]
    modality_count, channels = network["nodes_per_wban"], network["channels"]
    node_count, slot_ms = trace.density * modality_count, network["slot_ms"]
    arrival_slots = network["arrival_slots"]
    sensors = cfg["sensors"]
    base_class = np.tile([s["base_class"] for s in sensors], trace.density)
    relevance = np.tile([s["relevance"] for s in sensors], trace.density)
    energy_cost = np.tile([attempt_energy(cfg, sensor["payload_bytes"]) for sensor in sensors], trace.density)
    remaining = np.full(node_count, radio["initial_energy_mj"])
    last_update = np.zeros(node_count, dtype=np.intp)
    routine_nodes = base_class >= 4
    if not routine_nodes.any():
        raise ValueError("The workload must include routine sensor nodes.")
    required = cfg["classes"]["retransmissions"]
    queues, outcomes, actions = {}, [], []
    debt, gaps, eligible_slots, routine_airtime = {}, {}, Counter(), Counter()
    counts = Counter()
    rr_cursor = stable = 0
    fallback_active = False
    threshold = np.asarray(p_cfg["thresholds_c2_c3_c4"], dtype=float)
    weighted_aoi_sum = routine_aoi_sum = 0.0
    max_gap = goodput_bytes = 0
    reliability = reliability_table(cfg) if aro_params is not None else None

    def finish(packet, t, status):
        outcomes.append(Outcome(packet.arrival, t, status, packet.attempts, packet.current_class,
                                packet.attempts * float(energy_cost[packet.arrival.node])))

    for t, incoming in enumerate(trace.arrivals):
        for node in tuple(queues):
            queue = queues[node]
            for _ in range(len(queue)):
                pending = queue.popleft()
                if t > pending.last_tx_slot:
                    finish(pending, t, "deadline_expired")
                else:
                    queue.append(pending)
            if not queue:
                del queues[node]
                debt.pop(node, None)
        for a in incoming:
            p = Pending(a, t + a.deadline_ms // slot_ms - 1, a.traffic_class)
            queue = queues.setdefault(a.node, deque())
            if len(queue) >= network["buffer_packets"]:
                evict = next((i for i, q in enumerate(queue) if q.arrival.traffic_class != 1), None)
                if a.traffic_class == 1 and evict is not None:
                    displaced = queue[evict]
                    del queue[evict]
                    finish(displaced, t, "buffer_evicted")
                else:
                    finish(p, t, "buffer_overflow")
                    continue
            if a.traffic_class == 1:
                insertion = next((i for i, q in enumerate(queue) if q.arrival.traffic_class != 1),
                                 len(queue))
                queue.insert(insertion, p)
            else:
                queue.append(p)
        if t >= arrival_slots and not queues:
            break

        views, score_sample = [], []
        for node, queue in sorted(queues.items()):
            if remaining[node] + 1e-12 < energy_cost[node]:
                continue
            head = queue[0]
            body = node // modality_count
            trusted = bool(trace.quality[t, node] >= p_cfg["trust_min"])
            terms = priority_terms(
                p_cfg, policy, float(trace.risk[t, body]),
                min(1.0, (t + 1 - head.arrival.slot) * slot_ms / head.arrival.deadline_ms),
                float(relevance[node]), len(queue) / network["buffer_packets"],
                min(1.0, (t + 1 - last_update[node]) / p_cfg["freshness_slots"]),
                debt.get(node, 0.0) / p_cfg["fairness_cap"],
            )
            score = sum(terms)
            view = View(head, body, int(base_class[node]), trusted, terms, score)
            views.append(view)
            if not view.verified:
                score_sample.append(score)
        if policy.recategorize:
            if t % p_cfg["threshold_update_slots"] == 0:
                threshold = next_thresholds(threshold, score_sample, p_cfg)
            for view in views:
                change = update_class(view.pending, view.score, view.trusted, t, view.base_class,
                                      threshold, p_cfg)
                counts["promotions"] += int(change < 0)
                counts["demotions"] += int(change > 0)

        active = bool(queues)
        counts["active_slots"] += int(active)
        counts["no_physical_action_slots"] += int(active and not views)
        if any(q[0].arrival.traffic_class == 1 for q in queues.values()):
            counts["c1_waiting_no_physical_action_slots"] += int(not any(v.verified for v in views))
        fallback_reasons = []
        if policy.fallback:
            active_bodies = sorted({view.wban for view in views})
            if (aro_params is None or aro_params.uncertainty_aware) and active_bodies and float(trace.uncertainty[t, active_bodies].mean()) > policy.uncertainty_cutoff:
                fallback_reasons.append("uncertainty")
            if not trace.heartbeat[t]:
                fallback_reasons.append("heartbeat")
            if trace.drift[t]:
                fallback_reasons.append("drift")
            if fallback_reasons:
                fallback_active, stable = True, 0
            elif fallback_active:
                stable += 1
                fallback_active = stable < p_cfg["stable_slots"]
                if fallback_active:
                    fallback_reasons.append("recovery_window")
        counts["fallback_slots"] += int(fallback_active and active)
        rule = "fallback" if fallback_active else policy.rule
        choices = [v for v in views if v.verified or v.trusted] if fallback_active else views
        counts["trust_filtered_idle_slots"] += int(bool(views) and not choices)
        non_emergency = {v.node for v in views if not v.verified}
        for node in non_emergency:
            eligible_slots[node] += 1

        free = list(range(channels))
        used_bodies, routine_used = set(), set()
        radio_infeasible = False
        if aro_params is not None:
            decision=plan(choices,trace,t,cfg,aro_params,reliability,remaining,energy_cost,fallback_active,channels,(eligible_slots,routine_airtime))
            counts["aro_reserved_channels"]+=decision.reserve
            counts["aro_ready_c1_bodies"]+=decision.eligible_ready_c1
            counts["aro_forced_c1_bodies"]+=decision.forced_c1
            counts["aro_deferred_c1_heads"]+=decision.deferred_c1
            counts["aro_deferred_routine_heads"]+=decision.deferred_routine
            counts["aro_planned_slots"]+=int(bool(views))
            counts["aro_idle_capacity"]+=channels-len(decision.actions) if views else 0
            counts["aro_c1_scheduled"]+=sum(x[0].verified for x in decision.actions)
            # The batch is calculated from a single immutable pre-attempt state.
            schedule=[(v,c,unsafe,urgent) for v,c,p,unsafe,urgent in decision.actions]
        else:
            schedule=None
        for index in range(channels) if schedule is None else range(len(schedule)):
            if schedule is None:
                eligible = [v for v in choices if v.wban not in used_bodies]
                proposal = choose(eligible, free, trace, t, policy, p_cfg, rr_cursor, node_count, rule)
                if proposal is None:
                    break
                counts["proposals"] += 1
                executed, reason, relaxed = screen(proposal, eligible, free, trace, t, policy, p_cfg,
                                                   rr_cursor, node_count, rule, index)
                view, channel = executed
                if (proposal[0].node, proposal[1]) != (view.node, channel):
                    counts["shield_interventions"] += 1
            else:
                view,channel,relaxed,urgent=schedule[index]
                proposal=(view,channel)
                counts["proposals"]+=1
                reason="aro_radio_relaxation" if relaxed else ("aro_deadline_guard" if urgent else "aro_joint_match")
            counts["radio_limit_relaxations"] += int(relaxed)
            radio_infeasible |= relaxed
            pending, node = view.pending, view.node
            pending.attempts += 1
            counts["attempts"] += 1
            usable = bool(trace.success[t, node, channel])
            remaining[node] -= energy_cost[node]
            counts["transmissions_ok"] += int(usable)
            used_bodies.add(view.wban)
            free.remove(channel)
            rr_cursor = (node + 1) % node_count
            if not view.verified:
                routine_used.add(node)
                routine_airtime[node] += 1
            if usable:
                last_update[node] = max(last_update[node], pending.arrival.slot)
                finish(pending, t + 1, "delivered")
                queues[node].popleft()
                if t < arrival_slots:
                    goodput_bytes += pending.arrival.bytes
            elif pending.attempts > required[pending.arrival.traffic_class - 1]:
                finish(pending, t + 1, "retry_exhausted")
                queues[node].popleft()
            if not queues[node]:
                del queues[node]
            if keep_actions:
                actions.append((
                    t, index, proposal[0].pending.arrival.packet_id, proposal[1],
                    pending.arrival.packet_id, view.wban, node % modality_count, channel,
                    pending.arrival.traffic_class, pending.current_class, pending.last_tx_slot,
                    int(fallback_active), "|".join(fallback_reasons), reason, int(relaxed), int(usable),
                    float(trace.predicted[t, node, channel]), float(trace.interference[t, view.wban, channel]),
                    view.score, *view.terms,
                ))
        counts["radio_infeasible_slots"] += int(radio_infeasible)

        share = min(1.0, channels / max(1, len(non_emergency)))
        if aro_params is not None and aro_params.dynamic_debt:
            # Residual channel capacity after actual verified service, not nominal capacity.
            c1_used=sum(x[0].verified for x in decision.actions)
            share=min(1.,max(0,channels-c1_used)/max(1,len(non_emergency)))
        if policy.fairness_weight > 0:
            for node in debt.keys() - queues.keys():
                del debt[node]
            for node in debt.keys() - non_emergency:
                debt[node] *= p_cfg["fairness_decay"]
            for node in non_emergency & queues.keys():
                debt[node] = min(p_cfg["fairness_cap"],
                                 max(0.0, debt.get(node, 0.0) + share - int(node in routine_used)))
        gaps = {node: gaps.get(node, 0) + 1 for node in non_emergency - routine_used}
        if gaps:
            max_gap = max(max_gap, max(gaps.values()))

        if t < arrival_slots:
            age = (t + 1 - last_update) * slot_ms
            risk_weight = 1.0 + p_cfg["risk_aoi_weight"] * trace.risk[t]
            weighted_aoi_sum += float(np.dot(age.reshape(-1, modality_count).sum(axis=1), risk_weight) /
                                      (modality_count * risk_weight.sum()))
            routine_aoi_sum += float(age[routine_nodes].mean())

    for queue in queues.values():
        for pending in queue:
            finish(pending, len(trace.arrivals), "deadline_expired")

    by_class = summarize_classes(outcomes, slot_ms)
    c1 = by_class[0]
    generated = len(outcomes)
    delivered = sum(row["delivered"] for row in by_class)
    energy = sum(row["energy_mj"] for row in by_class)
    service = np.asarray([routine_airtime[node] / e for node, e in eligible_slots.items()])
    active_slots = counts["active_slots"]
    if generated != sum(len(tick) for tick in trace.arrivals) or delivered != counts["transmissions_ok"]:
        raise RuntimeError("Packet accounting differs from the offered trace or successful transmissions.")
    summary = {
        "generated": generated, "delivered": delivered, "pdr": delivered / generated if generated else None,
        "c1_generated": c1["generated"], "c1_delivered": c1["delivered"],
        "c1_missed": c1["missed"], "c1_miss_rate": c1["miss_rate"],
        "c1_discarded_before_deadline": c1["early_discard"],
        "c1_discard_rate": c1["early_discard"] / c1["generated"] if c1["generated"] else None,
        "c1_delay_ms": c1["mean_delay_ms_delivered"],
        "c1_reference_target_met": (
            int(c1["delivered"] / c1["generated"] >= cfg["classes"]["reference_on_time_c1_fraction"])
            if c1["generated"] else None
        ),
        "missed_total": generated - delivered,
        "energy_mj": energy, "energy_per_delivery_mj": energy / delivered if delivered else None,
        "goodput_kbps": 8 * goodput_bytes / (arrival_slots * slot_ms),
        "routine_aoi_ms": routine_aoi_sum / arrival_slots,
        "risk_weighted_aoi_ms": weighted_aoi_sum / arrival_slots,
        "jain_fairness": float(service.sum() ** 2 / (len(service) * (service @ service))) if service.any() else None,
        "routine_max_no_service_ms": max_gap * slot_ms,
        **{k: counts[k] for k in (
            "active_slots", "attempts", "proposals", "promotions", "demotions", "shield_interventions",
            "radio_limit_relaxations", "radio_infeasible_slots", "fallback_slots",
            "no_physical_action_slots", "c1_waiting_no_physical_action_slots", "trust_filtered_idle_slots",
            "aro_reserved_channels","aro_ready_c1_bodies","aro_forced_c1_bodies","aro_deferred_c1_heads","aro_deferred_routine_heads","aro_planned_slots","aro_idle_capacity","aro_c1_scheduled"
        )},
        "shield_intervention_rate": counts["shield_interventions"] / counts["proposals"] if counts["proposals"] else None,
        "fallback_rate": counts["fallback_slots"] / active_slots if active_slots else None,
        "radio_infeasible_rate": counts["radio_infeasible_slots"] / active_slots if active_slots else None,
    }
    return Trial(summary, by_class, sorted(outcomes, key=lambda r: r.arrival.packet_id) if keep_packets else [], actions)


def summarize_classes(outcomes, slot_ms):
    by_class = []
    for c in range(1, 6):
        own = [r for r in outcomes if r.arrival.traffic_class == c]
        status = Counter(r.status for r in own)
        latency = np.asarray([(r.terminal_slot - r.arrival.slot) * slot_ms for r in own
                              if r.status == "delivered"])
        if any((r.terminal_slot - r.arrival.slot) * slot_ms > r.arrival.deadline_ms
               for r in own if r.status == "delivered"):
            raise RuntimeError("Delivery completed after the permitted deadline.")
        early = sum(
            r.status in ("buffer_evicted", "buffer_overflow", "retry_exhausted")
            and (r.terminal_slot - r.arrival.slot) * slot_ms < r.arrival.deadline_ms
            for r in own
        )
        generated = len(own)
        delivered = status["delivered"]
        by_class.append({
            "traffic_class": c, "generated": generated, "delivered": delivered,
            "missed": generated - delivered, "miss_rate": (generated - delivered) / generated if generated else None,
            "deadline_expired": status["deadline_expired"], "retry_exhausted": status["retry_exhausted"],
            "buffer_overflow": status["buffer_overflow"], "buffer_evicted": status["buffer_evicted"],
            "early_discard": early, "attempts": sum(r.attempts for r in own),
            "energy_mj": sum(r.energy_mj for r in own),
            "mean_delay_ms_delivered": float(latency.mean()) if latency.size else None,
            "p95_delay_ms_delivered": float(np.percentile(latency, 95)) if latency.size else None,
        })
    return by_class
