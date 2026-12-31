"""Deterministic exogenous event, traffic, radio and telemetry traces."""
from dataclasses import dataclass
from hashlib import sha256
from math import ceil

import numpy as np
from scipy.special import expit


@dataclass(frozen=True, slots=True)
class Arrival:
    packet_id: int
    slot: int
    node: int
    traffic_class: int
    bytes: int
    deadline_ms: int


@dataclass(frozen=True, slots=True)
class Trace:
    seed: int
    density: int
    scenario: str
    arrivals: tuple
    event: np.ndarray
    position_m: np.ndarray
    risk: np.ndarray
    uncertainty: np.ndarray
    quality: np.ndarray
    heartbeat: np.ndarray
    drift: np.ndarray
    predicted: np.ndarray
    success: np.ndarray
    interference: np.ndarray


def reflect(x, upper):
    return upper - np.abs(np.mod(x, 2 * upper) - upper)


def make_trace(cfg, density, seed, scenario="nominal"):
    network, traffic, radio = cfg["network"], cfg["traffic"], cfg["radio"]
    setting = {} if scenario == "nominal" else cfg["stress"]["scenarios"][scenario]
    ticks = network["arrival_slots"]
    tail = ceil(max(cfg["classes"]["deadline_ms"]) / network["slot_ms"])
    steps, modalities, channels = ticks + tail, network["nodes_per_wban"], network["channels"]
    streams = np.random.SeedSequence([seed, density]).spawn(7)
    events, arrival, observation, mobility, ambient, fading, outcome = (
        np.random.Generator(np.random.PCG64(stream)) for stream in streams
    )

    enter = traffic["event_enter"] * setting.get("enter_multiplier", 1.0)
    leave = traffic["event_exit"] * setting.get("exit_multiplier", 1.0)
    event_draw = events.random((steps, density))
    event_states = np.empty((steps, density), dtype=np.bool_)
    event_states[0] = event_draw[0] < enter / (enter + leave)
    for slot in range(1, steps):
        event_states[slot] = np.where(event_states[slot - 1], event_draw[slot] >= leave,
                                      event_draw[slot] < enter)

    geometry = np.array([radio["ward_width_m"], radio["ward_height_m"]])
    origin = mobility.uniform(size=(density, 2)) * geometry
    step = mobility.normal(0.0, radio["mobility_step_sd_m"], (steps, density, 2))
    step *= setting.get("mobility_multiplier", 1.0)
    position = reflect(origin + np.cumsum(step, axis=0), geometry)
    motion = np.minimum(1.0, np.linalg.norm(step, axis=-1) / 0.12)

    noisiness = setting.get("risk_noise_multiplier", 1.0)
    risk = expit(-2.15 + 3.45 * event_states + traffic["risk_sigma"] * noisiness *
                 observation.standard_normal((steps, density)) + 0.32 * motion)
    quality = np.clip(traffic["base_sensor_quality"] + setting.get("quality_shift", 0.0)
                      - 0.21 * motion[..., None]
                      + observation.normal(0.0, 0.10, (steps, density, modalities)), 0.0, 1.0)
    uncertainty = np.clip(0.10 + 0.76 * (1.0 - quality.mean(axis=-1)) + 0.19 * motion +
                          0.08 * (noisiness - 1.0) + observation.normal(0, 0.045, (steps, density)),
                          0.0, 1.0)
    heartbeat = np.ones(steps, dtype=np.bool_)
    drift = np.zeros(steps, dtype=np.bool_)
    if "heartbeat_outage_fraction" in setting:
        lo, hi = setting["heartbeat_outage_fraction"]
        heartbeat[int(lo * ticks):int(hi * ticks)] = False
    if "drift_fraction" in setting:
        lo, hi = setting["drift_fraction"]
        drift[int(lo * ticks):int(hi * ticks)] = True

    sensors = cfg["sensors"]
    arrivals = [[] for _ in range(steps)]
    base_rate = np.array([sensor["arrival_per_slot"] for sensor in sensors])
    multiplier = np.array([sensor["event_multiplier"] for sensor in sensors])
    verification = np.array([sensor["verify_probability"] for sensor in sensors])
    offered = base_rate * np.where(event_states[:ticks, :, None], multiplier, 1.0)
    offered *= setting.get("load_multiplier", 1.0)
    creates = arrival.random((ticks, density, modalities)) < offered
    verified = arrival.random(creates.shape) < verification
    for packet_id, (slot, body, modality) in enumerate(np.argwhere(creates), 1):
        sensor_id = int(modality)
        c = 1 if event_states[slot, body] and verified[slot, body, modality] else sensors[sensor_id]["base_class"]
        arrivals[slot].append(Arrival(packet_id, int(slot), int(body * modalities + modality), c,
                                      sensors[sensor_id]["payload_bytes"], cfg["classes"]["deadline_ms"][c - 1]))

    pairwise = position[:, :, None, :] - position[:, None, :, :]
    distance_sq = np.sum(pairwise ** 2, axis=-1)
    loss_exponent = radio["path_loss_exponent"]
    coupling = np.maximum(distance_sq, radio["ambient_min_distance_m"] ** 2) ** (-loss_exponent / 2)
    coupling[:, np.arange(density), np.arange(density)] = 0.0
    adjacent_activity = ambient.random((steps, density, channels)) < radio["ambient_activity_probability"]
    density_interference = np.einsum("tij,tjk->tik", coupling, adjacent_activity, optimize=True)
    interference = radio["ambient_scale"] * setting.get("interference_multiplier", 1.0) * density_interference

    innovations = fading.normal(0.0, radio["shadow_sd_db"], (steps, density, modalities))
    shadow = innovations.copy()
    ar = radio["shadow_ar"]
    innovation_gain = np.sqrt(1.0 - ar ** 2)
    for slot in range(1, steps):
        shadow[slot] = ar * shadow[slot - 1] + innovation_gain * innovations[slot]
    payloads = np.array([sensor["payload_bytes"] for sensor in sensors])
    sensor_distance = np.array([sensor["distance_m"] for sensor in sensors])
    snr = (radio["reference_snr_db"] - 10.0 * loss_exponent * np.log10(sensor_distance)
           - radio["length_penalty_db"] * np.log10(payloads / 64.0))
    slow = (snr[None, None, :, None] + shadow[..., None] + setting.get("receive_shift_db", 0.0)
            - 10.0 * np.log10(1.0 + interference[:, :, None, :]))
    slope, knee = radio["decode_slope_db"], radio["decode_midpoint_db"]
    predicted = expit((slow - knee - 2.5) / slope)
    rayleigh_power = fading.exponential(1.0, predicted.shape)
    actual = expit((slow + 10.0 * np.log10(np.maximum(rayleigh_power, 1e-12)) - knee) / slope)
    success = outcome.random(actual.shape) < actual

    return Trace(seed, density, scenario, tuple(tuple(a) for a in arrivals), event_states, position,
                 risk, uncertainty, quality.reshape(steps, -1), heartbeat, drift,
                 predicted.reshape(steps, -1, channels), success.reshape(steps, -1, channels),
                 interference / (1.0 + interference))


def arrival_rows(trace, cfg):
    n = cfg["network"]["nodes_per_wban"]
    for slot, records in enumerate(trace.arrivals):
        for p in records:
            body, modality = divmod(p.node, n)
            yield (trace.scenario, trace.density, trace.seed, p.packet_id, slot, body, modality,
                   cfg["sensors"][modality]["name"], p.traffic_class, p.bytes, p.deadline_ms,
                   int(trace.event[slot, body]), float(trace.risk[slot, body]),
                   float(trace.uncertainty[slot, body]), float(trace.quality[slot, p.node]))


def trace_digest(trace):
    digest = sha256()
    for array in (trace.event, trace.position_m, trace.risk, trace.uncertainty, trace.quality,
                  trace.heartbeat, trace.drift, trace.predicted, trace.success, trace.interference):
        if array.dtype.kind == "f":
            array = array.astype("<f8", copy=False)
        digest.update(array.tobytes(order="C"))
    for tick in trace.arrivals:
        for p in tick:
            digest.update(np.asarray(
                (p.packet_id, p.slot, p.node, p.traffic_class, p.bytes, p.deadline_ms),
                dtype="<i8"
            ).tobytes())
    return digest.hexdigest()
