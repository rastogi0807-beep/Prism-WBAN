"""Configuration and release paths for the PRISM-WBAN benchmark."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=ROOT / "config.json"):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    network = cfg["network"]
    sensors = cfg["sensors"]
    if len(sensors) != network["nodes_per_wban"]:
        raise ValueError("Sensor count differs from nodes_per_wban.")
    if any(network[k] < 1 for k in ("slot_ms", "arrival_slots", "channels", "buffer_packets")):
        raise ValueError("Positive slot, horizon, channel and buffer values are required.")
    for sensor in sensors:
        if not (2 <= sensor["base_class"] <= 5 and 32 <= sensor["payload_bytes"] <= 256):
            raise ValueError("Invalid sensor class or payload.")
    radio = cfg["radio"]
    max_payload = max(r["payload_bytes"] for r in sensors)
    frame_ms = 8_000 * (max_payload + radio["frame_overhead_bytes"] + radio["ack_bytes"]) / radio["rate_bps"]
    if frame_ms + radio["guard_ms"] > network["slot_ms"]:
        raise ValueError("Largest frame, ACK and guard exceed the slot.")
    return cfg


def attempt_energy(cfg, payload):
    radio = cfg["radio"]
    tx_seconds = (payload + radio["frame_overhead_bytes"]) * 8 / radio["rate_bps"]
    ack_seconds = radio["ack_bytes"] * 8 / radio["rate_bps"]
    return radio["tx_mw"] * tx_seconds + radio["rx_mw"] * ack_seconds + radio["circuit_mj"]
