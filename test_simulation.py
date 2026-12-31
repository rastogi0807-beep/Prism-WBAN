"""Checks against small cases with known packet and safety outcomes."""
import unittest

import numpy as np

from prism_wban.config import load_config, attempt_energy
from prism_wban.policies import Pending, View, policies, priority_terms, screen, update_class
from prism_wban.simulation import simulate
from prism_wban.traffic import Arrival, Trace, make_trace, trace_digest


class SimulatorChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cfg["network"]["arrival_slots"] = 20
        self.prism, self.baselines, _ = policies(self.cfg)

    def fixture(self, packets, success=True, quality=1.0, heartbeat=True):
        n, ticks, channels = 8, 520, 3
        offered = [[] for _ in range(ticks)]
        for packet in packets:
            offered[packet.slot].append(packet)
        return Trace(
            0, 1, "unit_check", tuple(tuple(group) for group in offered),
            np.zeros((ticks, 1), dtype=bool), np.zeros((ticks, 1, 2)), np.zeros((ticks, 1)),
            np.zeros((ticks, 1)), np.full((ticks, n), quality),
            np.full(ticks, heartbeat, dtype=bool), np.zeros(ticks, dtype=bool),
            np.full((ticks, n, channels), 0.95), np.full((ticks, n, channels), success, dtype=bool),
            np.zeros((ticks, 1, channels)),
        )

    def test_one_packet_latency_energy_and_payload(self):
        p = Arrival(1, 0, 0, 1, 192, 125)
        result = simulate(self.cfg, self.fixture([p]), self.prism, keep_packets=True)
        actual = result.packets[0]
        self.assertEqual((actual.status, actual.terminal_slot, actual.attempts), ("delivered", 1, 1))
        self.assertEqual(result.summary["c1_delay_ms"], 10.0)
        self.assertAlmostEqual(actual.energy_mj, attempt_energy(self.cfg, p.bytes), places=14)
        self.assertAlmostEqual(result.summary["goodput_kbps"], p.bytes * 8 / 200)

    def test_retry_exhaustion_counts_failed_c1(self):
        p = Arrival(1, 0, 0, 1, 192, 125)
        result = simulate(self.cfg, self.fixture([p], success=False), self.prism, keep_packets=True)
        self.assertEqual((result.packets[0].status, result.packets[0].attempts), ("retry_exhausted", 3))
        self.assertEqual(result.summary["c1_discarded_before_deadline"], 1)
        self.assertEqual(result.summary["c1_miss_rate"], 1.0)
        self.assertIsNone(result.summary["c1_delay_ms"])

    def test_insufficient_energy_expires_c1_and_is_counted(self):
        self.cfg["radio"]["initial_energy_mj"] = 0
        p = Arrival(1, 0, 0, 1, 192, 125)
        result = simulate(self.cfg, self.fixture([p]), self.prism, keep_packets=True)
        self.assertEqual((result.packets[0].status, result.packets[0].terminal_slot), ("deadline_expired", 12))
        self.assertEqual(result.summary["attempts"], 0)
        self.assertEqual(result.summary["c1_waiting_no_physical_action_slots"], 12)

    def test_verified_overflow_cannot_evict_verified_packet(self):
        self.cfg["network"]["buffer_packets"] = 1
        incoming = [Arrival(1, 0, 0, 1, 192, 125), Arrival(2, 0, 0, 1, 192, 125)]
        result = simulate(self.cfg, self.fixture(incoming), self.prism, keep_packets=True)
        self.assertEqual([p.status for p in result.packets], ["delivered", "buffer_overflow"])

    def test_verified_c1_retained_during_missing_telemetry(self):
        incoming = [Arrival(1, 0, 3, 3, 128, 500), Arrival(2, 0, 0, 1, 192, 125)]
        result = simulate(self.cfg, self.fixture(incoming, quality=0.1, heartbeat=False), self.prism,
                          keep_packets=True, keep_actions=True)
        self.assertEqual(result.packets[1].terminal_slot, 1)
        self.assertEqual(result.packets[1].final_class, 1)
        self.assertGreater(result.summary["fallback_rate"], 0)
        self.assertEqual(result.summary["c1_missed"], 0)

    def test_guard_overrides_routine_proposal(self):
        normal = Arrival(1, 0, 3, 3, 128, 500)
        emergency = Arrival(2, 0, 0, 1, 192, 125)
        trace = self.fixture([normal, emergency])
        routine = View(Pending(normal, 3, 3), 0, 3, True, (0,)*6, 0.0)
        c1 = View(Pending(emergency, 10, 1), 0, 2, False, (0,)*6, 0.0)
        selected, reason, relaxed = screen(
            (routine, 0), [routine, c1], [0, 1, 2], trace, 0,
            self.prism, self.cfg["prototype"], 0, 8, "edf", 0
        )
        self.assertIs(selected[0], c1)
        self.assertEqual((reason, relaxed), ("emergency_guard", False))

    def test_monotone_score_and_verified_class(self):
        parameters = self.cfg["prototype"]
        middle = [0.35] * 6
        original = sum(priority_terms(parameters, self.prism, *middle))
        for column in (0, 1, 5):
            high = middle.copy()
            high[column] += 0.05
            self.assertGreater(sum(priority_terms(parameters, self.prism, *high)), original)
        packet = Arrival(1, 0, 0, 1, 192, 125)
        pending = Pending(packet, 11, 1)
        for t in range(4):
            self.assertEqual(update_class(pending, 0, False, t, 2, [0.55, 0.39, 0.24], parameters), 0)
        self.assertEqual(pending.current_class, 1)

    def test_trace_is_reproducible_with_fixed_seed(self):
        first = trace_digest(make_trace(self.cfg, 2, 4081))
        self.assertEqual(first, trace_digest(make_trace(self.cfg, 2, 4081)))
        self.assertNotEqual(first, trace_digest(make_trace(self.cfg, 2, 4082)))


if __name__ == "__main__":
    unittest.main()
