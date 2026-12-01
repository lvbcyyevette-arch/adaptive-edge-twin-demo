import unittest
from dataclasses import replace

from demo import run, scenario
from model import Twin, choose_device, estimate, validate_workflow


class DemoTests(unittest.TestCase):
    def test_semantic_contract_rejects_incompatible_input(self):
        tasks, _ = scenario()
        tasks[1] = replace(tasks[1], inputs=("unrelated_payload",))
        with self.assertRaisesRegex(ValueError, "Input type mismatch"):
            validate_workflow(tasks)

    def test_control_stays_on_capable_device(self):
        tasks, devices = scenario()
        selected, _ = choose_device(tasks[-1], devices, Twin(devices))
        self.assertEqual(selected.name, "local-controller")

    def test_energy_units_against_hand_calculation(self):
        tasks, devices = scenario()
        result = estimate(tasks[1], devices[0], 1, 1)
        self.assertAlmostEqual(result.latency_s, 0.6)
        self.assertAlmostEqual(result.compute_j, 1.96)
        self.assertAlmostEqual(result.communication_j, 0.1)
        self.assertAlmostEqual(result.energy_j, 2.06)

    def test_drift_is_not_visible_until_next_round(self):
        early, _ = run(rounds=6, drift_round=3, include_active=False)
        late, _ = run(rounds=6, drift_round=4, include_active=False)
        a = next(row for row in early if row["round"] == 3 and row["policy"] == "adaptive")
        b = next(row for row in late if row["round"] == 3 and row["policy"] == "adaptive")
        self.assertEqual(a["predicted_energy_j"], b["predicted_energy_j"])
        self.assertNotEqual(a["actual_energy_j"], b["actual_energy_j"])

    def test_calibration_changes_placement_and_reduces_misses(self):
        rows, summary = run(include_active=False)
        after = {item["policy"]: item for item in summary if item["phase"] == "after_drift"}
        self.assertLess(after["adaptive"]["deadline_miss_rate"], after["frozen"]["deadline_miss_rate"])
        self.assertLess(after["adaptive"]["energy_mape_pct"], after["frozen"]["energy_mape_pct"])
        self.assertTrue(any(row["policy"] == "adaptive" and row["task"] == "infer"
                            and row["device"] == "edge-stable" for row in rows))


if __name__ == "__main__":
    unittest.main()
