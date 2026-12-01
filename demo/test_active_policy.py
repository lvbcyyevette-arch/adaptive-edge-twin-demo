"""Behavioral checks for the real pymdp backend (dependency is required)."""
import json
import unittest

import numpy as np

from active_policy import ActiveInferencePolicy, PolicyConfig
from demo import run, scenario
from model import Telemetry, estimate


class ActivePolicyTests(unittest.TestCase):
    def setUp(self):
        self.tasks, self.devices = scenario()

    def probes(self):
        result = {}
        for index, device in enumerate(self.devices):
            cpu, link = (0.4, 0.45) if index == 0 else (1.0, 1.0)
            result[device.name] = Telemetry(
                0.1, 0.1 / (device.ghz * cpu), 0.05, 0.4 / (device.mbps * link))
        return result

    def informed_policy(self, config=None):
        policy = ActiveInferencePolicy(self.devices, config)
        policy.begin_round()
        task, device = self.tasks[1], self.devices[0]
        policy.record_outcome(task, device, estimate(task, device, 0.4, 0.45))
        policy.end_round(self.probes())
        policy.begin_round()
        return policy

    def test_observations_update_belief_and_change_placement(self):
        policy = ActiveInferencePolicy(self.devices)
        policy.begin_round()
        task = self.tasks[1]
        before = policy.belief.copy()
        self.assertEqual(policy.choose(task)[0].name, "edge-efficient")
        policy.record_outcome(task, self.devices[0], estimate(task, self.devices[0], 0.4, 0.45))
        np.testing.assert_array_equal(policy.belief, before)
        policy.end_round(self.probes())
        self.assertGreater(policy.degraded_probabilities()["edge-efficient"], 0.95)
        policy.begin_round()
        self.assertEqual(policy.choose(task)[0].name, "edge-stable")

    def test_preferences_really_change_action(self):
        safety = self.informed_policy()
        economy = self.informed_policy(PolicyConfig(deadline_penalty=0))
        self.assertEqual(safety.choose(self.tasks[1])[0].name, "edge-stable")
        self.assertEqual(economy.choose(self.tasks[1])[0].name, "edge-efficient")

    def test_policy_posterior_matches_pymdp_efe_sign_and_normalization(self):
        policy = self.informed_policy()
        _, _, info = policy.choose(self.tasks[1])
        probabilities = np.array(list(info["policy_posterior"].values()))
        scores = np.array(list(info["negative_efe"].values()))
        unnormalized = np.exp(policy.config.policy_precision * (scores - scores.max()))
        np.testing.assert_allclose(probabilities, unnormalized / unnormalized.sum())
        np.testing.assert_allclose(list(info["expected_free_energy"].values()), -scores)
        self.assertAlmostEqual(float(policy.belief.sum()), 1.0)

    def test_information_gain_is_not_a_noop_flag(self):
        with_info = ActiveInferencePolicy(self.devices)
        without_info = ActiveInferencePolicy(self.devices, PolicyConfig(use_information_gain=False))
        a = np.array(list(with_info.choose(self.tasks[1])[2]["negative_efe"].values()))
        b = np.array(list(without_info.choose(self.tasks[1])[2]["negative_efe"].values()))
        self.assertTrue(np.all(a >= b - 1e-8))
        self.assertGreater(float(np.max(a - b)), 0.01)

    def test_capability_constraints_are_hard_constraints(self):
        device, _, info = ActiveInferencePolicy(self.devices).choose(self.tasks[2])
        self.assertEqual(device.name, "local-controller")
        self.assertEqual(info["policy_posterior"], {"local-controller": 1.0})

    def test_transition_and_likelihood_columns_are_probabilities(self):
        policy = ActiveInferencePolicy(self.devices)
        np.testing.assert_allclose(policy.health_transition.sum(axis=0), 1)
        for task in self.tasks:
            A, B, *_ = policy._model(task)
            for matrix in list(A) + list(B):
                self.assertTrue(np.all(matrix >= 0))
                np.testing.assert_allclose(matrix.sum(axis=0), 1)

    def test_current_round_drift_cannot_leak_into_decisions(self):
        early, _ = run(rounds=6, drift_round=3)
        late, _ = run(rounds=6, drift_round=4)
        def select(rows):
            return [row for row in rows if row["round"] == 3 and row["policy"] == "active_inference"]
        for a, b in zip(select(early), select(late)):
            self.assertEqual(a["policy_posterior"], b["policy_posterior"])
            self.assertEqual(a["degraded_probabilities"], b["degraded_probabilities"])
            self.assertEqual(a["device"], b["device"])
        self.assertNotEqual(select(early)[1]["actual_latency_s"], select(late)[1]["actual_latency_s"])

    def test_baseline_results_do_not_change_when_active_is_added(self):
        old, _ = run(rounds=8, drift_round=3, include_active=False)
        new, _ = run(rounds=8, drift_round=3)
        self.assertEqual(old, [row for row in new if row["policy"] != "active_inference"])

    def test_default_experiment_and_diagnostics(self):
        rows, summary = run()
        after = {item["policy"]: item for item in summary if item["phase"] == "after_drift"}
        self.assertEqual(after["active_inference"]["tasks"], 165)
        self.assertLess(after["active_inference"]["deadline_miss_rate"], after["frozen"]["deadline_miss_rate"])
        trace = [row for row in rows if row["policy"] == "active_inference" and row["task"] == "infer"]
        self.assertEqual(next(row["round"] for row in trace if row["device"] == "edge-stable"), 26)
        self.assertGreater(json.loads(trace[26]["degraded_probabilities"])["edge-efficient"], 0.9)


if __name__ == "__main__":
    unittest.main()
