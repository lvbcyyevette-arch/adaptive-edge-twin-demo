"""A small pymdp POMDP policy, separate from EWMA calibration + greedy placement.

Pinned to inferactively-pymdp 0.0.7.1 (NumPy Agent API). A joint health factor
keeps posterior correlations; a controlled location factor represents placement.
All evidence is consumed at round end, never before the decisions it evaluates.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np
from pymdp import utils
from pymdp.agent import Agent

from model import Device, Estimate, Task, Telemetry, estimate


def objects(*arrays: np.ndarray) -> np.ndarray:
    result = utils.obj_array(len(arrays))
    for index, array in enumerate(arrays):
        result[index] = array
    return result


@dataclass(frozen=True)
class PolicyConfig:
    deadline_penalty: float = 8.0
    energy_weight: float = 0.4
    policy_precision: float = 4.0
    use_information_gain: bool = True
    change_probability: float = 0.02
    cue_accuracy: float = 0.95

    def __post_init__(self):
        if min(self.deadline_penalty, self.energy_weight) < 0:
            raise ValueError("Preference costs must be nonnegative")
        if self.policy_precision <= 0 or not 0 <= self.change_probability <= 1:
            raise ValueError("Invalid precision or transition probability")
        if not 0.5 < self.cue_accuracy < 1:
            raise ValueError("cue_accuracy must be between 0.5 and 1")


class ActiveInferencePolicy:
    """One-step policy inference with utility and optional state information gain.

    Each site's hidden state is healthy or degraded, represented by the capacity
    prototypes (1, 1) and (0.4, 0.45). These are assumed model parameters, not
    access to the simulator's current state or failure time. No A/B learning is
    claimed: adaptation here means posterior state and policy inference.
    """

    def __init__(self, devices: list[Device], config: PolicyConfig | None = None):
        if not devices or len({d.name for d in devices}) != len(devices):
            raise ValueError("Provide a nonempty list of uniquely named devices")
        self.devices = devices
        self.config = config or PolicyConfig()
        self.states = np.array(list(product((0, 1), repeat=len(devices))))
        self.size = len(self.states)
        self.belief = np.prod(np.where(self.states == 0, 0.99, 0.01), axis=1)
        self.prototypes = ((1.0, 1.0), (0.4, 0.45))
        different = (self.states[:, None, :] != self.states[None, :, :])
        self.health_transition = np.prod(np.where(
            different, self.config.change_probability,
            1 - self.config.change_probability), axis=2)
        self.cue_models = []
        for index in range(len(devices)):
            likelihood = np.empty((2, self.size))
            for cue in (0, 1):
                likelihood[cue] = np.where(self.states[:, index] == cue,
                    self.config.cue_accuracy, 1 - self.config.cue_accuracy)
            self.cue_models.append(likelihood)
        self._models: dict[Task, tuple] = {}
        self._pending: list[tuple[Task, Device, Estimate]] = []

    def begin_round(self) -> None:
        if self._pending:
            raise RuntimeError("Consume previous round evidence before advancing")
        self.belief = self.health_transition @ self.belief

    def degraded_probabilities(self) -> dict[str, float]:
        return {device.name: float(self.belief @ self.states[:, index])
                for index, device in enumerate(self.devices)}

    def _model(self, task: Task) -> tuple:
        if task in self._models:
            return self._models[task]
        count = len(self.devices)
        predictions = [[estimate(task, device, *self.prototypes[state[index]])
                        for index, device in enumerate(self.devices)]
                       for state in self.states]
        maximum = max(item.energy_j for row in predictions for item in row)
        energy_grid = np.arange(0, np.ceil(maximum / 0.5) * 0.5 + 1.0, 0.5)
        # A joint modality preserves the dependency between energy and lateness.
        outcome_A = np.zeros((2 * len(energy_grid), self.size, count))
        for state in range(self.size):
            for site in range(count):
                value = predictions[state][site]
                energy_p = np.exp(-0.5 * ((energy_grid - value.energy_j) / 0.3)**2)
                energy_p /= energy_p.sum()
                late_p = 1 / (1 + np.exp(np.clip(
                    (task.deadline_s - value.latency_s) / 0.05, -30, 30)))
                late_p = np.clip(late_p, 0.01, 0.99)
                outcome_A[:, state, site] = np.concatenate(
                    ((1 - late_p) * energy_p, late_p * energy_p))
        cue_As = [np.repeat(cue[:, :, None], count, axis=2) for cue in self.cue_models]
        A = objects(outcome_A, *cue_As)
        # Health is constant within a round. The round-boundary transition is
        # applied exactly once in begin_round(), not once per workflow task.
        eligible = [index for index, device in enumerate(self.devices)
                    if task.kind in device.capabilities]
        if not eligible:
            raise ValueError(f"No device supports task kind {task.kind}")
        location_B = np.zeros((count, count, len(eligible)))
        for action, site in enumerate(eligible):
            location_B[site, :, action] = 1
        B = objects(np.eye(self.size)[:, :, None], location_B)
        cost = np.tile(self.config.energy_weight * energy_grid, 2)
        cost[len(energy_grid):] += self.config.deadline_penalty
        C = objects(-cost, *[np.zeros(2) for _ in self.devices])
        policies = [np.array([[0, action]]) for action in range(len(eligible))]
        self._models[task] = (A, B, C, policies, predictions, energy_grid, eligible)
        return self._models[task]

    def choose(self, task: Task) -> tuple[Device, Estimate, dict]:
        A, B, C, policies, predictions, _, eligible = self._model(task)
        prior = objects(self.belief.copy(), np.full(len(self.devices), 1 / len(self.devices)))
        agent = Agent(A=A, B=B, C=C, D=prior, policies=policies,
                      num_controls=[1, len(eligible)],
                      policy_len=1, gamma=self.config.policy_precision,
                      use_states_info_gain=self.config.use_information_gain,
                      use_param_info_gain=False, action_selection="deterministic")
        # The state posterior has already been inferred from completed evidence.
        agent.qs = prior
        q_pi, neg_efe = agent.infer_policies()
        site = eligible[int(agent.sample_action()[1])]
        predicted = Estimate(*[
            float(sum(self.belief[state] * getattr(predictions[state][site], attribute)
                      for state in range(self.size)))
            for attribute in ("latency_s", "compute_j", "communication_j")])
        names = [self.devices[site].name for site in eligible]
        diagnostics = {
            "degraded_probabilities": self.degraded_probabilities(),
            "policy_posterior": dict(zip(names, map(float, q_pi))),
            # pymdp returns negative EFE: larger is preferred. Export both signs.
            "negative_efe": dict(zip(names, map(float, neg_efe))),
            "expected_free_energy": dict(zip(names, map(float, -neg_efe))),
        }
        return self.devices[site], predicted, diagnostics

    def record_outcome(self, task: Task, device: Device, outcome: Estimate) -> None:
        """Queue completed execution evidence without changing current decisions."""
        self._pending.append((task, device, outcome))

    def _infer(self, likelihoods: list[np.ndarray], observations: list[int]) -> None:
        # One joint factor gives exact categorical Bayes inference (no lost
        # cross-device correlations); pymdp performs the state update.
        observer = Agent(A=objects(*likelihoods),
                         B=objects(np.eye(self.size)[:, :, None]),
                         D=objects(self.belief.copy()))
        self.belief = observer.infer_states(observations)[0].copy()

    def end_round(self, probes: dict[str, Telemetry]) -> None:
        likelihoods, observations = [], []
        for task, device, outcome in self._pending:
            A, _, _, _, _, grid, _ = self._model(task)
            site = self.devices.index(device)
            energy_bin = int(np.argmin(abs(grid - outcome.energy_j)))
            late = int(outcome.latency_s > task.deadline_s)
            likelihoods.append(A[0][:, :, site])
            observations.append(late * len(grid) + energy_bin)
        for device, cue_model in zip(self.devices, self.cue_models):
            probe = probes[device.name]
            if min(probe.cycles, probe.compute_s, probe.data_mb, probe.transfer_s) <= 0:
                raise ValueError("Probe quantities must be positive")
            cpu = probe.cycles / probe.compute_s / device.ghz
            link = 8 * probe.data_mb / probe.transfer_s / device.mbps
            likelihoods.append(cue_model)
            observations.append(int(min(cpu, link) < 0.7))
        self._infer(likelihoods, observations)
        self._pending.clear()
