"""Typed AI workflows, a small adaptive twin, and energy-aware placement.

All quantities use seconds, joules, watts, MB, Mbps, GHz and Gcycles.
This is an illustrative simulation model, not a hardware-calibrated model.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    name: str
    kind: str
    cycles: float  # Gcycles
    input_mb: float
    deadline_s: float  # Per-task deadline, not workflow deadline
    inputs: tuple[str, ...]
    output: str
    predecessors: tuple[str, ...] = ()


@dataclass(frozen=True)
class Device:
    name: str
    ghz: float
    mbps: float
    static_w: float
    dynamic_coefficient: float  # J / (Gcycle * GHz^2)
    radio_w: float
    capabilities: frozenset[str]


@dataclass(frozen=True)
class Estimate:
    latency_s: float
    compute_j: float
    communication_j: float

    @property
    def energy_j(self) -> float:
        return self.compute_j + self.communication_j


@dataclass(frozen=True)
class Telemetry:
    """A completed monitoring probe; no latent simulator factors are exposed."""
    cycles: float
    compute_s: float
    data_mb: float
    transfer_s: float


def validate_workflow(tasks: list[Task]) -> None:
    """Validate a topologically ordered workflow with exact input type contracts."""
    seen: dict[str, Task] = {}
    for task in tasks:
        if task.name in seen:
            raise ValueError(f"Duplicate task: {task.name}")
        if min(task.cycles, task.input_mb, task.deadline_s) <= 0:
            raise ValueError("Workload, transfer size and deadline must be positive")
        if any(parent not in seen for parent in task.predecessors):
            raise ValueError("Predecessors must precede their consumer")
        if task.predecessors:
            supplied = tuple(seen[parent].output for parent in task.predecessors)
            if supplied != task.inputs:
                raise ValueError(f"Input type mismatch for {task.name}: {supplied}")
        seen[task.name] = task


def estimate(task: Task, device: Device, cpu_scale: float, link_scale: float) -> Estimate:
    if cpu_scale <= 0 or link_scale <= 0:
        raise ValueError("Capacity factors must be positive")
    compute_s = task.cycles / (device.ghz * cpu_scale)
    transfer_s = 8 * task.input_mb / (device.mbps * link_scale)
    compute_j = (
        device.dynamic_coefficient * task.cycles * device.ghz**2
        + device.static_w * compute_s
    )
    return Estimate(compute_s + transfer_s, compute_j, device.radio_w * transfer_s)


class Twin:
    """EWMA calibration from completed probes, used only for future decisions."""

    def __init__(self, devices: list[Device], learning_rate: float = 0.3):
        if not 0 <= learning_rate <= 1:
            raise ValueError("learning_rate must lie in [0, 1]")
        self.learning_rate = learning_rate
        self.factors = {device.name: (1.0, 1.0) for device in devices}

    def predict(self, task: Task, device: Device) -> Estimate:
        return estimate(task, device, *self.factors[device.name])

    def update(self, device: Device, observation: Telemetry) -> None:
        if min(observation.cycles, observation.compute_s,
               observation.data_mb, observation.transfer_s) <= 0:
            raise ValueError("Probe quantities must be positive")
        observed = (
            observation.cycles / observation.compute_s / device.ghz,
            8 * observation.data_mb / observation.transfer_s / device.mbps,
        )
        previous = self.factors[device.name]
        self.factors[device.name] = tuple(
            (1 - self.learning_rate) * old
            + self.learning_rate * min(1.2, max(0.1, new))
            for old, new in zip(previous, observed)
        )


def choose_device(task: Task, devices: list[Device], twin: Twin) -> tuple[Device, Estimate]:
    """Respect capabilities; minimize energy among predicted deadline-feasible sites.

    If no eligible site meets the deadline, choose the lowest predicted latency.
    """
    candidates = [(device, twin.predict(task, device)) for device in devices
                  if task.kind in device.capabilities]
    if not candidates:
        raise ValueError(f"No device supports task kind {task.kind}")
    feasible = [pair for pair in candidates if pair[1].latency_s <= task.deadline_s]
    if feasible:
        return min(feasible, key=lambda pair: (pair[1].energy_j, pair[0].name))
    return min(candidates, key=lambda pair: (pair[1].latency_s, pair[0].name))
