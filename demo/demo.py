"""Compare frozen, EWMA-greedy and optional pymdp active-inference policies."""
import argparse
import csv
import json
import random
from pathlib import Path

from model import Device, Task, Telemetry, Twin, choose_device, estimate, validate_workflow


def scenario() -> tuple[list[Task], list[Device]]:
    tasks = [
        Task("preprocess", "preprocess", 0.3, 0.15, 0.5,
             ("sensor_frame",), "features"),
        Task("infer", "inference", 2.0, 0.5, 1.0,
             ("features",), "prediction", ("preprocess",)),
        Task("control", "control", 0.1, 0.02, 0.2,
             ("prediction",), "command", ("infer",)),
    ]
    devices = [
        Device("edge-efficient", 4, 40, 2, 0.03, 1,
               frozenset({"preprocess", "inference"})),
        Device("edge-stable", 3, 30, 5, 0.06, 1.5,
               frozenset({"preprocess", "inference"})),
        Device("local-controller", 1, 80, 1, 0.02, 0.5,
               frozenset({"control"})),
    ]
    validate_workflow(tasks)
    return tasks, devices


def summarize(rows: list[dict], drift_round: int) -> list[dict]:
    summaries = []
    for policy in dict.fromkeys(row["policy"] for row in rows):
        for phase in ("before_drift", "after_drift"):
            subset = [row for row in rows if row["policy"] == policy
                      and (row["round"] < drift_round) == (phase == "before_drift")]
            summaries.append({
                "policy": policy,
                "phase": phase,
                "tasks": len(subset),
                "deadline_miss_rate": sum(row["missed_deadline"] for row in subset) / len(subset),
                "mean_energy_j": sum(row["actual_energy_j"] for row in subset) / len(subset),
                "energy_mape_pct": 100 * sum(
                    abs(row["predicted_energy_j"] - row["actual_energy_j"])
                    / row["actual_energy_j"] for row in subset) / len(subset),
            })
    return summaries


def plot(rows: list[dict], drift_round: int, destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    colors = {"frozen": "#b45309", "adaptive": "#0369a1", "active_inference": "#15803d"}
    for policy, color in colors.items():
        subset = [row for row in rows if row["policy"] == policy and row["task"] == "infer"]
        if not subset:
            continue
        x = [row["round"] for row in subset]
        axes[0].plot(x, [100 * abs(row["predicted_energy_j"] - row["actual_energy_j"])
                         / row["actual_energy_j"] for row in subset], label=policy, color=color)
        axes[1].plot(x, [row["actual_latency_s"] for row in subset], label=policy, color=color)
        axes[2].step(x, [int(row["device"] == "edge-stable") for row in subset],
                     where="mid", label=policy, color=color)
    axes[0].set_ylabel("Energy error (%)")
    axes[0].legend()
    axes[1].set_ylabel("Actual latency (s)")
    axes[1].axhline(1.0, color="#64748b", linestyle=":", label="Task deadline")
    axes[1].legend()
    axes[2].set_yticks([0, 1], ["Efficient edge", "Stable edge"])
    axes[2].set_ylabel("Placement")
    axes[2].set_xlabel("Round (one sequential workflow per round)")
    for ax in axes:
        ax.axvline(drift_round, color="#94a3b8", linestyle="--")
        ax.grid(alpha=0.15)
    fig.suptitle("Synthetic inference task: twin calibration and placement\n"
                 "Dashed line: capacity degradation at the efficient edge")
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)

    active_rows = [row for row in rows if row["policy"] == "active_inference" and row["task"] == "infer"]
    if active_rows:
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        x = [row["round"] for row in active_rows]
        names = list(json.loads(active_rows[0]["policy_posterior"]))
        for name, color in zip(names, ("#b45309", "#0369a1")):
            axes[0].plot(x, [json.loads(row["degraded_probabilities"])[name]
                            for row in active_rows], label=name, color=color)
            axes[1].plot(x, [json.loads(row["policy_posterior"])[name]
                            for row in active_rows], label=name, color=color)
            axes[2].plot(x, [json.loads(row["expected_free_energy"])[name]
                            for row in active_rows], label=name, color=color)
        axes[0].set_ylabel("P(degraded) before action")
        axes[1].set_ylabel("Policy posterior")
        axes[2].set_ylabel("Expected free energy\n(lower preferred)")
        axes[2].set_xlabel("Round")
        for ax in axes:
            ax.axvline(drift_round, color="#94a3b8", linestyle="--")
            ax.grid(alpha=0.15)
            ax.legend()
        fig.suptitle("pymdp active inference: beliefs, policies and decision scores")
        fig.tight_layout()
        fig.savefig(destination.with_name("active_policy.png"), dpi=160)
        plt.close(fig)


def run(rounds: int = 80, drift_round: int = 25, seed: int = 7,
        include_active: bool = True, policy_config=None) -> tuple[list[dict], list[dict]]:
    if not 0 < drift_round < rounds:
        raise ValueError("Require 0 < drift_round < rounds")
    tasks, devices = scenario()
    rng = random.Random(seed)
    twins = {"frozen": Twin(devices, 0), "adaptive": Twin(devices)}
    active = None
    if include_active:
        from active_policy import ActiveInferencePolicy
        active = ActiveInferencePolicy(devices, policy_config)
    policy_names = list(twins) + (["active_inference"] if active else [])
    rows = []
    for epoch in range(rounds):
        # Hidden plant state is available to simulation only, never to placement.
        physical = {}
        probes = {}
        for device in devices:
            degraded = device.name == "edge-efficient" and epoch >= drift_round
            cpu = (0.4 if degraded else 1.0) * rng.uniform(0.98, 1.02)
            link = (0.45 if degraded else 1.0) * rng.uniform(0.98, 1.02)
            physical[device.name] = (cpu, link)
            probes[device.name] = Telemetry(
                0.1, 0.1 / (device.ghz * cpu),
                0.05, 8 * 0.05 / (device.mbps * link),
            )
        if active:
            active.begin_round()
        for policy in policy_names:
            twin = twins.get(policy)
            completed = set()
            for task in tasks:
                assert set(task.predecessors) <= completed
                diagnostics = {}
                if policy == "active_inference":
                    device, prediction, diagnostics = active.choose(task)
                else:
                    device, prediction = choose_device(task, devices, twin)
                outcome = estimate(task, device, *physical[device.name])
                if policy == "active_inference":
                    active.record_outcome(task, device, outcome)
                rows.append({
                    "round": epoch, "policy": policy, "task": task.name,
                    "device": device.name,
                    "predicted_latency_s": prediction.latency_s,
                    "actual_latency_s": outcome.latency_s,
                    "predicted_energy_j": prediction.energy_j,
                    "actual_energy_j": outcome.energy_j,
                    "compute_j": outcome.compute_j,
                    "communication_j": outcome.communication_j,
                    "missed_deadline": int(outcome.latency_s > task.deadline_s),
                    "efficient_cpu_factor_before_update": (
                        twin.factors["edge-efficient"][0] if twin else ""),
                    "degraded_probabilities": json.dumps(diagnostics.get("degraded_probabilities", {})),
                    "policy_posterior": json.dumps(diagnostics.get("policy_posterior", {})),
                    "negative_efe": json.dumps(diagnostics.get("negative_efe", {})),
                    "expected_free_energy": json.dumps(diagnostics.get("expected_free_energy", {})),
                })
                completed.add(task.name)
            # Both policies receive the same completed probes AFTER placement.
            # Observations from round t can only affect decisions at t+1.
            if policy == "active_inference":
                active.end_round(probes)
            else:
                for device in devices:
                    twin.update(device, probes[device.name])
    return rows, summarize(rows, drift_round)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--drift-round", type=int, default=25)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--baselines-only", action="store_true", help="Run without pymdp")
    parser.add_argument("--no-epistemic", action="store_true", help="Disable state information gain")
    parser.add_argument("--deadline-penalty", type=float, default=8.0)
    parser.add_argument("--energy-weight", type=float, default=0.4)
    args = parser.parse_args()
    config = None
    if not args.baselines_only:
        from active_policy import PolicyConfig
        config = PolicyConfig(deadline_penalty=args.deadline_penalty,
                              energy_weight=args.energy_weight,
                              use_information_gain=not args.no_epistemic)
    rows, summary = run(args.rounds, args.drift_round, args.seed,
                        include_active=not args.baselines_only, policy_config=config)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "trace.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {"seed": args.seed, "rounds": args.rounds, "drift_round": args.drift_round,
                "data_source": "synthetic simulation", "summary": summary}
    if config:
        from dataclasses import asdict
        from importlib.metadata import version
        metadata["active_policy"] = asdict(config)
        metadata["pymdp_version"] = version("inferactively-pymdp")
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if not args.no_plot:
        plot(rows, args.drift_round, args.output / "demo.png")
    print(json.dumps(summary, indent=2))
    print(f"Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()
