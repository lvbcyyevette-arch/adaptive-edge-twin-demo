# Adaptive Digital Twin for Typed Edge Workflows

This repository presents a small, standalone demonstration inspired by my research on semantic-aware task scheduling and digital-twin-assisted adaptation in UAV–edge computing systems. It focuses on three components of that research: representing task requirements and dependencies, updating system models from runtime observations, and using those models to guide energy-aware task placement.

The demo considers a typed preprocessing–inference–control workflow running across heterogeneous devices. When an edge device's computation and communication capabilities degrade, adaptive models use simulated evidence to revise their estimates and adjust subsequent placement decisions. Three strategies are compared: a fixed model with greedy placement, an EWMA-calibrated model with greedy placement, and a discrete active-inference policy implemented with pymdp.

To keep the example easy to inspect and reproduce, it uses a minimal analytical energy model. The standalone active-inference policy performs Bayesian state inference and expected-free-energy policy inference; it is a small illustrative POMDP, not a reproduction of the full SPAIF scheduler or its structural self-healing mechanisms.

## Quick start

Python 3.10 or newer (tested with Python 3.13.5). From this directory, create a virtual environment. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
.\.venv\Scripts\python.exe -m unittest -v
```

On macOS/Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.
The dependency is **inferactively-pymdp==0.0.7.1**, imported as `pymdp`.
This intentionally pins the NumPy Agent API; newer 1.x releases use a different
JAX API and are not drop-in replacements. Do not install the unrelated package
named `pymdp` instead.

For a dependency-free baseline run, use `python demo.py --baselines-only --no-plot`.
The original baseline tests can run with `python -m unittest test_demo -v`.
The default experiment uses seed 7, 80 rounds, and a capacity change at round 25.
Use `--seed`, `--rounds`, `--drift-round`, and `--output` to change these settings.
Use `--no-epistemic` to disable state information gain in the active policy.
Use `--deadline-penalty` and `--energy-weight` to change its preference tradeoff.

Generated files:

- `output/trace.csv`: per-task predictions, simulated outcomes and placement.
- `output/summary.json`: run settings and metrics before/after degradation.
- `output/demo.png`: inference energy error, latency and placement over time.
- `output/active_policy.png`: active-policy beliefs, action posterior and EFE.

The CSV adds JSON-valued `degraded_probabilities`, `policy_posterior`,
`negative_efe` and `expected_free_energy` columns for active-inference rows.
These are pre-action diagnostics; baseline rows contain empty objects.
The summary also records the pymdp version and active-policy configuration.

## Read the code in this order

1. `model.py`: typed tasks, compositional energy estimate, twin update and placement.
2. `active_policy.py`: generative model, categorical state inference and EFE policy selection.
3. `demo.py`: the shared scenario, three-strategy experiment and plots.
4. `test_demo.py` and `test_active_policy.py`: model, behavior and causality tests.

See [ACTIVE_INFERENCE.md](ACTIVE_INFERENCE.md) for the A/B/C/D model and inference sequence.

## What the demonstration includes

### Task semantics

```text
sensor_frame -> preprocess -> features -> infer -> prediction -> control -> command
```

Each task specifies its input/output types, predecessors, workload and deadline.
The workflow validator rejects incompatible dependency types. A capability filter
keeps control tasks on the local controller. Execution follows dependency order.
These are explicit symbolic contracts, not learned representations or semantic
communication. Exact string type matching does not establish functional equivalence
of arbitrary task outputs. There is no graph repair in this small demo.

### Adaptive twin

The twin maintains effective CPU and link capacity factors for each device.
Completed synthetic probes expose workload, elapsed computation time, transferred
bytes and elapsed transmission time. These yield observed effective capacity;
an exponentially weighted update calibrates the next round's model.

Within each round:

1. Place and execute the workflow using the previous twin state.
2. Receive completed monitoring probes from all devices.
3. Update the twin for the next round.

The placement function never receives the simulator's hidden capacity factors.
The frozen baseline receives identical probes but has a zero learning rate.
All three policies use identical tasks and exogenous capacity traces. The active
policy consumes both its own execution outcomes and the all-device probes at
round end; the EWMA baseline uses only the probes in its update rule. No policy
receives the hidden capacity factors or the scheduled failure time.

### Active-inference policy

`ActiveInferencePolicy` represents each device as healthy/degraded and maintains
a posterior over all joint health configurations. It predicts joint energy/deadline
observations and health cues. `pymdp.Agent.infer_states()` updates state beliefs;
`infer_policies()` evaluates one-step placement policies using expected log
preferences plus state information gain, and `sample_action()` selects the
deterministic maximum-posterior action. Capabilities restrict the policy set.

The default log-preference score is `-0.4 * energy_j - 8 * missed_deadline`.
This is a **soft risk/energy preference**, unlike the baselines' hard predicted
deadline filter. State information gain is enabled and can be ablated. All-device
monitoring already provides substantial information, so this example does not
establish an exploration benefit. Model parameters A/B/C remain fixed; posterior
state adaptation is not online learning of the likelihood or transition matrices.

### Energy-aware placement

For workload `C` in Gcycles, frequency `f` in GHz, input `D` in MB and link rate
`R` in Mbps, with effective capacity factors `s_cpu` and `s_link`:

```text
t_compute = C / (f * s_cpu)
t_transfer = 8 * D / (R * s_link)
E_compute = k * C * f^2 + P_static * t_compute
E_communication = P_radio * t_transfer
E_total = E_compute + E_communication
```

Here `k` has units J/(Gcycle * GHz^2). Capacity degradation represents reduced
effective service at fixed nominal frequency, not a physical DVFS model.
Among capable sites predicted to meet the task deadline, placement minimizes
estimated energy. If none meet it, placement minimizes predicted latency.

## Default result

After degradation, across all three task types (165 task executions per policy):

| Metric                                   | Frozen + greedy | EWMA + greedy | pymdp active inference |
| ---------------------------------------- | ---------------:| -------------:| ----------------------:|
| Task deadline miss rate                  | 33.33%          | 2.42%         | 0.61%                  |
| Energy prediction MAPE                   | 29.95%          | 2.85%         | 2.50%                  |
| Mean energy per task                     | 1.458 J         | 1.748 J       | 1.764 J                |
| First inference placement on stable edge | Never           | Round 29      | Round 26               |

Both adaptive strategies redirect inference to the stable, more power-hungry edge.
They improve deadline compliance **at higher energy cost**. The active policy has
one post-drift deadline miss; EWMA has four and the fixed model has 55. The first
degraded round cannot be anticipated. Faster response in this scenario does not
establish general superiority: the active policy has a categorical health model,
a different objective and a different observation update rule.

The plot isolates the inference task; the table aggregates all task types.
MAPE is the mean of absolute energy prediction error divided by actual energy.
Each policy's prediction error is evaluated on its own selected actions, so the
metric is an operational diagnostic, not a fixed-placement estimator benchmark.

## Scope and limitations

- All observations and outcomes are synthetic; no hardware validation is claimed.
- The plant and twin share an analytical model family. This illustrates parameter
  adaptation under capacity drift, not robustness to unknown model structure.
- The active policy uses known healthy/degraded capacity prototypes, assumed
  observation noise and a fixed transition hazard. These are modeling assumptions,
  not parameters fitted from hardware measurements. Joint health state enumeration
  grows exponentially with device count and is intended only for this tiny demo.
- Active inference uses one-step policies. There is no learned neural policy,
  long-horizon planning, A/B parameter learning or full SPAIF active-inference model.
- Outcome/probe likelihoods are conditionally factorized. Synthetic observations
  share within-round capacity variation, so the assumed conditional independence
  is approximate and posterior confidence is not empirically calibrated.
- One workflow executes sequentially per round. Deadlines are measured from each
  task's start; there is no end-to-end workflow deadline, contention or queueing.
- Input transfer is modeled as a destination-side effective ingress link. Actual
  predecessor placement and pairwise network routes are not modeled.
- Monitoring probes run on all devices; their cost and contention are excluded
  from workload energy and latency. Probe measurements have small synthetic
  capacity variation but no independent sensor measurement noise.
- Energy excludes cooling, idle periods between tasks, transport-network equipment,
  returned output traffic and carbon intensity. This is not a complete RAN-to-
  datacenter energy model, nor a query API implementation.
- The default trace is an illustrative controlled case, not a multi-seed research
  evaluation or evidence of performance on a real deployment.
