# Active-inference policy: model and execution

`active_policy.py` adds a genuine call path through pymdp state inference,
policy inference and action selection. It does not rename the original greedy
scheduler: the original `choose_device()` remains a separate baseline.

## Generative model

| Quantity | Implementation |
| --- | --- |
| Hidden health | Each site is healthy/degraded. Three sites give eight joint configurations. |
| Capacity prototypes | Healthy: CPU/link `(1.0, 1.0)`; degraded: `(0.4, 0.45)`. |
| Hidden placement factor | One categorical state per physical device. |
| A: execution observation | Joint categorical outcome `(deadline status, energy bin)`, conditional on health and placement. |
| A: monitoring observations | One binary healthy/degraded cue for every device, independent of placement. |
| B: placement | Each eligible action deterministically sets the placement factor to its device. |
| B: health | Identity within a round. Between rounds, each site independently flips health state with probability 0.02. |
| C: preferences | Execution log-preference `-energy_weight * energy_bin - deadline_penalty * late`; neutral cue preferences. |
| D: initial health | Independent 0.99 healthy / 0.01 degraded probability per device. |
| Policies | One-step placements on capable devices only; uniform policy prior. |

The analytical model supplies nominal energy and latency for each health/site
combination. Energy observations use 0.5 J bin spacing and a Gaussian likelihood
with 0.3 J standard deviation. Deadline likelihood uses a logistic curve around
the task deadline (0.05 s scale), bounded to `[0.01, 0.99]`. Energy bins extend
beyond the largest modeled energy for that task. Actual outcomes are discretized
to the nearest bin and actual deadline status.

A monitoring cue is labeled degraded if the minimum of CPU and link capacity
ratios inferred from a completed probe is below 0.7. Its assumed reliability is
0.95. Probe data themselves remain synthetic, with no additional observation
noise injected; likelihood noise is the agent's modeling assumption.

CPU and link degradation are coupled into a single binary site state. This is
not a model of arbitrary independent CPU/link failures. The degradation magnitude
is represented in the model prototypes, but the controller never receives the
true state, the event round, or the simulator's `physical` dictionary.

## Round ordering

1. `begin_round()` propagates the last posterior through the health transition.
2. For each task, `choose()` builds a task-conditioned model and uses the current
   health posterior as the planning state. The controlled placement transition
   makes every allowed action reachable; unsupported actions are absent.
3. `Agent.infer_policies()` computes `q_pi` and **negative** expected free energy.
   `Agent.sample_action()` selects the deterministic action from the posterior.
4. The simulator executes the selected placement. `record_outcome()` queues its
   result without updating beliefs during the workflow.
5. `end_round()` combines completed execution outcomes and all-device probe cues.
   A health-only pymdp Agent calls `infer_states()` with those observations. Its
   posterior becomes the persistent health belief for the next round.

Health is a single joint categorical factor, retaining cross-device correlations.
The health-only observation update has no control action or additional transition:
all queued observations refer to the same round. The transition is applied once
at the next round boundary. Fresh pymdp Agents are constructed for task-specific
models; the persistent state is the health posterior, not a discarded Agent state.

The prediction exported to CSV is the posterior-weighted analytical latency and
energy over health configurations. It is not the value at the most likely state,
nor the analytical value evaluated at the mean capacity factor.

## Decision objective and diagnostics

For a policy pi, pymdp scores expected log preferences plus expected information
gain about states. With fixed parameters, parameter information gain is disabled.
Its returned `negative_efe` has **higher-is-better** sign. The CSV also exports
`expected_free_energy = -negative_efe`, for which lower is better.

With uniform policy priors:

```text
q_pi = softmax(policy_precision * negative_efe)
```

The default precision is 4.0. The selected action maximizes this posterior;
probabilities are logged even though sampling is deterministic. Absolute EFE
values depend on preference normalization and outcome discretization. Compare
actions for the same task/model, not raw scores across different tasks.

Unlike a hard feasibility filter, the default preference represents a soft tradeoff
between expected energy and deadline risk. `--deadline-penalty 0` removes the
deadline preference and can deliberately favor a lower-energy, late placement.
Capability restrictions remain hard regardless of preferences.

Monitoring cues are included in prospective observations for all devices, so the
information-gain calculation does not pretend that unselected devices are entirely
unobserved. All-site probes already reveal much of the state. Turning information
gain off may leave actions unchanged in this easy scenario; no exploration
advantage is claimed from the default result.

## Experiments

Inside an environment with `requirements.txt` installed:

```bash
python demo.py
python demo.py --no-epistemic --output output_no_epistemic
python demo.py --deadline-penalty 0 --output output_energy_preference
python demo.py --baselines-only --no-plot --output output_baselines
python -m unittest -v
```

The ablations isolate an objective term or preference within this implementation.
The three-way main comparison changes both the state estimator and decision rule,
so it is not an isolated causal test of EFE versus greedy action selection.
No neural-network training, A/B parameter learning, or multi-step policy search
is implemented. This is a compact demonstration of active state/policy inference.

Verified seed-7 ablations (post-drift, all task types):

| Active-policy setting | Deadline miss rate | Mean energy/task |
| --- | ---: | ---: |
| Default | 0.61% | 1.764 J |
| State information gain disabled | 0.61% | 1.764 J |
| Deadline penalty set to zero | 33.33% | 1.458 J |

Disabling information gain changes policy scores but not the selected actions
in this trace. Removing the deadline preference changes actual placement and
produces the expected energy/deadline tradeoff. These checks verify mechanism
behavior, not general performance superiority.

## Dependency and references

This example pins the older NumPy backend `inferactively-pymdp==0.0.7.1` for a
small, inspectable Agent API. It is not a claim to use the latest release. Newer
1.x versions use a different JAX API; migration requires code changes.

- [Pinned package and NumPy Agent usage](https://pypi.org/project/inferactively-pymdp/0.0.7.1/)
- [Official pymdp repository](https://github.com/infer-actively/pymdp)
- [Heins et al. (2022), pymdp: A Python library for active inference in discrete state spaces](https://doi.org/10.21105/joss.04098)
