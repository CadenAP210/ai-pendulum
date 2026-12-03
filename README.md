# AI Pendulum

A reinforcement-learning agent (PPO, written in PyTorch) that learns to balance
a double inverted pendulum on a cart. The simulator is written from scratch,
with no Gym dependency.

## The task

- Two point-mass links (0.3 kg, 0.6 m each) on a 1 kg cart; the cart force is
  limited to ±15 N.
- Time step 0.02 s; episodes last at most 1000 steps (**20 s**).
- Each link starts at a random angle within ±0.3 rad (about 17°) of upright.
- An episode ends when either link passes 90° from upright or the cart leaves
  the ±2.4 m track.
- Reward per step: `0.5·(cos θ1 + cos θ2) − 0.05·x² − 0.001·a²`.

With no control the pendulum falls in about 0.6 s. A classical LQR controller
with the same force limit lasts the full 20 s in about 42% of starts.

### Goals

| Stage | Goal |
|---|---|
| 1 | Average time up over 2 s |
| 2 | Average time up over 5 s |
| 3 | Full 20 s in ≥ 50% of episodes (beats LQR) |
| 4 | Full 20 s in ≥ 90% of episodes |

### Results

Evaluated on 1000 random starts with `pendulum-evaluate` (default 10M-step training run):

| Controller | Mean time up | Full 20 s | Goals met |
|---|---|---|---|
| No control | 0.6 s | 0% | none |
| LQR | 8.9 s | 42.5% | 1, 2 |
| PPO agent | 11.5 s | 56.1% | 1, 2, 3 |

Outcomes are almost all-or-nothing: the agent either holds the pendulum for
the full 20 s or loses it within about 1.5 s. The failures are mostly starts
where the two links lean apart too far to recover with 15 N.

## Install

Requires Python 3.11 or newer.

```bash
git clone https://github.com/CadenAP210/ai-pendulum.git
cd ai-pendulum
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick start

```bash
pendulum-train                       # PPO training, ~5 min on a laptop CPU; writes checkpoints/best.pt
pendulum-evaluate                    # score the agent against the goals
pendulum-evaluate --baseline lqr     # the LQR controller, for comparison
pendulum-evaluate --baseline none    # no control
pendulum-visualize                   # watch the agent balance
pendulum-visualize --save run.gif    # save the episode as a GIF
```

From Python:

```python
from ai_pendulum import ActorCritic, evaluate_batch, model_policy

model, _ = ActorCritic.load("models/best.pt")
result = evaluate_batch(model_policy(model), n_episodes=500)
print(result["mean_time"], result["success_rate"])
```

A trained agent is included at `models/best.pt`. `pendulum-evaluate` and
`pendulum-visualize` use it unless you've trained your own
(`checkpoints/best.pt`), or you pass `--checkpoint`.

`examples/quickstart.py` walks through the environment, the baselines and a
short training run.

## Tests

```bash
pytest
```

The tests compare the simulator with known answers (analytic normal-mode
frequencies, energy and momentum conservation, fourth-order RK4 convergence).
They also check the batched evaluator against a step-by-step reference
implementation, and the PPO pieces (GAE returns, log-probabilities,
checkpoints) against hand-computed values. GitHub Actions runs them on Python
3.11–3.14.

## Project layout

```
src/ai_pendulum/
  physics.py     cart + double pendulum equations of motion, RK4 (single state or batch)
  env.py         CartPendulumEnv (single) and VecCartPendulumEnv (batched, auto-reset)
  agent.py       ActorCritic network and running observation normalizer
  train.py       PPO with GAE and a curriculum on starting angles  (pendulum-train)
  evaluate.py    time-up statistics, goals, LQR baseline           (pendulum-evaluate)
  visualize.py   matplotlib animation / GIF export                 (pendulum-visualize)
models/best.pt   trained agent (10M steps)
tests/           pytest suite
examples/        quickstart.py
```

## License

MIT. See [LICENSE](LICENSE).
