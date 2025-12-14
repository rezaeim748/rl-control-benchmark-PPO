# Continuous Control RL Benchmark — PPO vs. SAC with Domain Randomization

Pure PyTorch continuous-control reinforcement learning benchmark comparing **PPO** (Proximal Policy Optimization with GAE and clipped surrogate objective) and **SAC** (Soft Actor-Critic with twin Q-critics, reparameterized `tanh`-squashed Gaussian policy, and soft target updates) on a simulated inverted pendulum with **domain randomization** over mass, length, and damping.

## Measured Benchmark Results (12 Evaluation Episodes)

| Policy | Training Steps | Nominal Physics Mean Return | Nominal Final $|\theta|$ (rad) | Perturbed Physics Mean Return | Perturbed Final $|\theta|$ (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Baseline** | — | -373.91 ± 59.06 | 1.4290 | -304.99 ± 71.89 | 1.0291 |
| **PPO (Domain-Randomized)** | 14,400 | **-8.38 ± 4.75** | 0.1757 | **-50.80 ± 96.82** | 0.4229 |
| **SAC (Domain-Randomized)** | 7,200 | **-5.25 ± 3.94** | **0.1162** | **-31.70 ± 68.78** | **0.1761** |

- **Perturbed physics test**: mass $+35\%$ (`1.35 kg`), length $+15\%$ (`1.15 m`), damping `0.12`.
- **Key observation**: Off-policy SAC achieves higher stability and lower terminal angle error than on-policy PPO in half as many environment interactions (`7,200` vs. `14,400` steps).

*Note: Evaluated in a self-contained simulated pendulum environment (`ContinuousPendulumEnv`); simulation results do not constitute physical hardware control deployment.*

## Quickstart
```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
pytest -v
python -m rl_bench.benchmark --steps 14400
```
