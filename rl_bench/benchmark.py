"""Benchmark runner comparing Random, PPO, and SAC under nominal and perturbed physics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Callable
import numpy as np

from rl_bench.algorithms import PPOConfig, SACConfig, train_ppo, train_sac
from rl_bench.env import ContinuousPendulumEnv, DomainRandomization, PhysicsParams


def evaluate_policy(
    policy_fn: Callable[[np.ndarray], float],
    params: PhysicsParams,
    episodes: int = 12,
    seed: int = 999,
) -> dict[str, float]:
    env = ContinuousPendulumEnv(params=params, randomization=None, seed=seed)
    returns: list[float] = []
    final_abs_angles: list[float] = []
    for _ in range(episodes):
        obs = env.reset(init_angle_range=0.8)
        ep_ret = 0.0
        done = False
        info = {"theta": 0.0}
        while not done:
            obs, reward, done, info = env.step(policy_fn(obs))
            ep_ret += reward
        returns.append(ep_ret)
        final_abs_angles.append(abs(info["theta"]))
    return {
        "mean_return": round(float(np.mean(returns)), 2),
        "std_return": round(float(np.std(returns)), 2),
        "mean_final_abs_rad": round(float(np.mean(final_abs_angles)), 4),
    }


def run_benchmark(steps: int = 9600, out_path: Path | None = None) -> dict:
    nominal_params = PhysicsParams()
    perturbed_params = PhysicsParams(mass=1.35, length=1.15, damping=0.12)
    rand_cfg = DomainRandomization()

    rng = np.random.default_rng(7)
    random_policy = lambda _obs: float(rng.uniform(-1.0, 1.0))

    t0 = time.perf_counter()
    ppo_env = ContinuousPendulumEnv(params=nominal_params, randomization=rand_cfg, seed=11)
    ppo_model = train_ppo(ppo_env, PPOConfig(total_steps=steps), seed=11)
    ppo_time = round(time.perf_counter() - t0, 2)

    t1 = time.perf_counter()
    sac_env = ContinuousPendulumEnv(params=nominal_params, randomization=rand_cfg, seed=22)
    sac_model = train_sac(sac_env, SACConfig(total_steps=max(2000, steps // 2)), seed=22)
    sac_time = round(time.perf_counter() - t1, 2)

    results = {
        "environment": "ContinuousPendulumEnv (simulated, domain-randomized training)",
        "ppo_train_steps": steps,
        "sac_train_steps": max(2000, steps // 2),
        "train_time_sec": {"ppo": ppo_time, "sac": sac_time},
        "nominal_physics": {
            "random": evaluate_policy(random_policy, nominal_params),
            "ppo": evaluate_policy(lambda o: ppo_model.act(o, deterministic=True)[0], nominal_params),
            "sac": evaluate_policy(lambda o: sac_model.act(o, deterministic=True), nominal_params),
        },
        "perturbed_physics": {
            "random": evaluate_policy(random_policy, perturbed_params),
            "ppo": evaluate_policy(lambda o: ppo_model.act(o, deterministic=True)[0], perturbed_params),
            "sac": evaluate_policy(lambda o: sac_model.act(o, deterministic=True), perturbed_params),
        },
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PPO vs. SAC continuous control benchmark.")
    parser.add_argument("--steps", type=int, default=9600)
    parser.add_argument("--out", type=Path, default=Path("docs/benchmark_results.json"))
    args = parser.parse_args()
    results = run_benchmark(steps=args.steps, out_path=args.out)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
