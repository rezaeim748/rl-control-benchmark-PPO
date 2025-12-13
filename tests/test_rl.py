"""Unit tests for continuous control environment, PPO, and SAC."""

import numpy as np

from rl_bench.benchmark import run_benchmark
from rl_bench.env import ContinuousPendulumEnv, DomainRandomization


def test_env_step_and_domain_randomization():
    env = ContinuousPendulumEnv(randomization=DomainRandomization(), seed=123)
    obs1 = env.reset()
    mass1 = env.params.mass
    assert obs1.shape == (3,)
    next_obs, reward, done, info = env.step(0.5)
    assert next_obs.shape == (3,)
    assert np.isfinite(reward)
    assert not done
    assert "theta" in info

    env.reset()
    assert env.params.mass != mass1


def test_ppo_and_sac_outperform_random_baseline():
    results = run_benchmark(steps=9600, out_path=None)
    rand_ret = results["nominal_physics"]["random"]["mean_return"]
    ppo_ret = results["nominal_physics"]["ppo"]["mean_return"]
    sac_ret = results["nominal_physics"]["sac"]["mean_return"]
    assert ppo_ret > rand_ret
    assert sac_ret > rand_ret
