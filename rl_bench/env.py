"""Self-contained continuous-action inverted pendulum with domain randomization."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class PhysicsParams:
    gravity: float = 9.81
    mass: float = 1.0
    length: float = 1.0
    damping: float = 0.15
    dt: float = 0.05
    max_torque: float = 12.0
    max_speed: float = 8.0


@dataclass(frozen=True)
class DomainRandomization:
    mass_scale: tuple[float, float] = (0.75, 1.35)
    length_scale: tuple[float, float] = (0.85, 1.20)
    damping_scale: tuple[float, float] = (0.5, 2.0)


class ContinuousPendulumEnv:
    """Continuous-control pendulum stabilization task.

    Observation: [cos(theta), sin(theta), theta_dot / max_speed]
    Action: torque in [-1, 1] scaled by max_torque.
    Goal: stabilize upright (theta = 0) with low angular velocity and low torque.
    """

    obs_dim: int = 3
    act_dim: int = 1

    def __init__(
        self,
        params: PhysicsParams | None = None,
        randomization: DomainRandomization | None = None,
        max_steps: int = 80,
        seed: int = 42,
    ) -> None:
        self.base_params = params or PhysicsParams()
        self.params = self.base_params
        self.randomization = randomization
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.theta = 0.0
        self.theta_dot = 0.0
        self.step_count = 0

    def _sample_params(self) -> PhysicsParams:
        if self.randomization is None:
            return self.base_params
        r = self.randomization
        return PhysicsParams(
            gravity=self.base_params.gravity,
            mass=self.base_params.mass * float(self.rng.uniform(*r.mass_scale)),
            length=self.base_params.length * float(self.rng.uniform(*r.length_scale)),
            damping=self.base_params.damping * float(self.rng.uniform(*r.damping_scale)),
            dt=self.base_params.dt,
            max_torque=self.base_params.max_torque,
            max_speed=self.base_params.max_speed,
        )

    def _obs(self) -> np.ndarray:
        return np.array(
            [
                math.cos(self.theta),
                math.sin(self.theta),
                self.theta_dot / self.params.max_speed,
            ],
            dtype=np.float32,
        )

    def reset(self, init_angle_range: float = 0.9) -> np.ndarray:
        self.params = self._sample_params()
        self.theta = float(self.rng.uniform(-init_angle_range, init_angle_range))
        self.theta_dot = float(self.rng.uniform(-0.8, 0.8))
        self.step_count = 0
        return self._obs()

    def step(self, action: float | np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, float]]:
        u_raw = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
        u = float(np.clip(u_raw, -1.0, 1.0)) * self.params.max_torque

        p = self.params
        # Semi-implicit Euler integration of inverted pendulum dynamics
        inertia = p.mass * (p.length ** 2)
        theta_acc = (
            (p.gravity / p.length) * math.sin(self.theta)
            + (u - p.damping * self.theta_dot) / inertia
        )
        self.theta_dot = float(np.clip(self.theta_dot + theta_acc * p.dt, -p.max_speed, p.max_speed))
        self.theta = ((self.theta + self.theta_dot * p.dt + math.pi) % (2.0 * math.pi)) - math.pi

        self.step_count += 1
        cost = (self.theta ** 2) + 0.1 * (self.theta_dot ** 2) + 0.01 * (u ** 2)
        reward = float(-cost)
        done = self.step_count >= self.max_steps
        return self._obs(), reward, done, {"theta": self.theta, "torque": u}
