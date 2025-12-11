"""Pure PyTorch PPO and SAC implementations for continuous control."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_bench.env import ContinuousPendulumEnv


class PPOActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 3, act_dim: int = 1, hidden: int = 64) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.4))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean = torch.tanh(self.actor(obs))
        std = self.log_std.clamp(-2.0, 0.5).exp()
        return torch.distributions.Normal(mean, std)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> tuple[float, float, float]:
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            dist = self.dist(x)
            action = dist.mean if deterministic else dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            value = self.critic(x).squeeze(-1)
        return float(action.item()), float(log_prob.item()), float(value.item())


@dataclass
class PPOConfig:
    total_steps: int = 14400
    rollout_steps: int = 240
    epochs: int = 6
    batch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 1e-3
    entropy_coef: float = 0.005


def train_ppo(env: ContinuousPendulumEnv, cfg: PPOConfig, seed: int = 42) -> PPOActorCritic:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = PPOActorCritic(env.obs_dim, env.act_dim)
    actor_opt = torch.optim.Adam(list(model.actor.parameters()) + [model.log_std], lr=cfg.lr)
    critic_opt = torch.optim.Adam(model.critic.parameters(), lr=cfg.lr * 2.5)

    obs = env.reset()
    steps_done = 0
    while steps_done < cfg.total_steps:
        obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
        for _ in range(cfg.rollout_steps):
            action, logp, val = model.act(obs, deterministic=False)
            next_obs, reward, done, _ = env.step(action)
            obs_buf.append(obs)
            act_buf.append([action])
            logp_buf.append(logp)
            rew_buf.append(reward)
            val_buf.append(val)
            done_buf.append(float(done))
            obs = env.reset() if done else next_obs
            steps_done += 1

        with torch.no_grad():
            next_val = float(model.critic(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).item())

        advantages = np.zeros(len(rew_buf), dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(len(rew_buf))):
            next_non_terminal = 1.0 - done_buf[t]
            next_v = next_val if t == len(rew_buf) - 1 else val_buf[t + 1]
            delta = rew_buf[t] + cfg.gamma * next_v * next_non_terminal - val_buf[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + np.asarray(val_buf, dtype=np.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs_t = torch.as_tensor(np.asarray(obs_buf), dtype=torch.float32)
        act_t = torch.as_tensor(np.asarray(act_buf), dtype=torch.float32)
        old_logp_t = torch.as_tensor(np.asarray(logp_buf), dtype=torch.float32)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32)
        ret_t = torch.as_tensor(returns, dtype=torch.float32)

        n = obs_t.shape[0]
        for _ in range(cfg.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, cfg.batch_size):
                idx = perm[start : start + cfg.batch_size]
                dist = model.dist(obs_t[idx])
                new_logp = dist.log_prob(act_t[idx]).sum(dim=-1)
                ratio = (new_logp - old_logp_t[idx]).exp()
                surr1 = ratio * adv_t[idx]
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t[idx]
                entropy = dist.entropy().sum(dim=-1).mean()
                policy_loss = -torch.min(surr1, surr2).mean() - cfg.entropy_coef * entropy
                actor_opt.zero_grad()
                policy_loss.backward()
                nn.utils.clip_grad_norm_(list(model.actor.parameters()) + [model.log_std], 0.5)
                actor_opt.step()

                value_loss = F.mse_loss(model.critic(obs_t[idx]).squeeze(-1), ret_t[idx])
                critic_opt.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(model.critic.parameters(), 1.0)
                critic_opt.step()

    return model


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int = 3, act_dim: int = 1, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mu = self.mu(h)
        log_std = self.log_std(h).clamp(-4.0, 1.0)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        action = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1.0 - action.pow(2) + 1e-6)
        return action, log_prob.sum(dim=-1, keepdim=True)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> float:
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            if deterministic:
                return float(torch.tanh(self.mu(self.net(x))).item())
            action, _ = self.sample(x)
            return float(action.item())


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int = 3, act_dim: int = 1, hidden: int = 64) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xu = torch.cat([obs, act], dim=-1)
        return self.q1(xu), self.q2(xu)


@dataclass
class SACConfig:
    total_steps: int = 4000
    warmup_steps: int = 300
    buffer_size: int = 20000
    batch_size: int = 64
    update_every: int = 4
    gamma: float = 0.99
    tau: float = 0.02
    alpha: float = 0.1
    lr: float = 3e-3


def train_sac(env: ContinuousPendulumEnv, cfg: SACConfig, seed: int = 42) -> SquashedGaussianActor:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actor = SquashedGaussianActor(env.obs_dim, env.act_dim)
    critic = TwinQCritic(env.obs_dim, env.act_dim)
    target_critic = TwinQCritic(env.obs_dim, env.act_dim)
    target_critic.load_state_dict(critic.state_dict())

    actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.lr)

    obs_buf = np.zeros((cfg.buffer_size, env.obs_dim), dtype=np.float32)
    next_obs_buf = np.zeros((cfg.buffer_size, env.obs_dim), dtype=np.float32)
    act_buf = np.zeros((cfg.buffer_size, env.act_dim), dtype=np.float32)
    rew_buf = np.zeros((cfg.buffer_size, 1), dtype=np.float32)
    done_buf = np.zeros((cfg.buffer_size, 1), dtype=np.float32)
    ptr = 0
    size = 0

    obs = env.reset()
    for step in range(cfg.total_steps):
        if step < cfg.warmup_steps:
            action = float(rng.uniform(-1.0, 1.0))
        else:
            action = actor.act(obs, deterministic=False)
        next_obs, reward, done, _ = env.step(action)

        obs_buf[ptr] = obs
        next_obs_buf[ptr] = next_obs
        act_buf[ptr] = [action]
        rew_buf[ptr] = [reward]
        done_buf[ptr] = [float(done)]
        ptr = (ptr + 1) % cfg.buffer_size
        size = min(size + 1, cfg.buffer_size)
        obs = env.reset() if done else next_obs

        if size >= cfg.batch_size and step >= cfg.warmup_steps and (step % cfg.update_every == 0):
            idx = rng.integers(0, size, size=cfg.batch_size)
            b_obs = torch.as_tensor(obs_buf[idx])
            b_next = torch.as_tensor(next_obs_buf[idx])
            b_act = torch.as_tensor(act_buf[idx])
            b_rew = torch.as_tensor(rew_buf[idx])
            b_done = torch.as_tensor(done_buf[idx])

            with torch.no_grad():
                next_act, next_logp = actor.sample(b_next)
                tq1, tq2 = target_critic(b_next, next_act)
                target_q = b_rew + cfg.gamma * (1.0 - b_done) * (torch.min(tq1, tq2) - cfg.alpha * next_logp)

            q1, q2 = critic(b_obs, b_act)
            critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            critic_opt.zero_grad()
            critic_loss.backward()
            critic_opt.step()

            pi_act, pi_logp = actor.sample(b_obs)
            pq1, pq2 = critic(b_obs, pi_act)
            actor_loss = (cfg.alpha * pi_logp - torch.min(pq1, pq2)).mean()
            actor_opt.zero_grad()
            actor_loss.backward()
            actor_opt.step()

            with torch.no_grad():
                for p, tp in zip(critic.parameters(), target_critic.parameters()):
                    tp.data.mul_(1.0 - cfg.tau).add_(cfg.tau * p.data)

    return actor
