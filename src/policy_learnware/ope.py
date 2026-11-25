"""Offline value estimates for a frozen policy on finite-horizon logged episodes."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _transitions(episodes, horizon, device):
    def tensor(rows):
        return torch.as_tensor(np.concatenate(rows), dtype=torch.float32, device=device)

    def field(name):
        return tensor([getattr(e, name)[:horizon] for e in episodes])

    obs = field("obs")
    actions = field("actions")
    rewards = field("rewards").flatten()
    next_obs = field("next_obs")
    terminal = field("terminated").flatten().bool()
    lengths = [min(len(e.rewards), horizon) for e in episodes]
    time = torch.as_tensor(np.concatenate([np.arange(n) for n in lengths]), device=device)
    valid = tensor([np.ones(n) if e.next_valid is None else e.next_valid[:n]
                    for e, n in zip(episodes, lengths)]).flatten().bool()
    if (~valid & ~terminal & (time + 1 < horizon)).any():
        raise ValueError("an unfinished transition requires its next observation")
    return obs, actions, rewards, next_obs, terminal, time, valid


def _scale(values):
    std = values.std(dim=0, unbiased=False)
    return torch.where(std > 1e-5, std, torch.ones_like(std))


def _network(inputs, outputs, seed, device):
    # Initialize on CPU without resetting the caller's random stream.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        net = nn.Sequential(nn.Linear(inputs, 64), nn.SiLU(), nn.Linear(64, 64),
                            nn.SiLU(), nn.Linear(64, outputs))
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net.to(device)


def _actions(policy, obs, rng):
    batch = obs.detach().cpu().numpy()
    actions = policy.sample(batch, rng) if hasattr(policy, "sample") else policy(batch)
    actions = np.asarray(actions, dtype=np.float32)
    return torch.as_tensor(actions, device=obs.device).reshape(len(obs), -1)


def fit_fqe_critic(episodes, policy, horizon, gamma, *, steps=4000, seed=0, device="cpu"):
    """Fit time-conditioned Q using the candidate's actions and logged rewards."""
    obs, actions, rewards, next_obs, terminal, time, _ = _transitions(episodes, horizon, device)
    inputs = torch.cat((obs, actions), dim=1)
    center, scale = inputs.mean(0), _scale(inputs)
    inputs = (inputs - center) / scale
    continuing = ~terminal & (time + 1 < horizon)

    # A constant per-step reward is a convenient finite-horizon Q initialization.
    mass = np.r_[0., np.cumsum(gamma ** np.arange(horizon))]
    baseline = rewards.mean() * torch.as_tensor(mass, dtype=obs.dtype, device=device)
    reward_scale = rewards.square().mean().sqrt().clamp_min(1e-5)
    net = _network(inputs.shape[1] + 1, 1, seed, device)
    target_net = deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)

    # Use a separate stream so action noise is independent of the minibatch draw.
    action_rng = np.random.default_rng([seed, 1])

    def q(model, x, t):
        features = torch.cat([x, (t / horizon).unsqueeze(1)], dim=1)
        return baseline[horizon - t] + reward_scale * model(features).flatten()

    for step in range(steps):
        i = torch.as_tensor(rng.integers(len(obs), size=min(128, len(obs))), device=device)
        with torch.no_grad():
            target = rewards[i].clone()
            mask = continuing[i]
            if mask.any():
                nxt = next_obs[i[mask]]
                x = (torch.cat((nxt, _actions(policy, nxt, action_rng)), dim=1) - center) / scale
                target[mask] += gamma * q(target_net, x, time[i[mask]] + 1)
        loss = ((q(net, inputs[i], time[i]) - target) / reward_scale).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 10 == 0:
            target_net.load_state_dict(net.state_dict())

    return FittedQ(net.eval(), center, scale, baseline, reward_scale)


@dataclass
class FittedQ:
    net: nn.Module
    center: torch.Tensor
    scale: torch.Tensor
    baseline: torch.Tensor
    reward_scale: torch.Tensor

    @torch.no_grad()
    def __call__(self, states, actions, times):
        device, dtype = self.center.device, self.center.dtype
        states = torch.as_tensor(states, dtype=dtype, device=device)
        actions = torch.as_tensor(actions, dtype=dtype, device=device).reshape(len(states), -1)
        times = torch.as_tensor(times, dtype=torch.long, device=device)
        horizon = len(self.baseline) - 1
        inputs = (torch.cat((states, actions), dim=1) - self.center) / self.scale
        features = torch.cat((inputs, (times / horizon).unsqueeze(1)), dim=1)
        values = self.baseline[horizon - times] + self.reward_scale * self.net(features).flatten()
        return values.cpu().numpy()

    def checkpoint(self):
        return dict(weights=self.net.state_dict(), center=self.center, scale=self.scale,
                    baseline=self.baseline, reward_scale=self.reward_scale)


def load_fitted_q(path, settings, candidate, device):
    from inspect import signature
    options = {"weights_only": True} if "weights_only" in signature(torch.load).parameters else {}
    ckpt = torch.load(path, map_location=device, **options)
    if ckpt["settings"] != settings or ckpt["candidate"] != candidate:
        raise ValueError(f"pretrained FQE disagrees with catalog or policy: {path}")
    net = _network(len(ckpt["center"]) + 1, 1, 0, device)
    net.load_state_dict(ckpt["weights"])
    return FittedQ(net.eval(), ckpt["center"], ckpt["scale"], ckpt["baseline"], ckpt["reward_scale"])


def expected_q(predict, states, times, policy, rng, draws=8):
    """Integrate over stochastic candidate actions, using one call for deterministic actors."""
    if not hasattr(policy, "sample"):
        return predict(states, policy(states), times)
    samples = np.repeat(states, draws, axis=0)
    actions = policy.sample(samples, rng)
    values = predict(samples, actions, np.repeat(times, draws))
    return values.reshape(len(states), draws).mean(axis=1)


def fit_fqe(episodes, policy, horizon, gamma, *, steps=4000, seed=0, device="cpu"):
    predict = fit_fqe_critic(episodes, policy, horizon, gamma, steps=steps, seed=seed, device=device)
    initial = np.asarray([e.obs[0] for e in episodes], dtype=np.float32)
    values = expected_q(predict, initial, np.zeros(len(initial), int), policy, np.random.default_rng([seed, 2]))
    return float(values.mean())


@dataclass
class ApproximateModel:
    net: nn.Module
    center: torch.Tensor
    scale: torch.Tensor
    output_center: torch.Tensor
    output_scale: torch.Tensor
    has_terminal: bool

    @torch.no_grad()
    def value(self, policy, initial_states, horizon, gamma, *, seed=0, diagnostics=None, reward_bounds=None):
        """Roll out mean learned dynamics, weighting future rewards by survival."""
        state = torch.as_tensor(initial_states, dtype=self.center.dtype, device=self.center.device)
        rng = np.random.default_rng(seed)
        weight = torch.ones(len(state), device=state.device)
        total = torch.zeros_like(weight)
        size = state.shape[1]
        if diagnostics is not None:
            first = torch.full((2,), horizon + 1, device=state.device)
        for t in range(horizon):
            x = torch.cat((state, _actions(policy, state, rng)), dim=1)
            pred = self.net((x - self.center) / self.scale)
            output = pred[:, :size + 1] * self.output_scale + self.output_center
            total += weight * output[:, size]
            weight = gamma * weight
            if self.has_terminal:
                weight *= torch.sigmoid(-pred[:, -1])
            state = state + output[:, :size]
            if diagnostics is not None:
                reward = output[:, size]
                bad = ~(torch.isfinite(reward) & torch.isfinite(state).all(-1) & torch.isfinite(total))
                oob = torch.zeros_like(bad)
                if reward_bounds is not None:
                    lo, hi = reward_bounds
                    oob = torch.isfinite(reward) & ((reward < lo) | (reward > hi))
                flags = torch.stack((bad.any(), oob.any()))
                first = torch.where(flags & (first > t + 1), t + 1, first)
        if diagnostics is not None:
            for key, step in zip(("first_nonfinite_step", "first_reward_oob_step"), first.tolist()):
                diagnostics[key] = step if step <= horizon else None
        return total.mean().item()


def fit_am(episodes, horizon, *, steps=4000, seed=0, device="cpu"):
    """Fit one model of mean next-state deltas, rewards, and natural termination."""
    obs, actions, rewards, nxt, terminal, _, valid = _transitions(episodes, horizon, device)
    inputs = torch.cat((obs, actions), dim=1)
    center, scale = inputs.mean(0), _scale(inputs)
    inputs = (inputs - center) / scale
    delta = nxt - obs
    # A terminal transition without its successor still supplies a reward label.
    if valid.any():
        delta_center, delta_scale = delta[valid].mean(0), _scale(delta[valid])
    else:
        delta_center = torch.zeros_like(obs[0])
        delta_scale = torch.ones_like(obs[0])
    output_center = torch.cat((delta_center, rewards.mean().view(1)))
    output_scale = torch.cat((delta_scale, _scale(rewards).view(1)))
    y = (torch.cat((delta, rewards.unsqueeze(1)), dim=1) - output_center) / output_scale
    has_terminal = bool(terminal.any())
    net = _network(inputs.shape[1], y.shape[1] + int(has_terminal), seed, device)
    if has_terminal:
        with torch.no_grad():
            net[-1].bias[-1] = torch.logit(terminal.float().mean().clamp(1e-4, 1 - 1e-4))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)

    for _ in range(steps):
        i = torch.as_tensor(rng.integers(len(obs), size=min(128, len(obs))), device=device)
        pred = net(inputs[i])
        size = obs.shape[1]
        loss = F.mse_loss(pred[:, size], y[i, size])
        mask = valid[i]
        if mask.any():
            loss = loss + F.mse_loss(pred[mask, :size], y[i[mask], :size])
        if has_terminal:
            loss = loss + F.binary_cross_entropy_with_logits(pred[:, -1], terminal[i].float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return ApproximateModel(net.eval(), center, scale, output_center, output_scale, has_terminal)
