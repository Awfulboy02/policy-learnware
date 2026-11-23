"""Neural occupancy-ratio OPE for continuous state/action trajectories.

DualDICE uses the reward-free quadratic saddle objective (Nachum et al., 2019).
BestDICE uses dual regularization, reward, nonnegative ratios and a unit-mass
multiplier (Yang et al., 2020, Eq. 9). The finite_* variants use the finite
flow with initial coefficient 1/H and a zero boundary after decision H.
"""
import math

import numpy as np
import torch
from torch.nn import functional as F

from .ope import _network, _scale


def estimate_dice(episodes, policy, *, method, horizon, gamma, steps, seed, device,
                  validation_episodes=None):
    finite = method in ("finite_dualdice", "finite_bestdice")
    best = method in ("bestdice", "finite_bestdice")
    if method not in ("dualdice", "bestdice", "finite_dualdice", "finite_bestdice"):
        raise ValueError(f"unknown DICE estimator: {method}")
    if (finite and gamma != 1) or (not finite and not 0 <= gamma < 1):
        return dict(status="unavailable", value=None,
                    reason="finite DICE requires gamma=1; discounted DICE requires 0<=gamma<1")
    if not episodes or horizon < 1 or steps < 1:
        raise ValueError("nonempty episodes, positive horizon and training budget required")

    # The reference is a time-weighted sample from complete logging episodes,
    # including known zero-reward absorbing transitions. Discounted DICE
    # represents the entire post-H tail by a single absorbing self-loop.
    times = np.arange(horizon + int(not finite))
    scale0 = 1 / horizon if finite else 1 - gamma
    prob_t = scale0 * gamma ** times
    if not finite:
        prob_t[-1] = gamma ** horizon
    train_n = len(episodes)
    episodes = [*episodes, *(validation_episodes or [])]
    n = len(episodes)
    length = len(times)
    train_rows = train_n * length
    obs0 = np.stack([e.obs[0] for e in episodes])
    obs = np.zeros((n, length, obs0.shape[-1]), np.float32)
    nxt = np.zeros_like(obs)
    act = np.zeros((n, length, episodes[0].actions.shape[-1]), np.float32)
    rewards = np.zeros((n, length), np.float32)
    live = np.zeros((n, length), bool)
    next_live = np.zeros_like(live)
    for i, e in enumerate(episodes):
        h = min(len(e.rewards), horizon)
        if h < horizon and not e.terminated[h - 1]:
            return dict(status="unavailable", value=None, reason="incomplete episode before horizon")
        if e.next_valid is not None and not e.next_valid[:h-1].all():
            return dict(status="unavailable", value=None, reason="missing nonterminal successor")
        obs[i, :h], act[i, :h], rewards[i, :h] = e.obs[:h], e.actions[:h], e.rewards[:h]
        nxt[i, :h-1] = e.next_obs[:h-1]
        live[i, :h], next_live[i, :h-1] = True, True

    # Preserve t in padded absorbing states: reaching them early in one policy
    # must not alter the H boundary of another.
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    time = np.tile(times, n)
    obs, nxt = obs.reshape(-1, obs0.shape[-1]), nxt.reshape(-1, obs0.shape[-1])
    act = act.reshape(-1, act.shape[-1])
    live, next_live = live.ravel(), next_live.ravel()
    train_probs = np.tile(prob_t / train_n, train_n)
    rewards = tensor(rewards.ravel())
    train_live = np.flatnonzero(live[:train_rows])
    logged = tensor(np.column_stack((obs[train_live], act[train_live])))
    center, scale = logged.mean(0), _scale(logged)

    def features(s, a, t, active):
        sa = (tensor(np.column_stack((s, a))) - center) / scale
        return torch.cat((sa * tensor(active[:, None]), tensor(t[:, None] / horizon),
                          tensor((~active)[:, None])), dim=1)

    rng = np.random.default_rng(seed)
    sample_action = getattr(policy, "sample", None)
    inputs = features(obs, act, time, live)

    def policy_features(s, t, active):
        a = np.zeros((len(s), act.shape[1]), np.float32)
        if active.any():
            a[active] = sample_action(s[active], rng) if sample_action else policy(s[active])
        return features(s, a, t, active)

    def next_features(ids):
        return policy_features(nxt[ids], np.minimum(time[ids] + 1, horizon), next_live[ids])

    initial_times = np.zeros(n, int)
    initial_live = np.ones(n, bool)
    q = _network(inputs.shape[1], 1, seed, device)
    ratio = _network(inputs.shape[1], 1, seed + 1, device)
    lagrange = torch.zeros((), device=device, requires_grad=best)
    groups = [dict(params=q.parameters()), dict(params=ratio.parameters(), maximize=True)]
    if best:
        groups.append(dict(params=[lagrange]))
    opt = torch.optim.Adam(groups, lr=1e-3)

    average = torch.optim.swa_utils.AveragedModel(ratio)

    def zeta(x, model):
        raw = model(x).flatten()
        return F.softplus(raw + math.log(math.expm1(1.))) if best else 1 + raw

    discount = tensor(np.where(finite & (time + 1 == horizon), 0., gamma))
    batch = min(128, train_rows)
    for step in range(steps):
        ids = rng.choice(train_rows, batch, p=train_probs)
        initial_ids = rng.integers(train_n, size=batch)
        x0 = policy_features(obs0[initial_ids], initial_times[initial_ids], initial_live[initial_ids])
        z = zeta(inputs[ids], ratio)
        change = discount[ids] * q(next_features(ids)).flatten() - q(inputs[ids]).flatten()
        if best:
            change = change + rewards[ids] - lagrange
        # Centering the quadratic at 1 changes only a linear term in a
        # unit-mass occupancy ratio (equivalently a potential shift).
        saddle = scale0 * q(x0).mean() + (z * change - 0.5 * (z - 1).square()).mean() + lagrange
        opt.zero_grad()
        saddle.backward()
        opt.step()
        # Iterate averaging damps oscillation in the coupled min/max updates.
        if step >= steps // 2:
            average.update_parameters(ratio)

    @torch.no_grad()
    def evaluate(start, end):
        ids = np.arange(start * length, end * length)
        z = zeta(inputs[ids], average).double()
        probs = np.tile(prob_t / (end - start), end - start)
        weighted = torch.as_tensor(probs, dtype=torch.float64, device=device) * z
        normalized_reward = weighted @ rewards[ids].double()
        # Fixed moment probes use fresh target actions on the supplied logs.
        initial = policy_features(obs0[start:end], initial_times[start:end], initial_live[start:end])
        flow = scale0 * initial.double().mean(0) + weighted @ (
            discount[ids, None] * next_features(ids) - inputs[ids]).double()
        constant_flow = scale0 + (weighted @ (discount[ids] - 1).double()).item()
        real_weights = weighted[live[ids]].abs()
        squares = real_weights.square().sum().item()
        return dict(weight_mass=weighted.sum().item(), max_abs_ratio=z.abs().max().item(),
                    negative_reference_weight=(-weighted.clamp(max=0)).sum().item(),
                    real_abs_weight_ess=real_weights.sum().item()**2 / squares if squares else 0.,
                    normalized_reward=normalized_reward.item(),
                    empirical_moment_residual=max(abs(constant_flow), flow.abs().max().item()))

    diagnostics = evaluate(0, train_n)
    value = diagnostics["normalized_reward"] / scale0
    if train_n < n:
        diagnostics["holdout_moment_residual"] = evaluate(train_n, n)["empirical_moment_residual"]
        diagnostics["holdout_episodes"] = n - train_n
    if not np.isfinite([value, *diagnostics.values()]).all():
        return dict(status="unavailable", reason="nonfinite continuous DICE fit or diagnostic", value=None)
    return dict(status="ok", value=value, diagnostics=diagnostics)
