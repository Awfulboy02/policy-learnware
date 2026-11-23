"""Action-density OPE on ordered continuous-control trajectories."""
from functools import lru_cache

import numpy as np
import torch

from .ope import _network, _scale, expected_q, fit_fqe_critic
from .ratio import METHODS, _compute


def _traces(episodes, policy, horizon):
    rows = []
    for ep in episodes:
        if ep.behavior_log_prob is None:
            raise ValueError("true behavior log density is missing")
        if not hasattr(policy, "log_prob"):
            raise ValueError("candidate has no action density")
        rewards = ep.rewards[:horizon]
        n = len(rewards)
        if n == 0 or (n < horizon and not ep.terminated[n - 1]):
            raise ValueError("incomplete episode before evaluation horizon")
        beta = np.asarray(ep.behavior_log_prob[:n], dtype=np.float64)
        target = np.asarray(policy.log_prob(ep.obs[:n], ep.actions[:n]), dtype=np.float64)
        if (beta.shape != (n,) or target.shape != (n,) or not np.isfinite(beta).all()
                or np.isnan(target).any() or np.isposinf(target).any()):
            raise ValueError("invalid joint log densities at logged actions")
        rows.append((target - beta, rewards))
    return rows


def _mrdr_rows(traces, gamma):
    """Logged tail return Rbar_t and log of gamma^(2t) rho_(0:t-1)^2 rho_t."""
    tails, logs = [], []
    for log_ratio, rewards in traces:
        tail = np.asarray(rewards, dtype=np.float64).copy()
        prefix = np.r_[0., np.cumsum(log_ratio[:-1])]
        log_scale = 2 * prefix + log_ratio
        if gamma > 0:
            log_scale += 2 * np.arange(len(tail)) * np.log(gamma)
            for t in range(len(tail) - 2, -1, -1):
                tail[t] += gamma * np.exp(log_ratio[t + 1]) * tail[t + 1]
        else:
            log_scale[1:] = -np.inf
        tails.append(tail)
        logs.append(log_scale)
    log_scale = np.concatenate(logs)
    if not np.isfinite(log_scale.max()):
        raise ValueError("MRDR fold has no finite positive training weight")
    # One common positive scale preserves the empirical objective's minimizer.
    return np.concatenate(tails), np.exp(log_scale - log_scale.max())


def _mrdr_terms(weighted_q, logged_weighted_q, tail):
    """Eq. 15 minus its critic-independent constant; rows are independent beta action draws.

    Var_beta[(pi/beta) Q] - 2 Rbar_t ((pi/beta)_t Q_t - E_pi Q).
    E_beta[(pi/beta) Q] = E_pi Q. Sample variance uses the unbiased divisor.
    """
    return weighted_q.var(dim=1, unbiased=True) - 2 * tail * (logged_weighted_q - weighted_q.mean(dim=1))


def _fit_mrdr(episodes, traces, policy, behavior, horizon, gamma, steps, seed, device):
    if behavior is None:
        raise ValueError("continuous MRDR requires the generating behavior policy")
    tails, factors = _mrdr_rows(traces, gamma)
    states = np.concatenate([e.obs[:horizon] for e in episodes])
    actions = np.concatenate([e.actions[:horizon] for e in episodes])
    times = np.concatenate([np.arange(len(r)) for _, r in traces])
    ratios = np.exp(np.concatenate([log_r for log_r, _ in traces]))
    # MRDR queries the whole behavior law, so its density must match the logged denominator.
    recorded_beta = np.concatenate([e.behavior_log_prob[:horizon] for e in episodes])
    if not np.allclose(behavior.log_prob(states, actions), recorded_beta, rtol=1e-5, atol=1e-5):
        raise ValueError("MRDR behavior policy disagrees with the logged action density")

    def features(s, a, t):
        return torch.as_tensor(np.column_stack((s, a, t / horizon)), dtype=torch.float32, device=device)

    inputs = features(states, actions, times)
    center, scale = inputs.mean(0), _scale(inputs)
    net = _network(inputs.shape[1], 1, seed, device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)

    def q(inputs):
        return net((inputs - center) / scale).flatten()

    draws = 4
    for _ in range(steps):
        idx = rng.integers(len(states), size=min(128, len(states)))
        sampled_states = np.repeat(states[idx], draws, axis=0)
        samples = behavior.sample(sampled_states, rng)
        log_w = policy.log_prob(sampled_states, samples) - behavior.log_prob(sampled_states, samples)
        sample_w = torch.as_tensor(np.exp(log_w), device=device, dtype=torch.float64)
        sampled_q = q(features(sampled_states, samples, np.repeat(times[idx], draws)))
        weighted_q = (sample_w * sampled_q).reshape(len(idx), draws)
        logged_q = torch.as_tensor(ratios[idx], device=device) * q(inputs[torch.as_tensor(idx, device=device)])
        terms = _mrdr_terms(weighted_q, logged_q, torch.as_tensor(tails[idx], device=device))
        loss = (terms * torch.as_tensor(factors[idx], device=device)).mean()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite MRDR variance objective")
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(s, a, t):
        return q(features(s, a, t)).cpu().numpy()
    return predict


def _out_of_fold(episodes, traces, policy, behavior, horizon, gamma, steps, folds, seed, device, mrdr):
    if not 2 <= folds <= len(episodes):
        raise ValueError("DR requires at least two independent episode folds")
    rng = np.random.default_rng(seed)
    observed = np.zeros((horizon, len(episodes)))
    expected = np.zeros_like(observed)
    for fold, held in enumerate(np.array_split(rng.permutation(len(episodes)), folds)):
        train = np.setdiff1d(np.arange(len(episodes)), held)
        data = [episodes[j] for j in train]
        if mrdr:
            predict = _fit_mrdr(data, [traces[j] for j in train], policy, behavior, horizon, gamma,
                                steps, seed + fold, device)
        else:
            predict = fit_fqe_critic(data, policy, horizon, gamma, steps=steps, seed=seed + fold, device=device)
        for j in held:
            n = len(traces[j][1])
            ep = episodes[j]
            t = np.arange(n)
            observed[:n, j] = predict(ep.obs[:n], ep.actions[:n], t)
            expected[:n, j] = expected_q(predict, ep.obs[:n], t, policy, rng)
    return observed, expected


def estimate_ratios(episodes, policy, *, methods, horizon, gamma, steps=4000, folds=2,
                    seed=0, device="cpu", behavior=None):
    """Score one candidate. A combined DR/WDR request shares exactly one critic per fold."""
    if any(method not in METHODS for method in methods):
        raise ValueError("unknown action-density estimator")
    try:
        if not episodes or horizon < 1 or not 0 <= gamma <= 1:
            raise ValueError("nonempty episodes, positive horizon and gamma in [0,1] required")
        traces = _traces(episodes, policy, horizon)
    except ValueError as exc:
        return {m: dict(status="unavailable", value=None, reason=str(exc)) for m in methods}

    @lru_cache(maxsize=2)
    def predictions(mrdr):
        return _out_of_fold(episodes, traces, policy, behavior, horizon, gamma, steps, folds, seed, device, mrdr)

    reports = {}
    for method in methods:
        report = _compute(traces, horizon, gamma, method, "declared_common_action_measure",
                          lambda: predictions(method == "mrdr"))
        if method in ("dr", "wdr", "mrdr") and report["status"] == "ok":
            report["folds"] = folds
        reports[method] = report
    return reports


def estimate_ratio(episodes, policy, *, method, **kwargs):
    return estimate_ratios(episodes, policy, methods=[method], **kwargs)[method]
