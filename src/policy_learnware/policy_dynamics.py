"""One-step policy-agnostic/conditioned dynamics for low-dimensional continuous control.

Both variants fit mean state differences and rewards. PCM follows Chen et al.
(ICML 2024): encode prior (state, action) pairs and reconstruct the behavior
action from state and context. We use a compact GRU and a diagonal Gaussian
action decoder for this ablation.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class PolicyDynamics(nn.Module):
    def __init__(self, state_dim, action_dim, conditioned):
        super().__init__()
        self.state_dim = state_dim
        input_dim = state_dim + action_dim
        context_dim = 32 if conditioned else 0
        self.encoder = nn.GRU(input_dim, context_dim, batch_first=True) if conditioned else None
        self.decoder = (nn.Sequential(nn.Linear(state_dim + context_dim, 64), nn.SiLU(),
                                      nn.Linear(64, 2 * action_dim)) if conditioned else None)
        self.head = nn.Sequential(nn.Linear(input_dim + context_dim, 64), nn.SiLU(),
                                  nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, state_dim + 2))
        for name, dim in (("input", input_dim), ("target", state_dim + 1)):
            self.register_buffer(name + "_mean", torch.zeros(dim))
            self.register_buffer(name + "_scale", torch.ones(dim))
        self.register_buffer("has_terminal", torch.tensor(0.0))

    def reset(self, states):
        if self.encoder is None:
            return None
        return states.new_zeros(1, len(states), self.encoder.hidden_size)

    def step(self, states, actions, memory):
        x = (torch.cat((states, actions), -1) - self.input_mean) / self.input_scale
        features = x
        if self.encoder is not None:
            features = torch.cat((x, memory[0]), -1)
            _, memory = self.encoder(x[:, None, :], memory)
        pred = self.head(features)
        y = pred[..., :-1] * self.target_scale + self.target_mean
        survival = 1 - self.has_terminal * pred[..., -1].sigmoid()
        return states + y[..., :-1], y[..., -1], survival, memory

    def loss(self, batch, mask):
        d = self.state_dim
        x, y, next_valid, terminal = batch.split(
            [len(self.input_mean), d + 1, 1, 1], dim=-1)
        x = (x - self.input_mean) / self.input_scale
        y = (y - self.target_mean) / self.target_scale
        features = x
        action_loss = 0.
        if self.encoder is not None:
            # The current action is a prediction label; only *prior* pairs
            # enter its context. Right padding never precedes a real sample.
            enc, _ = self.encoder(x)
            context = torch.cat((torch.zeros_like(enc[:, :1]), enc[:, :-1]), 1)
            features = torch.cat((x, context), -1)
            mu, log_std = self.decoder(torch.cat((x[..., :d], context), -1)).chunk(2, -1)
            log_std = log_std.clamp(-4, 2)
            nll = .5 * ((x[..., d:] - mu) * (-log_std).exp()).square() + log_std
            action_loss = (nll.mean(-1) * mask).sum() / mask.sum()
        pred = self.head(features)
        diff = (pred[..., :-1] - y).square()
        valid = mask * next_valid.squeeze(-1)
        state_loss = (diff[..., :d].mean(-1) * valid).sum() / valid.sum().clamp_min(1)
        term_loss = F.binary_cross_entropy_with_logits(pred[..., -1], terminal.squeeze(-1),
                                                       reduction="none")
        reward_loss = ((diff[..., -1] + self.has_terminal * term_loss) * mask).sum() / mask.sum()
        return state_loss + reward_loss + .01 * action_loss


def make_model(method, state_dim, action_dim, *, span=1):
    if method not in ("pam", "pcm"):
        raise ValueError(f"unknown one-step backbone {method}")
    if span != 1:
        raise ValueError("PAM and PCM use a one-step prediction span")
    return PolicyDynamics(state_dim, action_dim, conditioned=method == "pcm")


def pack_episodes(episodes, model):
    """Materialize one CPU table of raw transitions; keep episode boundaries."""
    lengths = np.asarray([len(e.rewards) for e in episodes])
    offsets = np.r_[0, lengths.cumsum()]
    d = model.state_dim
    inputs = len(model.input_mean)
    fields = inputs + d + 1
    table = np.empty((offsets[-1], fields + 2), np.float32)
    count = np.zeros(fields)
    total = np.zeros(fields)
    squares = np.zeros(fields)
    for ep, start, end in zip(episodes, offsets[:-1], offsets[1:]):
        row = table[start:end]
        row[:, :d] = ep.obs
        row[:, d:inputs] = ep.actions
        row[:, inputs:inputs + d] = ep.next_obs - ep.obs
        row[:, fields - 1] = ep.rewards
        row[:, fields] = 1 if ep.next_valid is None else ep.next_valid
        row[:, fields + 1] = ep.terminated
        valid = row[:, fields] > 0
        # A missing successor has no target; reward and observed actions still count.
        row[~valid, inputs:inputs + d] = 0
        data = row[:, :fields].astype(np.float64)
        count += len(row)
        count[inputs:inputs + d] -= (~valid).sum()
        total += data.sum(0)
        squares += (data * data).sum(0)
    mean = total / count.clip(1)
    scale = np.sqrt(np.maximum(squares / count.clip(1) - mean ** 2, 0))
    scale[scale < 1e-5] = 1
    for prefix, col in (("input", slice(0, inputs)), ("target", slice(inputs, fields))):
        getattr(model, prefix + "_mean").copy_(torch.from_numpy(mean[col]))
        getattr(model, prefix + "_scale").copy_(torch.from_numpy(scale[col]))
    model.has_terminal.fill_(float(table[:, -1].any()))
    return table, offsets, lengths


def fit_model(model, groups, *, steps, seed, device):
    """Match training windows between variants; never mix episodes within a window."""
    if model.encoder is not None and sum(bool(eps) for eps in groups.values()) < 2:
        raise ValueError("PCM training needs trajectories from at least two behavior policies")
    episodes = [episode for group in groups.values() for episode in group]
    model.to(device).train()
    table, offsets, lengths = pack_episodes(episodes, model)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    # Truncated sequence training. A random endpoint has up to 15 previous
    # observations from the same behavior trajectory to infer its context.
    width = min(16, max(lengths))
    index = np.arange(width)
    for _ in range(steps):
        ids = rng.integers(len(episodes), size=32)
        ends = rng.integers(1, lengths[ids] + 1)
        start = np.maximum(0, ends - width)
        local = start[:, None] + index
        real = local < ends[:, None]
        batch = table[offsets[ids, None] + np.minimum(local, ends[:, None] - 1)]
        # Mid-episode windows use their first half as causal context burn-in.
        scored = real & ((start[:, None] == 0) | (index >= width // 2))
        loss = model.loss(torch.as_tensor(batch, device=device),
                          torch.as_tensor(scored, device=device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()
