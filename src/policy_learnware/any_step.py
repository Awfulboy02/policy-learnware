"""Any-step dynamics for offline evaluation of frozen candidates (Lin et al., 2025/2026).

Both ablations fit Gaussian window-end state and last-transition reward. At
evaluation we use their means and the longest available backtrack (ADM, App.
E.6), so a paired action comparison has no rollout sampling noise. Start at
the supplied state; every action in a rollout comes from that candidate.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .policy_dynamics import pack_episodes


class AnyStep(nn.Module):
    def __init__(self, method, state_dim, action_dim, span):
        super().__init__()
        if method not in ("adm", "adm-v2") or span < 1:
            raise ValueError("expected adm or adm-v2 and a positive span")
        self.method = method
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.span = span
        hidden = 64
        # v1 repeats the anchor at each recurrent update. v2 writes the anchor
        # into the initial hidden state once and subsequently reads only actions.
        self.encoder = None
        if method == "adm-v2":
            self.encoder = nn.Sequential(nn.Linear(state_dim, hidden), nn.SiLU(),
                                         nn.Linear(hidden, hidden))
        recurrent_inputs = action_dim if self.encoder is not None else state_dim + action_dim
        self.gru = nn.GRU(recurrent_inputs, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, 2 * (state_dim + 1) + 1))
        self.register_buffer("input_mean", torch.zeros(state_dim + action_dim))
        self.register_buffer("input_scale", torch.ones(state_dim + action_dim))
        self.register_buffer("target_mean", torch.zeros(state_dim + 1))
        self.register_buffer("target_scale", torch.ones(state_dim + 1))
        self.register_buffer("has_terminal", torch.tensor(False))

    def _anchor_hidden(self, anchors):
        if self.encoder is None:
            return anchors.new_zeros(len(anchors), self.gru.hidden_size)
        return self.encoder(anchors)

    def _advance(self, anchors, actions, hidden):
        if self.encoder is None:
            anchor_sequence = anchors.unsqueeze(1).expand(-1, actions.shape[1], -1)
            actions = torch.cat((anchor_sequence, actions), dim=-1)
        _, result = self.gru(actions, hidden.unsqueeze(0).contiguous())
        return result[0]

    def _decode(self, hidden):
        mean, logvar, terminal = self.head(hidden).split(
            [self.state_dim + 1, self.state_dim + 1, 1], dim=-1)
        return mean, logvar.clamp(-10., 0.5), terminal.squeeze(-1)

    def reset(self, states):
        return (states.new_empty(0, len(states), self.state_dim),
                states.new_empty(0, len(states), self.gru.hidden_size))

    def step(self, states, actions, memory):
        size = self.state_dim
        anchor = (states - self.input_mean[:size]) / self.input_scale[:size]
        action = (actions - self.input_mean[size:]) / self.input_scale[size:]
        # Keep one recurrent timeline per possible anchor. The newest anchor
        # predicts one step; the oldest predicts up to span steps directly.
        anchors = torch.cat((anchor.unsqueeze(0), memory[0]))
        hidden = torch.cat((self._anchor_hidden(anchor).unsqueeze(0), memory[1]))
        repeated = action.expand(len(anchors), -1, -1).reshape(-1, 1, self.action_dim)
        advanced = self._advance(anchors.flatten(0, 1), repeated, hidden.flatten(0, 1))
        advanced = advanced.reshape_as(hidden)
        mean, _, terminal = self._decode(advanced[-1])
        successor = self.input_mean[:size] + self.input_scale[:size] * mean[:, :size]
        reward = self.target_mean[-1] + self.target_scale[-1] * mean[:, -1]
        survival = 1. - self.has_terminal * torch.sigmoid(terminal)
        return successor, reward, survival, (anchors[:self.span - 1], advanced[:self.span - 1])


def make_model(method, state_dim, action_dim, *, span=1):
    return AnyStep(method, state_dim, action_dim, span)


def fit_model(model, groups, *, steps, seed, device):
    episodes = [ep for group in groups.values() for ep in group]
    model.to(device).train()
    table, offsets, lengths = pack_episodes(episodes, model)
    if model.span > max(lengths):
        raise ValueError("ADM span exceeds the longest source episode")
    # Sample contiguous windows uniformly at each stride without constructing
    # an entry for every possible window. A window always stays in one episode.
    window_ends = [np.maximum(lengths - k + 1, 0).cumsum() for k in range(1, model.span + 1)]
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    d, a = model.state_dim, model.action_dim
    has_terminal = bool(model.has_terminal)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    for _ in range(steps):
        k = int(rng.integers(1, model.span + 1))
        ends = window_ends[k - 1]
        draw = rng.integers(ends[-1], size=min(128, ends[-1]))
        episode = np.searchsorted(ends, draw, side="right")
        starts = offsets[episode] + draw - np.r_[0, ends][episode]
        index = starts[:, None] + np.arange(k)
        anchor = (tensor(table[starts, :d]) - model.input_mean[:d]) / model.input_scale[:d]
        actions = (tensor(table[index, d:d + a]) - model.input_mean[d:]) / model.input_scale[d:]
        last = tensor(table[index[:, -1]])
        successor = last[:, :d] + last[:, d + a:2 * d + a]
        target_state = (successor - model.input_mean[:d]) / model.input_scale[:d]
        target_reward = (last[:, -3] - model.target_mean[-1]) / model.target_scale[-1]
        target = torch.cat((target_state, target_reward[:, None]), dim=1)
        hidden = model._advance(anchor, actions, model._anchor_hidden(anchor))
        mean, logvar, terminal = model._decode(hidden)
        nll = 0.5 * (logvar + (target - mean).square() * torch.exp(-logvar))
        valid = last[:, -2]
        state_loss = (nll[:, :d].mean(1) * valid).sum() / valid.sum().clamp_min(1)
        loss = nll[:, -1].mean() + state_loss
        if has_terminal:
            loss = loss + F.binary_cross_entropy_with_logits(terminal, last[:, -1])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()
