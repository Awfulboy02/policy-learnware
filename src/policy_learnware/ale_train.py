"""Train frozen SpaceInvaders candidates. Budgets count decisions (four ALE frames each)."""
import argparse
from copy import deepcopy
from inspect import signature
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .expansion_offpolicy import _project


class AtariQ(nn.Module):
    def __init__(self, algorithm):
        super().__init__()
        self.algorithm = algorithm
        n = 51 if algorithm == "c51" else 1
        self.network = nn.Sequential(
            nn.Conv2d(4, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3), nn.ReLU(), nn.Flatten(),
            nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, 6 * n),
        )
        self.register_buffer("atoms", torch.linspace(-10., 10., n) if n > 1 else None)

    def logits(self, stacks):
        return self.network(stacks.float() / 255.).reshape(len(stacks), 6, -1)

    def forward(self, stacks):
        out = self.logits(stacks)
        if self.atoms is None:
            return out.squeeze(-1)
        return (out.softmax(-1) * self.atoms).sum(-1)


def make_network(algorithm):
    return AtariQ(algorithm)


@torch.inference_mode()
def greedy_actions(net, stacks):
    device = next(net.parameters()).device
    return net(torch.as_tensor(stacks, device=device)).argmax(1)


def load_policy(path, device="cpu"):
    options = {"weights_only": True} if "weights_only" in signature(torch.load).parameters else {}
    checkpoint = torch.load(path, map_location="cpu", **options)
    net = make_network(checkpoint.get("algorithm", "dqn"))
    # Public CleanRL DQN is a plain state_dict using the same network.* keys.
    net.load_state_dict(checkpoint.get("weights", checkpoint))
    return net.to(device).eval()


class FrameReplay:
    """Store each input frame once; rebuild stacks within game and ring boundaries."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.frames = np.empty((capacity, 84, 84), dtype=np.uint8)
        self.actions = np.empty(capacity, dtype=np.uint8)
        self.rewards = np.empty(capacity, dtype=np.int8)
        self.done = np.empty(capacity, dtype=bool)
        self.start = np.empty(capacity, dtype=np.int64)
        self.count = self.episode_start = 0

    def add(self, stack, action, reward, done):
        idx = self.count % self.capacity
        self.frames[idx] = stack[-1]
        self.actions[idx] = action
        self.rewards[idx] = np.sign(reward)
        self.done[idx] = done
        self.start[idx] = self.episode_start
        self.count += 1
        if done:
            self.episode_start = self.count

    def stacks(self, ids):
        indices = ids[:, None] + np.arange(-3, 1)
        indices = np.maximum(indices, self.start[ids % self.capacity, None])
        return self.frames[indices % self.capacity]

    def sample(self, rng, size, device):
        # Omit overwritten context and the newest frame whose successor isn't stored yet.
        oldest = self.count - self.capacity
        low = oldest + 3 if oldest > 0 else 0
        ids = rng.integers(low, self.count - 1, size=size)
        rows = ids % self.capacity
        done = self.done[rows]
        nxt = self.stacks(ids + (~done))
        columns = (self.stacks(ids), self.actions[rows].astype(np.int64),
                   self.rewards[rows].astype(np.float32), nxt, done)
        return tuple(torch.as_tensor(x, device=device) for x in columns)


def update(net, target, batch, optimizer):
    states, actions, rewards, successors, done = batch
    discounts = .99 * (~done)
    rows = torch.arange(len(states), device=states.device)
    if net.atoms is None:
        with torch.no_grad():
            y = rewards + discounts * target(successors).max(1).values
        loss = F.smooth_l1_loss(net(states)[rows, actions], y)
    else:
        with torch.no_grad():
            probs = target.logits(successors).softmax(-1)
            best = (probs * net.atoms).sum(-1).argmax(1)
            y = _project(probs[rows, best], rewards, discounts, net.atoms)
        log_probs = net.logits(states)[rows, actions].log_softmax(-1)
        loss = -(y * log_probs).sum(-1).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 10.)
    optimizer.step()
    return loss.detach()


def train(args):
    from .ale_env import SpaceInvaders
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env = SpaceInvaders(args.mode, args.seed)
    state = env.reset()
    net = make_network(args.algorithm).to(args.device)
    target = deepcopy(net).requires_grad_(False)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.learning_rate, eps=1e-5)
    replay = FrameReplay(args.capacity)
    checkpoints = set(args.checkpoints) | {args.steps}
    args.out.mkdir(parents=True, exist_ok=True)
    loss = None
    updates = games = 0
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        epsilon = max(.01, 1. - .99 * step / 1_000_000)
        if step <= args.warmup or rng.random() < epsilon:
            action = int(rng.integers(6))
        else:
            action = int(greedy_actions(net, state[None]).item())
        nxt, reward, terminated, truncated = env.step(action)
        # The fixed decision cap is the end of this benchmark return, like a game over.
        done = terminated or truncated
        replay.add(state, action, reward, done)
        state = env.reset() if done else nxt
        games += int(done)
        if step > max(args.warmup, 1) and step % args.train_every == 0:
            loss = update(net, target, replay.sample(rng, args.batch_size, args.device), optimizer)
            updates += 1
        if step % args.target_every == 0:
            target.load_state_dict(net.state_dict())
        if step in checkpoints:
            path = args.out / f"checkpoint-{step}.pt"
            data = dict(algorithm=args.algorithm, mode=args.mode, seed=args.seed, step=step,
                        updates=updates, weights=net.state_dict())
            torch.save(data, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        if step % 50_000 == 0 or step in checkpoints:
            elapsed = time.monotonic() - start
            print(f"step={step} updates={updates} games={games} loss={float(loss) if loss is not None else None} "
                  f"decisions/s={step / elapsed:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, type=int, choices=[0, 1])
    parser.add_argument("--algorithm", required=True, choices=["dqn", "c51"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=10_000_000)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[2_500_000, 5_000_000, 10_000_000])
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--capacity", type=int, default=100_000)
    parser.add_argument("--warmup", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-every", type=int, default=4)
    parser.add_argument("--target-every", type=int, default=8_000)
    args = parser.parse_args()
    if args.capacity < 5:
        parser.error("capacity must fit a four-frame transition")
    train(args)


if __name__ == "__main__":
    main()
