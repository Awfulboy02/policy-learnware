"""Independent Gym-v2 return labels for a matched DOPE candidate/action panel."""
import argparse
import json
from pathlib import Path

import gym
import h5py
import mujoco_py
import numpy as np

from policy_learnware.dope import DopePolicy, PROTOCOLS, TASKS, candidate_specs


HORIZON = 1000


def logged_step_check(env, dataset, samples):
    """Restore simulator states and compare one logged action at a time."""
    errors, prefixes = [], []
    unrecoverable = 0
    clipped_logs = env.spec.id in ("Hopper-v2", "Walker2d-v2")
    with h5py.File(dataset, "r") as data:
        keys = ("infos/qpos", "infos/qvel", "next_observations")
        missing = [key for key in keys if key not in data]
        if missing:
            return dict(samples=0, missing=missing)
        pos, vel, actions = data["infos/qpos"], data["infos/qvel"], data["actions"]
        size = len(actions)
        for i in np.linspace(0, size - 1, min(samples, size), dtype=int):
            start = i
            if clipped_logs and (np.abs(vel[i]) >= 10.).any():
                # D4RL stores the velocity portion of the clipped observation.
                # Find the latest fully observable simulator state in this episode.
                left = max(0, i - HORIZON + 1)
                stops = np.flatnonzero(np.asarray(data["terminals"][left:i], bool).ravel() |
                                       np.asarray(data["timeouts"][left:i], bool).ravel())
                if len(stops):
                    left += stops[-1] + 1
                anchors = np.flatnonzero((np.abs(vel[left:i]) < 10.).all(axis=1))
                if not len(anchors):
                    unrecoverable += 1
                    continue
                start = left + anchors[-1]
            env.reset()
            env.unwrapped.set_state(pos[start], vel[start])
            positions, velocities = pos[start:i+1], vel[start:i+1]
            for t, action in enumerate(actions[start:i+1]):
                if t:
                    # Retain the recovered physical velocity wherever the log is censored.
                    v = np.where(np.abs(velocities[t]) >= 10., env.unwrapped.data.qvel, velocities[t])
                    env.unwrapped.set_state(positions[t], v)
                obs, reward, _, _ = env.step(action)
            errors.append([np.max(np.abs(obs - data["next_observations"][i])),
                           abs(reward - data["rewards"][i])])
            prefixes.append(i - start)
    stats = dict(samples=len(errors), unrecoverable=unrecoverable,
                 reconstructed_samples=int(np.count_nonzero(prefixes)),
                 longest_prefix=int(max(prefixes, default=0)))
    if errors:
        stats.update(columns=["max_component_next_obs", "absolute_reward"],
                     median=np.median(errors, axis=0).tolist(),
                     p95=np.quantile(errors, .95, axis=0).tolist(),
                     maximum=np.max(errors, axis=0).tolist())
    return stats


def rollout(envs, seeds, actor):
    for env, seed in zip(envs, seeds):
        env.seed(seed)
    obs = np.asarray([env.reset() for env in envs], dtype=np.float32)
    # After an early terminal, the episode contributes zero future reward.
    rewards = np.zeros((len(seeds), HORIZON))
    lengths = np.zeros(len(seeds), dtype=int)
    active = np.arange(len(seeds))
    for t in range(HORIZON):
        actions = actor(obs[active])
        survivors = []
        for i, action in zip(active, actions):
            obs[i], rewards[i, t], done, _ = envs[i].step(action)
            lengths[i] += 1
            if not done:
                survivors.append(i)
        if not survivors:
            break
        active = survivors
    if not np.isfinite(rewards).all():
        raise ValueError("nonfinite judge return")
    return rewards, lengths.tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, default="halfcheetah")
    p.add_argument("--protocol", choices=PROTOCOLS, default="google")
    p.add_argument("--episodes", type=int, help="default 16 for the legacy Google panel, otherwise 10")
    p.add_argument("--gamma", type=float, default=.995)
    p.add_argument("--candidates", type=int, help="judge only the first N policy IDs for a smoke test")
    p.add_argument("--replay-samples", type=int, default=256)
    args = p.parse_args()
    episodes = args.episodes if args.episodes is not None else (16 if args.protocol == "google" else 10)
    if episodes < 1 or args.replay_samples < 0 or (args.candidates is not None and args.candidates < 1):
        p.error("episode/candidate counts must be positive and replay samples nonnegative")
    task = TASKS[args.task]
    specs = candidate_specs(args.catalog, args.task, args.protocol)
    names = sorted(specs, key=lambda name: int(name.rsplit("-", 1)[1]))[:args.candidates]
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(97201, 97201 + episodes))
    envs = [gym.make(task) for _ in seeds]
    traces, lengths, values = {}, {}, {}
    discounts = args.gamma ** np.arange(HORIZON)
    try:
        replay = logged_step_check(envs[0], args.dataset, args.replay_samples)
        print(replay, flush=True)
        for name in names:
            index = int(name.rsplit("-", 1)[1])
            spec = specs[name]["policy"]
            actor = DopePolicy(spec["path"], seed=[79521, index], action_mode=spec["action_mode"])
            rewards, lengths[name] = rollout(envs, seeds, actor)
            traces[name] = rewards
            values[name] = (rewards @ discounts).tolist()
            print(name, "discounted", np.mean(values[name]),
                  "undiscounted", rewards.sum(axis=1).mean(), flush=True)
    finally:
        for env in envs:
            env.close()
    meta = dict(task=task, horizon=HORIZON, gamma=args.gamma, dope_protocol=args.protocol,
                return_kind="discounted sum from Gym reset; zero rewards after termination",
                reset_seeds=seeds, episode_lengths=lengths, candidates=names, panel_size=len(specs),
                policy_noise_seed=[79521, "candidate index"] if args.protocol == "google" else None,
                gym=gym.__version__, mujoco=mujoco_py.get_version(), mujoco_py=mujoco_py.__version__,
                dataset=str(args.dataset.resolve()), replay=replay, reference="independent Gym-v2 rollout")
    np.savez_compressed(args.out / "reward_traces.npz", **traces)
    (args.out / "protocol.json").write_text(json.dumps(meta, indent=2))
    (args.out / "returns.json").write_text(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
