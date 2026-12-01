"""Independent Gym-v2 return labels for a matched DOPE candidate/action panel."""
import argparse
import json
from pathlib import Path

import numpy as np

from policy_learnware.dope import DopePolicy, PROTOCOLS, TASKS, candidate_specs
from policy_learnware.judge_traces import JudgeTrace


HORIZON = 1000


def logged_step_check(env, dataset, samples):
    """Restore simulator states and compare one logged action at a time."""
    import h5py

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


def rollout(envs, seeds, actor, trace=None):
    for env, seed in zip(envs, seeds):
        env.seed(seed)
    obs = np.asarray([env.reset() for env in envs], dtype=np.float32)
    # After an early terminal, the episode contributes zero future reward.
    rewards = np.zeros((len(seeds), HORIZON))
    lengths = np.zeros(len(seeds), dtype=int)
    active = np.arange(len(seeds))
    for t in range(HORIZON):
        current = obs[active]
        if trace is not None and actor.action_mode == "google":
            # The historical judge shared one RNG across the surviving lanes.
            # Saving its actual draws permits single-episode counterfactual playback.
            noise = actor.draw_noise(len(active), actor.rng)
            actions = actor.act_with_noise(current, noise)
        else:
            noise = None
            actions = actor(current)
        survivors = []
        terminals = []
        for i, action in zip(active, actions):
            obs[i], rewards[i, t], done, info = envs[i].step(action)
            if trace is not None:
                terminals.append(done and not info.get("TimeLimit.truncated", False))
            lengths[i] += 1
            if not done:
                survivors.append(i)
        if trace is not None:
            terminal = np.asarray(terminals, dtype=bool)
            ended = ~np.isin(active, survivors)
            trace.step(t, active, observations=current, actions=actions, next_observations=obs[active],
                       rewards=rewards[active, t], terminated=terminal,
                       truncated=(ended | (t + 1 == HORIZON)) & ~terminal,
                       **({"action_noise": noise} if noise is not None else {}))
        if not survivors:
            break
        active = survivors
    if not np.isfinite(rewards).all():
        raise ValueError("nonfinite judge return")
    return rewards, lengths.tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--dataset", type=Path, help="D4RL log for the regular judge replay check")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, default="halfcheetah")
    p.add_argument("--protocol", choices=PROTOCOLS, default="google")
    p.add_argument("--episodes", type=int, help="default 16 for the legacy Google panel, otherwise 10")
    p.add_argument("--gamma", type=float, default=.995)
    p.add_argument("--candidates", type=int, help="judge only the first N policy IDs for a smoke test")
    p.add_argument("--trace-only", action="store_true", help="write independent candidate episodes to a new --out")
    p.add_argument("--candidate-ids", nargs="+", help="specific candidates to replay with --trace-only")
    p.add_argument("--replay-samples", type=int, default=256)
    args = p.parse_args()
    import gym
    import mujoco_py

    if not args.trace_only and (args.dataset is None or args.candidate_ids):
        p.error("normal judge mode requires --dataset; named candidate subsets use --trace-only")
    if args.candidate_ids and args.candidates is not None:
        p.error("choose either --candidate-ids or --candidates")
    episodes = args.episodes if args.episodes is not None else (16 if args.protocol == "google" else 10)
    if episodes < 1 or args.replay_samples < 0 or (args.candidates is not None and args.candidates < 1):
        p.error("episode/candidate counts must be positive and replay samples nonnegative")
    task = TASKS[args.task]
    specs = candidate_specs(args.catalog, args.task, args.protocol)
    names = sorted(specs, key=lambda name: int(name.rsplit("-", 1)[1]))[:args.candidates]
    if args.candidate_ids:
        if set(args.candidate_ids) - set(names):
            p.error("candidate ID outside this protocol's roster")
        names = list(dict.fromkeys(args.candidate_ids))
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(97201, 97201 + episodes))
    trace_panel = args.out / "trace_panel.json"
    if args.trace_only:
        meta = dict(task=task, dope_protocol=args.protocol, catalog=str(args.catalog.resolve()),
                    reset_seeds=seeds, horizon=HORIZON, gamma=args.gamma)
        if ((args.out/"protocol.json").exists() or
                (trace_panel.exists() and json.loads(trace_panel.read_text()) != meta)):
            p.error("use a separate trace directory for this panel")
        trace_panel.write_text(json.dumps(meta, indent=2))
    elif trace_panel.exists():
        p.error("this output directory belongs to a trace-only judge")
    envs = [gym.make(task) for _ in seeds]
    traces, lengths, values = {}, {}, {}
    discounts = args.gamma ** np.arange(HORIZON)
    try:
        if not args.trace_only:
            replay = logged_step_check(envs[0], args.dataset, args.replay_samples)
            print(replay, flush=True)
        for name in names:
            index = int(name.rsplit("-", 1)[1])
            spec = specs[name]["policy"]
            actor = DopePolicy(spec["path"], seed=[79521, index], action_mode=spec["action_mode"])
            if args.trace_only:
                if (args.out/name).is_dir():
                    continue
                trace = JudgeTrace(len(seeds), HORIZON)
                rewards, sizes = rollout(envs, seeds, actor, trace)
                trace.publish(args.out, name, [
                    dict(requested_reset=seed, policy_seed=[79521, index], task=task,
                         action_mode=spec["action_mode"]) for seed in seeds])
                print(name, "traced lengths", sizes, flush=True)
                continue
            rewards, lengths[name] = rollout(envs, seeds, actor)
            traces[name] = rewards
            values[name] = (rewards @ discounts).tolist()
            print(name, "discounted", np.mean(values[name]),
                  "undiscounted", rewards.sum(axis=1).mean(), flush=True)
    finally:
        for env in envs:
            env.close()
    if args.trace_only:
        return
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
