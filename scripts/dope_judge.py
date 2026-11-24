"""Independent Gym HalfCheetah-v2 rollouts for the stochastic DOPE ONNX actors."""
import argparse
import json
from pathlib import Path

import gym
import h5py
import mujoco_py
import numpy as np
import onnxruntime as ort


TASK = "HalfCheetah-v2"
HORIZON = 1000


def logged_step_check(env, dataset):
    """Restore logged simulator states and compare single action transitions."""
    errors = []
    with h5py.File(dataset, "r") as f:
        for i in np.linspace(0, len(f["actions"]) - 1, 256, dtype=int):
            env.reset()
            env.unwrapped.set_state(f["infos/qpos"][i], f["infos/qvel"][i])
            obs, reward, _, _ = env.step(f["actions"][i])
            errors.append([np.max(np.abs(obs - f["next_observations"][i])),
                           abs(reward - f["rewards"][i])])
    return dict(columns=["max_component_next_obs", "absolute_reward"],
                samples=len(errors), median=np.median(errors, axis=0).tolist(),
                p95=np.quantile(errors, .95, axis=0).tolist(),
                maximum=np.max(errors, axis=0).tolist())


def rollout(envs, seeds, row):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    file = next(s for s in row["payload_files"] if s.endswith(".sampler.onnx"))
    actor = ort.InferenceSession(str(Path(row["payload_location"]) / file), options,
                                 providers=["CPUExecutionProvider"])
    initial = []
    for env, seed in zip(envs, seeds):
        env.seed(seed)
        initial.append(env.reset())
    obs = np.asarray(initial, dtype=np.float32)
    policy_index = int(row["policy_id"].split("-")[-1])
    # Policy noise is independent of the reset panel and of the other candidates.
    rng = np.random.default_rng([79521, policy_index])
    rewards = np.empty((len(seeds), HORIZON))
    for t in range(HORIZON):
        noise = rng.standard_normal((len(seeds), 6)).astype(np.float32)
        actions, = actor.run(["action"], {"observations": obs, "noise": noise})
        for i, env in enumerate(envs):
            obs[i], rewards[i, t], done, _ = env.step(actions[i])
            if done != (t == HORIZON - 1):
                raise ValueError("unexpected HalfCheetah-v2 episode boundary")
    if not np.isfinite(rewards).all():
        raise ValueError("nonfinite judge return")
    return rewards


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--gamma", type=float, default=.995)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(97201, 97201 + args.episodes))
    envs = [gym.make(TASK) for _ in seeds]
    meta = dict(task=TASK, horizon=HORIZON, gamma=args.gamma, reset_seeds=seeds,
                policy_noise_seed=[79521, "candidate index"], gym=gym.__version__,
                mujoco=mujoco_py.get_version(), mujoco_py=mujoco_py.__version__,
                dataset=str(args.dataset), replay=logged_step_check(envs[0], args.dataset))
    print(meta["replay"], flush=True)
    rows = [json.loads(line) for line in args.catalog.read_text().splitlines()]
    rows = [r for r in rows if r["task"] == TASK]
    if len(rows) != 11:
        raise ValueError("expected the 11 DOPE HalfCheetah policies")
    reward_traces = {}
    values = {}
    discounts = args.gamma ** np.arange(HORIZON)
    for row in rows:
        name = row["policy_id"]
        rewards = rollout(envs, seeds, row)
        reward_traces[name] = rewards
        values[name] = (rewards @ discounts).tolist()
        print(name, "discounted", np.mean(values[name]),
              "undiscounted", rewards.sum(axis=1).mean(), flush=True)
    for env in envs:
        env.close()
    np.savez_compressed(args.out / "reward_traces.npz", **reward_traces)
    (args.out / "protocol.json").write_text(json.dumps(meta, indent=2))
    (args.out / "returns.json").write_text(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
