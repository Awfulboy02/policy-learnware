"""Run a public CleanRL SpaceInvaders DQN in two modes and replay its saved inputs."""
import argparse
from pathlib import Path

import ale_py
import cv2
import numpy as np
import torch
from torch import nn

from policy_learnware.data import Episode, write_json
from policy_learnware.rkme import Specification, distance, specify


FRAME_SKIP = 4
HORIZON = 27_000  # 108,000 emulator frames, one decision every four frames
ACTION_CODES = [0, 1, 3, 4, 11, 12]  # NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE


def load_dqn(checkpoint):
    # CleanRL's network consumes uint8 NCHW frame stacks, scaled by 1/255.
    net = nn.Sequential(nn.Conv2d(4, 32, 8, 4), nn.ReLU(),
                        nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                        nn.Conv2d(64, 64, 3), nn.ReLU(), nn.Flatten(),
                        nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, len(ACTION_CODES)))
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict({key.removeprefix("network."): value for key, value in weights.items()})
    return net.eval()


def preprocess(rgb):
    small = cv2.resize(rgb, (84, 84), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)


def stack_indices(t):
    # Repeat the reset frame until four observations are available.
    return np.maximum(np.asarray(t)[..., None] + np.arange(-3, 1), 0)


@torch.inference_mode()
def choose(net, stacks):
    return net(torch.from_numpy(stacks).float() / 255).argmax(dim=1).numpy()


def collect(net, mode, seed, path):
    env = ale_py.ALEInterface()
    env.setInt("random_seed", seed)
    env.setInt("frame_skip", 1)
    env.setInt("max_num_frames_per_episode", HORIZON * FRAME_SKIP)
    env.setFloat("repeat_action_probability", 0.)
    env.loadROM(str(ale_py.roms.get_rom_path("space_invaders")))
    env.setMode(mode)
    env.setDifficulty(0)
    env.reset_game()
    if [int(a) for a in env.getMinimalActionSet()] != ACTION_CODES:
        raise ValueError("DQN action columns do not match the ROM")
    frames = [preprocess(env.getScreenRGB())]
    actions, rewards = [], []
    lives = [env.lives()]
    while not env.game_over():
        t = len(actions)
        stack = np.stack([frames[i] for i in stack_indices(t)])
        action = int(choose(net, stack[None])[0])
        previous_rgb = env.getScreenRGB()
        reward = 0
        for _ in range(FRAME_SKIP):
            reward += env.act(ACTION_CODES[action])
            current_rgb = env.getScreenRGB()
            if env.game_over() or _ == FRAME_SKIP - 1:
                break
            previous_rgb = current_rgb
        frames.append(preprocess(np.maximum(previous_rgb, current_rgb)))
        actions.append(action)
        rewards.append(reward)
        lives.append(env.lives())
    if not env.game_over(with_truncation=False):
        raise RuntimeError("reached the frame limit before game over")
    np.savez_compressed(path, frames=np.stack(frames), actions=np.asarray(actions, np.int64),
                        rewards=np.asarray(rewards, np.int32), lives=np.asarray(lives),
                        mode=mode, difficulty=0, seed=seed, emulator_frames=env.getEpisodeFrameNumber(),
                        action_codes=ACTION_CODES, terminated=True, truncated=False)


def replay_and_specify(net, directory):
    with np.load(directory / "episode.npz") as episode:
        frames, actions, rewards = (episode[k] for k in ("frames", "actions", "rewards"))
        emulator_frames = int(episode["emulator_frames"])
        lives = episode["lives"]
    indices = stack_indices(np.arange(len(frames)))
    replay = np.concatenate([choose(net, frames[indices[i:min(i + 64, len(actions))]])
                             for i in range(0, len(actions), 64)])
    matched = int(np.sum(actions == replay))
    if matched != len(actions):
        raise ValueError(f"{matched}/{len(actions)} cached actions reproduced")
    # Shared visual representation, four time-ordered 7x7 block-mean frames.
    pooled = frames.reshape(-1, 7, 12, 7, 12).mean(axis=(2, 4)) / 255.
    features = pooled[indices].reshape(len(frames), -1)
    terminal = np.zeros(len(actions), dtype=bool)
    terminal[-1] = True
    ep = Episode(features[:-1], np.eye(len(ACTION_CODES))[actions], rewards, features[1:],
                 terminal, np.zeros_like(terminal))
    dim = features.shape[1] + len(ACTION_CODES)
    spec = specify([ep], np.zeros(dim), np.ones(dim), horizon=HORIZON, size=32,
                   iterations=10, bandwidth=1., gamma=1., seed=0)
    path = directory / "spec.npz"
    spec.save(path)
    restored = Specification.load(path)
    if not (np.isfinite(restored.points).all() and np.isfinite(restored.weights).all()):
        raise ValueError("nonfinite serialized RKME")
    return dict(raw_return=int(rewards.sum()), decisions=len(actions), emulator_frames=emulator_frames,
                start_lives=int(lives[0]), end_lives=int(lives[-1]), matched_actions=matched,
                game_over=True, truncated=False, rkme_shape=list(restored.points.shape),
                action_counts=np.bincount(actions, minlength=len(ACTION_CODES)).tolist()), restored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = load_dqn(args.checkpoint)
    rows, specs = {}, []
    for mode in (0, 1):
        name = f"m{mode}d0"
        directory = args.out / name
        directory.mkdir(parents=True, exist_ok=True)
        collect(net, mode, args.seed, directory / "episode.npz")
        rows[name], restored = replay_and_specify(net, directory)
        specs.append(restored)
        print(name, rows[name], flush=True)
    result = dict(checkpoint=str(args.checkpoint), seed=args.seed, policy="greedy",
                  sticky_probability=0, frame_skip=FRAME_SKIP, horizon=HORIZON,
                  reset="native, no scripted actions; continue through life loss",
                  action_codes=ACTION_CODES, gamma=1., feature="4x7x7 block means and 6-way one-hot",
                  bandwidth=1., modes=rows, rkme_distance=distance(*specs))
    write_json(args.out / "summary.json", result)


if __name__ == "__main__":
    main()
