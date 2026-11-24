"""Calibrate raw scores, qualify one frozen checkpoint per run, and assess two-mode transfer."""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from policy_learnware.ale_env import ACTION_CODES, FRAME_SKIP, HORIZON, STICKY, SpaceInvaders
from policy_learnware.ale_train import greedy_actions, load_policy
from policy_learnware.data import Episode, read_json, write_json
from policy_learnware.pilot_transfer import summarize
from policy_learnware.rkme import specify


def panel(start, mode, count):
    return list(range(start + 1000 * mode, start + 1000 * mode + count))


def evaluate(net, mode, seeds, save=None):
    """Each seed starts a fresh ROM. Report whole-game raw score; optionally retain frame logs."""
    rows = []
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(seeds), 8):
        group = seeds[start:start + 8]
        envs = [SpaceInvaders(mode, s) for s in group]
        states = [env.reset() for env in envs]
        random_actors = [np.random.default_rng([seed, 73]) for seed in group]
        scores = [0] * len(group)
        lengths = [0] * len(group)
        active = list(range(len(group)))
        if save is not None:
            frames = [[state[-1].copy()] for state in states]
            actions = [[] for _ in group]
            rewards = [[] for _ in group]
            lives = [[env.ale.lives()] for env in envs]
        while active:
            if net is None:
                batch = [int(random_actors[i].integers(len(ACTION_CODES))) for i in active]
            else:
                batch = greedy_actions(net, np.stack([states[i] for i in active])).tolist()
            continuing = []
            for i, action in zip(active, batch):
                states[i], reward, term, trunc = envs[i].step(action)
                lengths[i] += 1
                scores[i] += int(reward)
                if save is not None:
                    frames[i].append(states[i][-1].copy())
                    actions[i].append(action)
                    rewards[i].append(reward)
                    lives[i].append(envs[i].ale.lives())
                if term or trunc:
                    row = dict(seed=group[i], score=scores[i], decisions=lengths[i],
                               terminated=bool(term), truncated=bool(trunc))
                    if save is not None:
                        path = save / f"ep-{group[i]}.npz"
                        np.savez_compressed(path, frames=np.stack(frames[i]),
                                            actions=np.asarray(actions[i], np.int64),
                                            rewards=np.asarray(rewards[i], np.int32),
                                            lives=np.asarray(lives[i], np.int32),
                                            emulator_frames=envs[i].ale.getEpisodeFrameNumber(),
                                            seed=group[i], mode=mode, difficulty=0, action_codes=ACTION_CODES,
                                            sticky_probability=STICKY, frame_skip=FRAME_SKIP,
                                            terminated=term, truncated=trunc)
                        row["episode"] = str(path)
                    rows.append(row)
                else:
                    continuing.append(i)
            active = continuing
    return sorted(rows, key=lambda r: r["seed"])


def mean_score(rows):
    return float(np.mean([r["score"] for r in rows]))


def calibrate(args):
    reference = load_policy(args.reference, device=args.device)
    by_mode = {}
    for mode in (0, 1):
        ref = evaluate(reference, mode, panel(10_000, mode, args.episodes))
        random = evaluate(None, mode, panel(20_000, mode, args.episodes))
        ref_mean, random_mean = mean_score(ref), mean_score(random)
        by_mode[str(mode)] = dict(reference=ref, random=random, reference_mean=ref_mean,
                                  random_mean=random_mean, floor=max(.90 * ref_mean, random_mean),
                                  reference_above_random=ref_mean > random_mean)
    write_json(args.out / "calibration.json", dict(reference=str(args.reference.resolve()),
               protocol=dict(game="SpaceInvaders", modes=[0, 1], difficulty=0, sticky=STICKY,
                             frame_skip=FRAME_SKIP, horizon=HORIZON, action_codes=ACTION_CODES,
                             reset="native", end="game over or frame cap", score="raw", gamma=1),
               fraction_of_reference=.90, by_mode=by_mode))
    print("calibrated source floors", {k: v["floor"] for k, v in by_mode.items()}, flush=True)


def verify_and_specify(net, logs, destination):
    episodes = []
    matched = 0
    for row in logs:
        with np.load(row["episode"]) as data:
            frames, actions, rewards = (data[key] for key in ("frames", "actions", "rewards"))
        indices = np.maximum(np.arange(len(frames))[:, None] + np.arange(-3, 1), 0)
        for i in range(0, len(actions), 64):
            part = actions[i:i + 64]
            actual = greedy_actions(net, frames[indices[i:i + len(part)]]).cpu().numpy()
            if not np.array_equal(actual, part):
                raise ValueError(f"action replay differs from saved policy on {row['episode']}")
            matched += len(part)
        pooled = frames.reshape(-1, 7, 12, 7, 12).mean(axis=(2, 4)) / 255.
        features = pooled[indices].reshape(len(frames), -1)
        term = np.zeros(len(actions), dtype=bool)
        trunc = np.zeros_like(term)
        term[-1], trunc[-1] = row["terminated"], row["truncated"]
        episodes.append(Episode(features[:-1], np.eye(len(ACTION_CODES))[actions], rewards,
                                features[1:], term, trunc))
    dim = episodes[0].obs.shape[1] + len(ACTION_CODES)
    spec = specify(episodes, np.zeros(dim), np.ones(dim), horizon=HORIZON, size=32,
                   gamma=1., bandwidth=1., iterations=10, seed=0)
    if not np.isfinite(spec.points).all() or not np.isfinite(spec.weights).all():
        raise ValueError("nonfinite source RKME")
    spec.save(destination)
    return matched


def qualify(args):
    name = f"{args.algorithm}-m{args.mode}-r{args.seed}"
    dest = args.out / "assets" / name
    calibration = read_json(args.out / "calibration.json")["by_mode"][str(args.mode)]
    checkpoints = sorted(args.run.glob("checkpoint-*.pt"), key=lambda p: int(p.stem.split("-")[-1]))
    if not checkpoints:
        raise ValueError(f"no training checkpoints in {args.run}")
    selections = {}
    for path in checkpoints:
        net = load_policy(path, device=args.device)
        selections[str(path)] = evaluate(net, args.mode, panel(30_000, args.mode, args.selection_episodes))
    winner = max(checkpoints, key=lambda p: mean_score(selections[str(p)]))
    net = load_policy(winner, device=args.device)
    review = evaluate(net, args.mode, panel(40_000, args.mode, args.verification_episodes))
    mean = mean_score(review)
    if not calibration["reference_above_random"]:
        status = "reference_inconclusive"
    elif mean >= calibration["floor"] and mean > calibration["random_mean"]:
        status = "qualified"
    else:
        status = "below_floor"
    result = dict(candidate=name, mode=args.mode, algorithm=args.algorithm, seed=args.seed,
                  selection=selections, checkpoint=str(winner), qualification=dict(status=status,
                  passed=status == "qualified", episodes=review, mean_return=mean, floor=calibration["floor"]))
    if status == "qualified":
        dest.mkdir(parents=True, exist_ok=True)
        frozen = dest / "policy.pt"
        shutil.copyfile(winner, frozen)
        net = load_policy(frozen, device=args.device)
        logs = evaluate(net, args.mode, panel(50_000, args.mode, args.source_episodes), dest / "episodes")
        spec_path = dest / "spec.npz"
        result.update(policy=str(frozen), source_episodes=logs, specification=str(spec_path),
                      replayed_actions=verify_and_specify(net, logs, spec_path))
    write_json(dest / "result.json", result)
    print(name, status, "review", mean, "floor", calibration["floor"], flush=True)


def judge(args):
    results = [read_json(path) for path in sorted((args.out / "assets").glob("*/result.json"))]
    qualified = [r for r in results if r["qualification"]["passed"]]
    seeds = {str(m): panel(60_000, m, args.dev_episodes) + panel(70_000, m, args.report_episodes)
             for m in (0, 1)}
    names, cells = [], []
    for row in qualified:
        name, path = row["candidate"], args.out / "judge" / (row["candidate"] + ".json")
        if path.is_file():
            cell = read_json(path)
            if cell["policy"] != row["policy"] or cell["seeds"] != seeds:
                raise ValueError(f"different policy or judge panel already at {path}")
        else:
            net = load_policy(row["policy"], device=args.device)
            by_mode = {m: evaluate(net, int(m), s) for m, s in seeds.items()}
            cell = dict(candidate=name, policy=row["policy"], seeds=seeds, by_mode=by_mode)
            write_json(path, cell)
        cells.append(cell)
        names.append(name)
    returns = np.array([[[e["score"] for e in c["by_mode"][str(m)]] for c in cells] for m in (0, 1)])
    result = summarize(names, returns, n_select=args.dev_episodes)
    source_counts = [sum(r["mode"] == m for r in qualified) for m in (0, 1)]
    if names and not all(source_counts):
        result["status"] = "single_source_pool"
    pure = {}
    for mode in range(2) if names else ():
        dev = returns[mode, :, :args.dev_episodes].mean(axis=1)
        holdout = returns[mode, :, args.dev_episodes:].mean(axis=1)
        picked = int(np.argmax(dev))
        pure[str(mode)] = dict(selected=names[picked], selected_return=float(holdout[picked]),
                              fixed_return=float(holdout[names.index(result["best_fixed_policy"])]),
                              uniform_return=float(holdout.mean()))
    write_json(args.out / "transfer.json", dict(attempted=len(results), qualified=names,
               qualified_per_mode=source_counts, pure_requests=pure, dev_episodes=args.dev_episodes,
               report_episodes=args.report_episodes, **result))
    print("transfer", result["status"], source_counts, result["equal_request_mean"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True)
    common.add_argument("--device", default="cpu")
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate", parents=[common])
    cal.add_argument("--reference", type=Path, required=True)
    cal.add_argument("--episodes", type=int, default=16)
    qual = sub.add_parser("qualify", parents=[common])
    qual.add_argument("--algorithm", choices=("c51", "dqn"), required=True)
    qual.add_argument("--seed", type=int, required=True)
    qual.add_argument("--mode", type=int, choices=(0, 1), required=True)
    qual.add_argument("--run", type=Path, required=True)
    qual.add_argument("--selection-episodes", type=int, default=4)
    qual.add_argument("--verification-episodes", type=int, default=16)
    qual.add_argument("--source-episodes", type=int, default=4)
    check = sub.add_parser("judge", parents=[common])
    check.add_argument("--dev-episodes", type=int, default=16)
    check.add_argument("--report-episodes", type=int, default=32)
    args = parser.parse_args()
    args.out = args.out.resolve()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if args.command == "qualify":
        args.run = args.run.resolve()
        qualify(args)
    elif args.command == "calibrate":
        calibrate(args)
    else:
        judge(args)


if __name__ == "__main__":
    main()
