"""Select mode-specific and fixed frozen policies on development games, compare on holdout."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from policy_learnware.data import read_json, write_json


MODES = {"space_invaders": (0, 1), "breakout": (0, 12)}


def protocols(game, dev_episodes, holdout_episodes):
    # Independent of training, source qualification and the previous ALE review panels.
    return {str(mode): {phase: list(range(start + mode * 1000, start + mode * 1000 + n))
                        for phase, start, n in (("dev", 810_000, dev_episodes),
                                                ("holdout", 910_000, holdout_episodes))}
            for mode in MODES[game]}


def play(net, game, mode, seeds):
    from policy_learnware.ale_env import make_env
    from policy_learnware.ale_train import greedy_actions

    rows = []
    for start in range(0, len(seeds), 8):
        group = seeds[start:start + 8]
        envs = [make_env(game, mode, seed) for seed in group]
        states = [env.reset() for env in envs]
        scores = [0] * len(group)
        lengths = [0] * len(group)
        active = list(range(len(envs)))
        while active:
            actions = greedy_actions(net, np.stack([states[i] for i in active])).tolist()
            running = []
            for i, action in zip(active, actions):
                states[i], reward, terminal, truncated = envs[i].step(action)
                scores[i] += int(reward)
                lengths[i] += 1
                if terminal or truncated:
                    rows.append(dict(seed=group[i], score=scores[i], decisions=lengths[i],
                                     truncated=bool(truncated)))
                else:
                    running.append(i)
            active = running
    return sorted(rows, key=lambda row: row["seed"])


def evaluate(candidate, game, panels, out):
    import cv2
    import torch
    from policy_learnware.ale_train import load_policy

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    name = candidate["id"]
    path = out / "cells" / f"{name}.json"
    setup = dict(game=game, candidate=candidate, panels=panels)
    cell = read_json(path) if path.exists() else dict(setup=setup, returns={})
    if cell["setup"] != setup:
        raise ValueError(f"Different policy or evaluation seeds already recorded at {path}")
    net = load_policy(candidate["path"], device="cpu")
    for mode, phases in panels.items():
        results = cell["returns"].setdefault(mode, {})
        for phase, seeds in phases.items():
            if phase not in results:
                results[phase] = play(net, game, int(mode), seeds)
                write_json(path, cell)
                print(f"{name} m{mode} {phase} {len(seeds)} episodes", flush=True)
    return cell


def summarize(cells, modes):
    cells = sorted(cells, key=lambda cell: cell["setup"]["candidate"]["id"])
    names = [cell["setup"]["candidate"]["id"] for cell in cells]
    def scores(phase):
        return np.array([[[r["score"] for r in cell["returns"][str(m)][phase]]
                          for cell in cells] for m in modes], dtype=float)

    dev, held = scores("dev").mean(axis=2), scores("holdout")
    fixed = int(dev.mean(axis=0).argmax())
    picks = dev.argmax(axis=1)
    # Resample paired holdout games within each independent mode, keeping selected IDs fixed.
    rng = np.random.default_rng(20261130)
    by_mode, bootstrap = {}, []
    selected = held[np.arange(len(modes)), picks]
    differences = selected - held[:, fixed]
    for i, m in enumerate(modes):
        delta = differences[i]
        sampled = rng.choice(delta, (5000, len(delta)), replace=True).mean(axis=1)
        bootstrap.append(sampled)
        by_mode[str(m)] = dict(selected=names[picks[i]], selected_return=float(selected[i].mean()),
                               fixed_return=float(held[i, fixed].mean()), gain=float(delta.mean()),
                               paired_95ci=np.quantile(sampled, [.025, .975]).tolist())
    matrix = {name: {str(m): dict(dev=float(dev[i, j]), holdout=float(held[i, j].mean()))
                     for i, m in enumerate(modes)} for j, name in enumerate(names)}
    return dict(fixed=names[fixed], by_mode=by_mode, candidate_means=matrix,
                equal_mode_mean=dict(selected_return=float(selected.mean()),
                                     fixed_return=float(held[:, fixed].mean()),
                                     gain=float(differences.mean()),
                                     paired_95ci=np.quantile(np.mean(bootstrap, axis=0),
                                                             [.025, .975]).tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", required=True, choices=MODES)
    parser.add_argument("--candidates", type=Path, required=True, help="JSON list of {id, mode, path}")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dev-episodes", type=int, default=16)
    parser.add_argument("--holdout-episodes", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    candidates = read_json(args.candidates)
    if not candidates or len({row["id"] for row in candidates}) != len(candidates):
        parser.error("supply a nonempty pool with distinct candidate IDs")
    for row in candidates:
        row["path"] = str((args.candidates.parent / row["path"]).resolve())
    modes = MODES[args.game]
    panels = protocols(args.game, args.dev_episodes, args.holdout_episodes)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(candidates)),
                             mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(evaluate, row, args.game, panels, args.out) for row in candidates]
        cells = [job.result() for job in as_completed(futures)]
    result = summarize(cells, modes)
    write_json(args.out / "summary.json", dict(game=args.game, candidates=candidates, panels=panels,
               score="greedy whole-game raw return", selection="development only, equal mode weights",
               ci="95% paired percentile bootstrap within mode, conditional on development winners",
               **result))
    print("held-out equal-mode comparison", result["equal_mode_mean"], flush=True)


if __name__ == "__main__":
    main()
