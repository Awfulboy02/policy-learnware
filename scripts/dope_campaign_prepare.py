"""Seed-disjoint DOPE source rollouts, reduced catalogs and ten four-episode requests."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from policy_learnware.dope import DopePolicy, SPLITS, TASKS, candidate_specs, episode_bounds, prepare_request


def settings(task, protocol):
    return dict(task=TASKS[task], horizon=1000, gamma=.995, dope_protocol=protocol)


def split_inputs(root, bench, task, split):
    import h5py
    from policy_learnware.data import write_json
    base = root / "bundles" / task / split
    dataset = bench / "logs" / f"{task}_{split.replace('-', '_')}-v2.hdf5"
    seed = 42000 + 10 * list(TASKS).index(task) + SPLITS.index(split)
    entry = prepare_request(dataset, base / "episodes", 40, seed, split)
    heldout = entry["reference_episode_indices"]
    with h5py.File(dataset) as data:
        _, stops, _ = episode_bounds(data)
        count = len(stops) + int(stops[-1] < len(data["rewards"]))
    train = dict(dataset=str(dataset.resolve()), split=entry["split"], held_out_episodes=heldout,
                 training_indices=sorted(set(range(count)).difference(heldout)))
    for protocol in ("google", "adm-v2"):
        bundle = base / protocol
        requests = {}
        for j in range(10):
            section = slice(4*j, 4*j + 4)
            requests[f"q{j:02}"] = {**entry, "episodes": entry["episodes"][section],
                                     "reference_episode_indices": heldout[section]}
        write_json(bundle / "train.json", train)
        write_json(bundle / "requests.json", {"requests": requests})
        if protocol == "google":
            policies = candidate_specs(bench / "catalog.jsonl", task, protocol)
            write_json(bundle / "catalog.json", dict(settings=settings(task, protocol), policies=policies))
    print(task, split, len(train["training_indices"]), "training segments, 40 held out", flush=True)


def source_rollouts(root, bench, task, protocol):
    # Keep this command usable in the legacy Python/Gym simulator environment.
    import gym
    directory = root / "sources" / task / protocol
    rows = candidate_specs(bench / "catalog.jsonl", task, protocol)
    seeds = list(range(184001, 184017))
    envs = [gym.make(TASKS[task]) for _ in seeds]
    try:
        for name, row in rows.items():
            directory.joinpath(name).mkdir(parents=True, exist_ok=True)
            paths = [directory / name / f"s{seed}.npz" for seed in seeds]
            row["episodes"] = [str(p) for p in paths]
            if all(p.is_file() for p in paths):
                continue
            actor = DopePolicy(row["policy"]["path"], [184080, int(name.split("-")[-1])], protocol)
            for env, seed in zip(envs, seeds):
                env.seed(seed)
            obs = np.stack([env.reset() for env in envs])
            trajectories = [[] for _ in seeds]
            active = list(range(len(envs)))
            while active:
                survivors = []
                for i, action in zip(active, actor(obs[active])):
                    nxt, reward, done, info = envs[i].step(action)
                    timeout = bool(info.get("TimeLimit.truncated", False))
                    trajectories[i].append((obs[i].copy(), action.copy(), reward, nxt.copy(),
                                            done and not timeout, timeout))
                    obs[i] = nxt
                    if not done:
                        survivors.append(i)
                active = survivors
            fields = ("observations", "actions", "rewards", "next_observations", "terminated", "truncated")
            for path, trajectory in zip(paths, trajectories):
                pending = path.with_suffix(".partial.npz")
                values = [np.asarray(v, dtype=np.float32 if n<4 else bool) for n,v in enumerate(zip(*trajectory))]
                np.savez_compressed(pending, **dict(zip(fields, values)))
                pending.replace(path)
            print(task, protocol, name, sum(map(len, trajectories)), flush=True)
    finally:
        for env in envs:
            env.close()
    manifest = directory / "source.json"
    pending = manifest.with_suffix(".partial")
    pending.write_text(json.dumps(dict(policies=rows, reset_seeds=seeds, policy_protocol=protocol)))
    pending.replace(manifest)


def build_specs(root, task, protocol):
    from policy_learnware.data import read_json, write_json, load_episode
    from policy_learnware.pipeline import build_catalog
    from policy_learnware.rkme import fit_normalizer
    directory = root / "sources" / task / protocol
    source = directory / "source.json"
    published = directory / "public"
    if not (published / "catalog.json").exists():
        policies = read_json(source)["policies"]
        mean, scale = fit_normalizer(load_episode(p) for row in policies.values() for p in row["episodes"])
        cfg = dict(settings(task, protocol), mean=mean.tolist(), scale=scale.tolist(),
                   bandwidth=float(np.sqrt(len(mean))))
        write_json(directory / "settings.json", cfg)
        build_catalog(source, directory / "settings.json", published, size=32, iterations=10)
    catalog = read_json(published / "catalog.json")
    for split in SPLITS:
        bundle = root / "bundles" / task / split / protocol
        rows = {name: dict(row, spec=os.path.relpath(published / row["spec"], bundle))
                for name, row in catalog["policies"].items()}
        write_json(bundle / "catalog.json", dict(catalog, policies=rows))
    print(task, protocol, len(catalog["policies"]), "source specifications ready", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("split", "source", "specify"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--task", choices=tuple(TASKS), required=True)
    p.add_argument("--split", choices=SPLITS, default="medium-replay")
    p.add_argument("--protocol", choices=("google", "adm-v2"), default="adm-v2")
    args = p.parse_args()
    root, bench = args.root.resolve(), args.bench.resolve()
    if args.stage == "split":
        split_inputs(root, bench, args.task, args.split)
    elif args.stage == "source":
        source_rollouts(root, bench, args.task, args.protocol)
    else:
        build_specs(root, args.task, args.protocol)


if __name__ == "__main__":
    main()
