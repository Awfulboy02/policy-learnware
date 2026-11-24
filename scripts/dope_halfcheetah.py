"""Prepare a D4RL-v2 request and the eleven DOPE HalfCheetah candidates for the rank CLI."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from policy_learnware.data import write_json


def prepare(catalog, dataset, out, budget, seed):
    policies = {}
    for line in catalog.read_text().splitlines():
        row = json.loads(line)
        if row["task"] == "HalfCheetah-v2":
            sampler, = [s for s in row["payload_files"] if s.endswith(".sampler.onnx")]
            path = Path(row["payload_location"]) / sampler
            policies[row["policy_id"]] = {"policy": {"kind": "dope_onnx", "path": str(path)}}
    if len(policies) != 11:
        raise ValueError(f"expected 11 HalfCheetah candidates, found {len(policies)}")
    directory = out.resolve() / "episodes"
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    with h5py.File(dataset) as data:
        terminated = np.asarray(data["terminals"], dtype=bool).reshape(-1)
        timeout = np.asarray(data["timeouts"], dtype=bool).reshape(-1)
        stops = np.flatnonzero(terminated | timeout) + 1
        starts = np.r_[0, stops[:-1]]
        # Restrict the request to completed episodes for the 1,000-step HalfCheetah protocol.
        complete = np.flatnonzero((stops - starts == 1000) | terminated[stops - 1])
        chosen = np.random.default_rng(seed).choice(complete, budget, replace=False)
        for number in chosen:
            segment = slice(starts[number], stops[number])
            path = directory / f"episode-{number}.npz"
            np.savez_compressed(path, observations=data["observations"][segment],
                                actions=data["actions"][segment], rewards=data["rewards"][segment],
                                next_observations=data["next_observations"][segment],
                                terminated=terminated[segment], truncated=timeout[segment])
            paths.append(str(path))
    entry = {"episodes": paths, "split": "medium-replay-v2", "reference_episode_indices": chosen.tolist(),
             "dataset": str(dataset.resolve()), "selection_seed": seed, "complete_episodes": len(complete)}
    write_json(out / "requests.json", {"requests": {"medium-replay": entry}})
    settings = {"task": "HalfCheetah-v2", "horizon": 1000, "gamma": 0.995}
    write_json(out / "catalog.json", {"settings": settings, "policies": policies})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-jsonl", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    prepare(args.catalog_jsonl, args.dataset, args.out, args.budget, args.seed)
