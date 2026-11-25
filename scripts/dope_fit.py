"""Fit a project dynamics backbone on public D4RL episodes, holding out the request."""
import argparse
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from policy_learnware.data import Episode, read_json
from policy_learnware.dope import episode_bounds
from policy_learnware.source_models import BACKBONES, fit_dynamics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="directory produced by dope_benchmark.py prepare")
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--span", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--episodes", type=int, help="sample a smaller training set for a pilot")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    settings = read_json(args.bundle / "catalog.json")["settings"]
    entry, = read_json(args.bundle / "requests.json")["requests"].values()
    held_out = entry["reference_episode_indices"]
    with h5py.File(entry["dataset"]) as data:
        _, stops, _ = episode_bounds(data)
        # Short replay fragments still contain training transitions. Keep the open tail as
        # a separate sequence so no model window ever crosses a reset or a buffer boundary.
        if not len(stops) or stops[-1] < len(data["rewards"]):
            stops = np.append(stops, len(data["rewards"]))
        starts = np.r_[0, stops[:-1]]
        indices = np.setdiff1d(np.arange(len(stops)), held_out)
        if not len(indices):
            parser.error("reserve fewer request episodes so there are training episodes left")
        if args.episodes is not None:
            if not 1 <= args.episodes <= len(indices):
                parser.error(f"--episodes must be between 1 and {len(indices)}")
            indices = np.sort(np.random.default_rng(args.seed).choice(indices, args.episodes, replace=False))
        fields = [data[key] for key in
                  ("observations", "actions", "rewards", "next_observations", "terminals", "timeouts")]
        episodes = [Episode(*(field[starts[i]:stops[i]] for field in fields)) for i in indices]
    # Replay and medium-expert logs mix behaviors. Their trajectories have no candidate IDs.
    provenance = dict(dataset=entry["dataset"], split=entry["split"], held_out_episodes=held_out,
                      training_indices=indices.tolist(), training_variant="public-log/local-backbone")
    fit_dynamics(episodes, settings, args.out, args.backbone, span=args.span, steps=args.steps,
                 seed=args.seed, device=args.device, provenance=provenance, started=started)


if __name__ == "__main__":
    main()
