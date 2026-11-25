"""Fit a project dynamics backbone on public D4RL episodes, holding out the request."""
import argparse
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from policy_learnware.data import Episode, read_json
from policy_learnware.dope import episode_bounds
from policy_learnware.source_models import BACKBONES, fit_dynamics


def load_training_episodes(bundle, *, limit=None, seed=0):
    """Load public D4RL training segments, excluding the whole request bank."""
    bundle = Path(bundle)
    settings = read_json(bundle / "catalog.json")["settings"]
    entries = list(read_json(bundle / "requests.json")["requests"].values())
    dataset = entries[0]["dataset"]
    held_out = sorted({i for entry in entries for i in entry["reference_episode_indices"]})
    manifest = read_json(bundle / "train.json") if (bundle / "train.json").exists() else None
    with h5py.File(dataset) as data:
        _, stops, _ = episode_bounds(data)
        if not len(stops) or stops[-1] < len(data["rewards"]):
            stops = np.append(stops, len(data["rewards"]))
        starts = np.r_[0, stops[:-1]]
        indices = np.setdiff1d(np.arange(len(stops)), held_out)
        if manifest is not None and (not np.array_equal(indices, manifest["training_indices"]) or
                                     sorted(manifest["held_out_episodes"]) != held_out):
            raise ValueError("training split and request bank disagree")
        if not len(indices):
            raise ValueError("no training episodes remain")
        if limit is not None:
            if not 1 <= limit <= len(indices):
                raise ValueError(f"episode limit must be between 1 and {len(indices)}")
            indices = np.sort(np.random.default_rng(seed).choice(indices, limit, replace=False))
        fields = [data[key] for key in
                  ("observations", "actions", "rewards", "next_observations", "terminals", "timeouts")]
        if len(indices) > len(stops) // 2:
            # Sequential decompression avoids re-reading the same HDF5 chunks for neighboring episodes.
            fields = [field[:] for field in fields]
        episodes = [Episode(*(field[starts[i]:stops[i]] for field in fields)) for i in indices]
    provenance = dict(dataset=dataset, split=entries[0]["split"], held_out_episodes=held_out,
                      training_indices=indices.tolist(), training_variant="public-log/local-backbone")
    return settings, episodes, provenance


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
    settings, episodes, provenance = load_training_episodes(args.bundle, limit=args.episodes, seed=args.seed)
    print(f"Fitting {args.backbone} on {len(episodes)} segments, seed {args.seed}, {args.steps} steps, {args.device}", flush=True)
    fit_dynamics(episodes, settings, args.out, args.backbone, span=args.span, steps=args.steps,
                 seed=args.seed, device=args.device, provenance=provenance, started=started)


if __name__ == "__main__":
    main()
