"""Prepare a fixed, expanded-permission DMC benchmark, then judge its stochastic policies."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import target_judge
from .data import read_json, write_json
from .policies import load_policy


def execution(catalog, name, scale):
    base = catalog["policies"][name]["policy"]
    if base["kind"] not in {"frozen_torch", "brax_checkpoint"}:
        raise ValueError("the logger and candidate centres must be deterministic production policies")
    return {"kind": "bounded_laplace", "base": base, "scale": scale}


def log_episodes(folder, panel, policy):
    folder.mkdir()
    env = target_judge.PairedEnvironment(panel)
    transitions = []

    def record(obs, action, nxt, log_prob):
        transitions.append((obs, action, nxt, log_prob))

    episodes = env.rollout(policy, panel, record=record)
    fields = [np.stack(series, axis=1) for series in zip(*transitions)]
    names = ("observations", "actions", "next_observations", "behavior_log_prob")
    paths = []
    for i, (reward, terminal) in enumerate(episodes):
        n = len(reward)
        done = np.zeros(n, dtype=bool)
        done[-1] = terminal
        trunc = np.zeros(n, dtype=bool)
        trunc[-1] = not terminal
        path = folder / f"episode_{i}.npz"
        np.savez_compressed(path, **{k: v[i, :n] for k, v in zip(names, fields)},
                            rewards=reward, terminated=done, truncated=trunc,
                            requested_reset=panel["resets"][i], actual_reset=env.actual_seeds[i],
                            policy_seed=panel["policy_seeds"][i])
        paths.append(path.name)
    return paths


def prepare(args):
    source = read_json(args.catalog)
    requests = read_json(args.requests)["requests"]
    manifest = read_json(args.manifest)
    names = sorted(source["policies"]) if args.candidates is None else args.candidates
    entries = {}
    for name in names:
        key = f"{name}--bounded-laplace-{float(args.scale)}"
        entries[key] = dict(parent_policy=name, policy=execution(source, name, args.scale),
                            stratum=source["policies"][name].get("stratum"))
    parent_h = source["settings"]["horizon"]
    horizon = parent_h if args.horizon is None else args.horizon
    if not 1 <= horizon <= parent_h:
        raise ValueError("horizon must lie within the original task horizon")
    cat = dict(settings=dict(source["settings"], horizon=horizon), policies=entries,
               parent_horizon=parent_h, parent_catalog=str(args.catalog.resolve()),
               execution="bounded_laplace", source_qualification="unmeasured")
    scale = args.scale if args.behavior_scale is None else args.behavior_scale
    behavior = execution(source, args.logger, scale)
    actor = load_policy(behavior)
    result = {}
    dest = args.out.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(f"use a new output directory for preparation: {dest}")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "panel"
        stage.mkdir()
        for query in args.request:
            panel = target_judge.request_panel(cat, manifest, query)
            group = next(g for g in manifest["groups"] if g["task_group"] == query)
            resets = group["query_resets"][:args.episodes]
            if len(resets) != args.episodes or not resets:
                raise ValueError(f"{query} has too few archived query resets")
            # Use independent action noise while keeping the original query reset distribution.
            panel["policy_seeds"] = [
                int(np.random.SeedSequence([args.seed, reset]).generate_state(1)[0])
                for reset in resets]
            panel["resets"] = resets
            paths = log_episodes(stage/query, panel, actor)
            # Same resets and dynamics, and everywhere-positive bounded action densities
            # on a common compact action space, imply population domination for finite H.
            result[query] = dict(split=requests[query]["split"], behavior_policy=behavior,
                                 behavior_parent=args.logger, common_support=True, occupancy_coverage=True,
                                 episodes=[str(dest/query/p) for p in paths])
        write_json(stage/"catalog.json", cat)
        write_json(stage/"requests.json", {"requests": result})
        stage.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("catalog", "manifest", "requests", "out"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--request", nargs="+", required=True)
    p.add_argument("--candidates", nargs="+", help="parent policy IDs; default: all")
    p.add_argument("--logger", required=True, help="frozen reference policy for behavior data")
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--scale", type=float, default=.35)
    p.add_argument("--behavior-scale", type=float)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--horizon", type=int)
    p.add_argument("--prepare-only", action="store_true", help="judge later via target_judge run/index")
    args = p.parse_args()
    prepare(args)
    if not args.prepare_only:
        for query in args.request:
            target_judge.run(argparse.Namespace(manifest=args.manifest, catalog=args.out/"catalog.json",
                                 out=args.out/"judge", request=query, start=0, stop=None))
        target_judge.index(argparse.Namespace(catalog=args.out/"catalog.json", requests=args.request,
                                             out=args.out/"judge"))


if __name__ == "__main__":
    main()
