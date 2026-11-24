"""Independent paired target rollouts for continuous-control catalogs."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import read_json, write_json
from .expansion_env import source_feature
from .policies import load_policy


def request_panel(catalog, manifest, request):
    contract = manifest["task_contract"]
    group = next(g for g in manifest["groups"] if g["task_group"] == request)
    settings = catalog["settings"]
    if contract["task"] != settings["task"] or contract["horizon"] != settings["horizon"]:
        raise ValueError("catalog and target task/horizon differ")
    resets, policy_seeds = group["effect_resets"], group["effect_policy_seeds"]
    if len(set(resets)) != 8 or len(resets) != len(policy_seeds) or len(resets) != 8:
        raise ValueError("expected eight paired target resets and policy seeds")
    if set(resets).intersection(group["query_resets"]):
        raise ValueError("target judge and expert logs share a reset")
    return dict(task=contract["task"], request=request, config=contract["config"],
                horizon=contract["horizon"], action_dim=contract["action_dim"],
                reset_sampler=group["environment"]["reset_sampler"],
                resets=resets, policy_seeds=policy_seeds)


def _reset_measure(task, env, component):
    if (task, component.get("reset_feature")) in (
        ("ReacherEasy", "target_x_world_m"), ("FingerTurnHard", "target_z_minus_hinge_z_m")
    ):
        return source_feature(task, env)
    index = component["observation_index"]
    return lambda state: state.obs[index]


class PairedEnvironment:
    """Resolve archived scalar resets once, then step the eight initial states together."""

    def __init__(self, panel):
        import jax
        from mujoco_playground import registry

        cfg = registry.get_default_config(panel["task"])
        cfg.update(panel["config"])
        if cfg.action_repeat != 1:
            raise ValueError("target panel requires native single-step actions")
        env = registry.load(panel["task"], config=cfg)
        reset = jax.jit(env.reset)
        protocol = panel["reset_sampler"]
        if protocol["kind"] != "observation_rejection":
            raise ValueError(f"unsupported target reset: {protocol['kind']}")
        components = protocol["components"]
        measures = [_reset_measure(panel["task"], env, component) for component in components]
        states, actual_seeds = [], []
        for requested in panel["resets"]:
            # The archived sampler chooses the mixture component once, before rejection.
            choose_rng, reset_rng = [np.random.default_rng(child)
                                     for child in np.random.SeedSequence(requested).spawn(2)]
            source = choose_rng.choice(len(components), p=protocol["weights"])
            component = components[source]
            for _ in range(protocol["max_attempts"]):
                actual = int(reset_rng.integers(0, 2**32, dtype=np.uint32))
                state = reset(jax.random.PRNGKey(actual))
                obs = np.asarray(state.obs)
                if not np.isfinite(obs).all():
                    raise ValueError("nonfinite target reset")
                value = float(measures[source](state))
                if component["lower"] <= value < component["upper"]:
                    states.append(state)
                    actual_seeds.append(actual)
                    break
            else:
                raise ValueError(f"exhausted target reset attempts for {requested}")
        self.initial = jax.tree.map(lambda *x: np.stack(x), *states)
        self.step = jax.jit(jax.vmap(env.step))
        self.actual_seeds = actual_seeds

    def rollout(self, policy, panel):
        state = self.initial
        n, horizon = len(panel["resets"]), panel["horizon"]
        lengths = np.full(n, horizon)
        ended = np.zeros(n, dtype=bool)
        rewards = np.empty((n, horizon), dtype=np.float32)
        for t in range(horizon):
            obs = np.asarray(state.obs)
            # Mask only lanes that have already completed their actual episode.
            actions = np.asarray(policy(np.where(ended[:, None], 0., obs)), dtype=np.float32)
            if (actions.shape != (n, panel["action_dim"]) or not np.isfinite(actions).all()
                    or np.max(np.abs(actions)) > 1.00001):
                raise ValueError("invalid frozen target action")
            state = self.step(state, actions)
            reward = np.asarray(state.reward).reshape(n)
            if not np.isfinite(reward[~ended]).all() or not np.isfinite(np.asarray(state.obs)[~ended]).all():
                raise ValueError("nonfinite native target transition")
            rewards[:, t] = reward
            cutoff = np.asarray(state.info.get("truncation", state.info.get("truncated", False)), dtype=bool)
            if t + 1 < horizon and np.any(cutoff & ~ended):
                raise ValueError("target time limit precedes the evaluation horizon")
            terminal = np.asarray(state.done, dtype=bool).reshape(n) & ~cutoff
            lengths[terminal & ~ended] = t + 1
            ended |= terminal
            if ended.all():
                break
        return [(rewards[i, :lengths[i]], bool(ended[i])) for i in range(n)]


def episode_paths(directory):
    return [directory / f"episode_{i}.npz" for i in range(8)]


def write_cell(directory, episodes, panel, actual_seeds):
    # Publishing all eight files together makes interrupted candidate jobs resumable.
    with TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp) / "cell"
        stage.mkdir()
        for i, (path, (reward, terminal)) in enumerate(zip(episode_paths(stage), episodes, strict=True)):
            flags = np.zeros(len(reward), dtype=bool)
            flags[-1] = terminal
            np.savez_compressed(path, rewards=reward, terminated=flags,
                                requested_reset=panel["resets"][i], actual_reset=actual_seeds[i],
                                policy_seed=panel["policy_seeds"][i])
        try:
            stage.rename(directory)
        except OSError:
            if not all(p.is_file() for p in episode_paths(directory)):
                raise


def run(args):
    catalog = read_json(args.catalog)
    panel = request_panel(catalog, read_json(args.manifest), args.request)
    folder = args.out / args.request
    folder.mkdir(parents=True, exist_ok=True)
    names = sorted(catalog["policies"])
    stop = len(names) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(names):
        raise ValueError("invalid candidate shard")
    meta = dict(panel, catalog=str(args.catalog.resolve()), manifest=str(args.manifest.resolve()))
    meta_path = folder / "panel.json"
    if meta_path.exists() and read_json(meta_path) != meta:
        raise ValueError(f"output already contains a different target panel: {folder}")
    write_json(meta_path, meta)
    env = None
    for name in names[args.start:stop]:
        dest = folder / name
        if dest.is_dir() and all(p.is_file() for p in episode_paths(dest)):
            continue
        spec = catalog["policies"][name]["policy"]
        if not (spec["kind"] == "frozen_torch" or
                (spec["kind"] == "brax_checkpoint" and spec.get("deterministic") is True)):
            raise ValueError("this batched judge accepts deterministic production candidates only")
        if env is None:
            env = PairedEnvironment(panel)
        episodes = env.rollout(load_policy(spec), panel)
        write_cell(dest, episodes, panel, env.actual_seeds)
        mean = np.mean([r.sum(dtype=float) for r, _ in episodes])
        print(f"{args.request} {name} episodes={len(episodes)} mean_return={mean:.3f}", flush=True)


def index(args):
    cat = read_json(args.catalog)
    panels = {}
    for request in args.requests:
        folder = args.out / request
        meta = read_json(folder / "panel.json")
        if meta["catalog"] != str(args.catalog.resolve()) or meta["request"] != request:
            raise ValueError(f"wrong panel for {request}")
        cells = {}
        for name in sorted(cat["policies"]):
            paths = episode_paths(folder / name)
            if not all(p.is_file() for p in paths):
                raise FileNotFoundError(f"incomplete target panel: {request}/{name}")
            cells[name] = [str(p.resolve()) for p in paths]
        panels[request] = cells
    write_json(args.out / "truth.json", {"requests": panels})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    roll = modes.add_parser("run")
    roll.add_argument("--request", required=True)
    roll.add_argument("--manifest", type=Path, required=True)
    roll.add_argument("--start", type=int, default=0)
    roll.add_argument("--stop", type=int)
    collect = modes.add_parser("index")
    collect.add_argument("--requests", nargs="+", required=True)
    for p in (roll, collect):
        p.add_argument("--catalog", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "run":
        run(args)
    else:
        index(args)


if __name__ == "__main__":
    main()
