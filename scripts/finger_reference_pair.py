"""Independently qualify one external Finger actor and replace only the four user episodes."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from policy_learnware.data import read_json, write_json
from policy_learnware.judge_traces import JudgeTrace
from policy_learnware.policies import load_policy
from policy_learnware.target_judge import PairedEnvironment, request_panel


def qualify(actor, template, manifest, seed, episodes, threshold):
    used = {s for g in manifest["groups"] for key in ("query_resets", "effect_resets") for s in g[key]}
    rng = np.random.default_rng(seed)
    summaries = {}
    for source in (0, 1):
        sampler = dict(template["reset_sampler"], weights=[1 - source, source])
        seeds, returns = [], []
        while len(seeds) < episodes:
            n = min(16, episodes - len(seeds))
            resets = rng.integers(0, 2**32, n, dtype=np.uint32).tolist()
            if len(set(resets)) != n or used.intersection(resets):
                continue
            used.update(resets)
            panel = dict(template, reset_sampler=sampler, resets=resets, policy_seeds=resets)
            values = PairedEnvironment(panel).rollout(actor, panel)
            seeds.extend(resets)
            returns.extend(float(r.sum(dtype=float)) for r, _ in values)
        summaries[f"s{source}"] = dict(mean=float(np.mean(returns)), returns=returns, seeds=seeds)
    return dict(sources=summaries, threshold=threshold,
                qualified=all(s["mean"] >= threshold for s in summaries.values()))


def paired_request(catalog, manifest, users, archived, actor, out):
    name = archived["request"]
    if archived["task"] != "FingerTurnHard" or set(archived["pool"]) != set(catalog["policies"]):
        raise ValueError("ranking must use this FingerTurnHard pool")
    indices = archived.get("reference_episode_indices") or archived["episode_indices"]
    if len(set(indices)) != 4 or len(indices) != 4:
        raise ValueError("expected the four distinct original episode indices")
    entry = users["requests"][name]
    lookup = dict(zip(entry.get("reference_episode_indices", range(len(entry["episodes"]))), entry["episodes"]))
    weak = [Path(lookup[i]).resolve() for i in indices]
    group = next(g for g in manifest["groups"] if g["task_group"] == name)
    panel = dict(request_panel(catalog, manifest, name), resets=[group["query_resets"][i] for i in indices],
                 policy_seeds=[group["query_policy_seeds"][i] for i in indices])
    env = PairedEnvironment(panel)
    meta = []
    for i, path in enumerate(weak):
        with np.load(path, allow_pickle=False) as ep:
            if (int(ep["requested_reset"]) != panel["resets"][i] or int(ep["actual_reset"]) != env.actual_seeds[i]
                    or not np.allclose(ep["observations"][0], env.initial.obs[i], atol=1e-5, rtol=1e-5)):
                raise ValueError(f"replacement initial state differs from {path}")
        meta.append(dict(requested_reset=panel["resets"][i], actual_reset=env.actual_seeds[i],
                         policy_seed=panel["policy_seeds"][i]))
    trace = JudgeTrace(4, panel["horizon"])
    env.rollout(actor, panel, trace=trace)
    trace.publish(out, name, meta)
    base = dict(split=entry["split"], reference_episode_indices=indices)
    return (name, dict(base, episodes=list(map(str, weak))),
            dict(base, episodes=[str(out / name / f"episode_{i}.npz") for i in range(4)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--users", type=Path, required=True, help="archived requests for the original external reference")
    parser.add_argument("--ranking", type=Path, nargs="+", required=True, help="one archived four-log ranking per request")
    parser.add_argument("--actor", type=Path, required=True, help="pool-external deterministic TorchScript reference")
    parser.add_argument("--out", type=Path, required=True, help="new directory for this reference")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--qualification-episodes", type=int, default=64, help="independent resets per source")
    parser.add_argument("--threshold", type=float, default=876.96)
    args = parser.parse_args()
    if args.qualification_episodes < 1 or not np.isfinite(args.threshold):
        parser.error("invalid reference qualification budget or threshold")
    catalog, manifest, users = map(read_json, (args.catalog, args.manifest, args.users))
    rankings = list(map(read_json, args.ranking))
    if catalog["settings"]["task"] != "FingerTurnHard" or len({r["request"] for r in rankings}) != len(rankings):
        parser.error("provide one ranking for each distinct Finger request")
    weight = args.actor.resolve()
    if any(Path(v["policy"]["path"]).resolve() == weight for v in catalog["policies"].values() if "path" in v["policy"]):
        parser.error("select a reference from outside the candidate pool")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    actor = load_policy(dict(kind="frozen_torch", path=str(weight)))
    template = request_panel(catalog, manifest, rankings[0]["request"])
    qualification = qualify(actor, template, manifest, args.seed, args.qualification_episodes, args.threshold)
    write_json(out / "qualification.json", dict(actor=str(weight), **qualification))
    if not qualification["qualified"]:
        print("Reference below source threshold. See qualification.json.")
        return
    original, qualified = {}, {}
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp) / "queries"
        stage.mkdir()
        for ranking in rankings:
            name, old, new = paired_request(catalog, manifest, users, ranking, actor, stage)
            original[name] = old
            qualified[name] = dict(new, episodes=[str(out / "queries" / name / Path(p).name) for p in new["episodes"]])
        stage.rename(out / "queries")
    write_json(out / "original.json", dict(requests=original))
    write_json(out / "qualified.json", dict(requests=qualified))


if __name__ == "__main__":
    main()
