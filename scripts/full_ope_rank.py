"""Full-pool OPE for one request per CPU process, with separate judge scoring."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import socket
import time

import numpy as np

from policy_learnware.data import read_json, write_json
from policy_learnware.evaluation import read_episode_returns, score_returns
from policy_learnware.pipeline import rank


def run_rank(root, plan, task, request, method):
    panel = root / "panels" / task / request
    progress_file = root / "progress/rank" / task / request / f"{method}.json"
    host = socket.gethostname()
    started = time.time()

    def progress(done, total, candidate=None):
        if done <= 1 or done % 5 == 0 or done == total:
            write_json(progress_file, dict(host=host, pid=os.getpid(), started_unix=started,
                                           updated_unix=time.time(), completed=done, total=total, candidate=candidate))

    progress(0, plan["pool_size"])
    cpu_start, start = time.process_time(), time.perf_counter()
    run = rank(panel/"catalog.json", panel/"requests.json", request, k=plan["pool_size"],
               method=method, retrieval="all", budget=plan["user_budget"], steps=plan["steps"],
               folds=plan["folds"], seed=plan["seed"], gamma=plan["gamma"], device="cpu",
               progress=progress)
    run["seconds"]["request_call"] = time.perf_counter() - start
    run["seconds"]["process_cpu"] = time.process_time() - cpu_start
    run["timing_host"] = host
    run["cpu_affinity"] = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if len(run["pool"]) != plan["pool_size"] or run["horizon"] != plan["horizon"]:
        raise ValueError(f"rank does not match the campaign pool or horizon: {request}, {method}")
    write_json(root / "rankings" / task / request / f"{method}.json", run)


def score_request(root, plan, task, request):
    folder = root / "rankings" / task / request
    truth = root / "panels" / task / request / "judge/truth.json"
    rows = paired = None
    for method in plan["methods"]:
        run = read_json(folder / f"{method}.json")
        key = (run["request"], run["pool"], run["episode_indices"], run["gamma"], run["horizon"])
        if rows is None:
            rows = read_episode_returns(run, truth)
            if any(len(rows[name]) != plan["judge_episodes"] for name in run["pool"]):
                raise ValueError(f"incomplete judge panel: {request}")
            paired = key
        elif key != paired:
            raise ValueError(f"unpaired evaluation inputs: {task}/{request}/{method}")
        result = score_returns(run, rows)
        means = result.pop("mean_returns")
        result["oracle_return"] = max(means[name] for name in run["pool"])
        del result["episode_returns"]
        max_return = float(np.sum(run["gamma"] ** np.arange(run["horizon"])))
        result["outside_range"] = sum(v is not None and not 0 <= v <= max_return
                                      for v in run["estimates"].values())
        result["cpu_seconds"] = run["seconds"]["process_cpu"]
        write_json(root / "scores" / task / request / f"{method}.json", result)


def group(rows):
    chosen = [r for r in rows if r["selected"] is not None]
    seconds = [r["request_seconds"] for r in rows]
    finite = sum(r["n_finite"] for r in rows)
    return dict(requests=len(rows), returned=len(chosen),
                mean_return=float(np.mean([r["chosen_return"] for r in chosen])) if chosen else None,
                mean_regret=float(np.mean([r["total_regret"] for r in chosen])) if chosen else None,
                wall_seconds_mean=float(np.mean(seconds)),
                wall_seconds_p50=float(np.percentile(seconds, 50)),
                wall_seconds_p95=float(np.percentile(seconds, 95)),
                cpu_seconds_sum=sum(r["cpu_seconds"] for r in rows),
                candidate_estimates=sum(r["n_estimates"] for r in rows), finite_estimates=finite,
                finite_outside_range=sum(r["outside_range"] for r in rows),
                finite_mae=(sum((r["n_finite"]/finite) * r["finite_mae"] for r in rows if r["n_finite"])
                            if finite else None))


def summary(root, plan):
    by_task, pooled = {}, defaultdict(list)
    count = 0
    for task, config in plan["tasks"].items():
        groups = defaultdict(list)
        for request in config["requests"]:
            for method in plan["methods"]:
                path = root / "scores" / task / request["id"] / f"{method}.json"
                if path.is_file():
                    row = read_json(path)
                    groups[method].append(row)
                    pooled[method].append(row)
                    count += 1
        by_task[task] = {m: group(rs) for m, rs in groups.items()}
    expected = sum(len(t["requests"]) for t in plan["tasks"].values()) * len(plan["methods"])
    result = dict(scored=count, expected=expected, complete=count == expected,
                  by_task=by_task, pooled={m: group(rs) for m, rs in pooled.items()},
                  metrics="Return and regret are paired judge means, averaged across requests with a selection. "
                          "Timing includes all completed ranks, including abstentions. Each rank runs all candidates "
                          "serially in one fresh worker subprocess. Wall time covers the rank call including "
                          "model loading, density calculation and progress writes. Queue delay, process startup, "
                          "result serialization, benchmark construction and independent judging are excluded.")
    write_json(root / "summary.json", result)
    print(f"scored {count}/{expected} request-method pairs", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    sub = p.add_subparsers(dest="op", required=True)
    r = sub.add_parser("rank")
    s = sub.add_parser("score")
    for mode in (r, s):
        mode.add_argument("--task", required=True)
        mode.add_argument("--request", required=True)
    r.add_argument("--method", required=True)
    sub.add_parser("summary")
    args = p.parse_args()
    plan = read_json(args.root / "manifest.json")
    if args.op == "rank":
        run_rank(args.root, plan, args.task, args.request, args.method)
    elif args.op == "score":
        score_request(args.root, plan, args.task, args.request)
    else:
        summary(args.root, plan)


if __name__ == "__main__":
    main()
