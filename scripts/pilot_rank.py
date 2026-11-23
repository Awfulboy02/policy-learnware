"""Run the development k sweep and score saved rankings against independent rollouts."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from policy_learnware.data import read_json, write_json
from policy_learnware.evaluation import read_episode_returns, score_returns


def settings(size):
    yield "rkme", "rkme", 1
    for k in (1, 2, 4, 8):
        if k < size:
            for retrieval in ("rkme", "random"):
                for method in ("fqe", "am"):
                    yield retrieval, method, k
    for method in ("fqe", "am"):
        yield "all", method, size


def name(retrieval, method, k):
    return "raw-rkme" if method == "rkme" else f"{retrieval}-{method}-k{k}"


def report(path, state, **details):
    write_json(path, dict(state=state, updated=datetime.now(timezone.utc).isoformat(), **details))


def run_setting(args):
    from policy_learnware.pipeline import rank

    retrieval, method, k = args.one
    label = name(retrieval, method, k)

    def progress(done, total, candidate):
        # The first candidate confirms loading. Limit shared-FS writes for large pools.
        if done == 1 or done % 10 == 0 or done == total:
            report(args.progress, "running", setting=label, candidate_done=done,
                   candidate_total=total, last_candidate=candidate)

    start = perf_counter()
    run = rank(args.catalog, args.requests, args.request, method=method, retrieval=retrieval,
               k=int(k), seed=args.seed, budget=args.budget, steps=args.steps, device=args.device,
               progress=progress, nested_random=True)
    run["seconds"]["request_call"] = perf_counter() - start
    run["timing_host"] = socket.gethostname()
    run["cpu_affinity"] = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    run["omp_threads"] = os.environ.get("OMP_NUM_THREADS")
    run["visible_gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    run["jax_platforms"] = os.environ.get("JAX_PLATFORMS")
    write_json(args.pending, run)


def run_request(args):
    catalog = read_json(args.catalog)
    task = catalog["settings"]["task"]
    size = len(catalog["policies"])
    entry = read_json(args.requests)["requests"][args.request]
    if entry["split"] != "development":
        raise ValueError(f"{args.request} is not a development request")
    progress = args.out / "progress/rank" / task / f"{args.request}.json"
    dest = args.out / "rankings" / task / args.request
    dest.mkdir(parents=True, exist_ok=True)
    comparisons = list(settings(size))
    # Vary measurement order by request so shared caches and load do not track k.
    order = np.random.default_rng([args.seed, *args.request.encode("utf-8"), 19]).permutation(len(comparisons))
    for i in order:
        retrieval, method, k = comparisons[i]
        label = name(retrieval, method, k)
        target = dest / f"{label}.json"
        if target.is_file():
            saved = read_json(target)
            if (saved["seed"] != args.seed or saved["device"] != args.device or
                    len(saved["episode_indices"]) != args.budget or
                    (method != "rkme" and saved["steps"] != args.steps)):
                raise ValueError(f"changed settings during resume: {target}")
            continue
        report(progress, "running", setting=label, candidate_done=0, candidate_total=k)
        # A fresh interpreter per measured request prevents framework startup/JIT
        # in one method from being hidden in a preceding method's measurement.
        with TemporaryDirectory(dir=dest) as tmp:
            pending = Path(tmp) / "rank.json"
            cmd = [sys.executable, __file__, *sys.argv[1:], "--one", retrieval, method, str(k),
                   "--pending", str(pending), "--progress", str(progress)]
            started = perf_counter()
            try:
                subprocess.run(cmd, check=True)
                wall = perf_counter() - started
                result = read_json(pending)
                result["seconds"]["fresh_process"] = wall
                write_json(target, result)
            except Exception as exc:
                report(progress, "error", setting=label, error=str(exc))
                raise
    report(progress, "done", settings=len(list(settings(size))))


def score_request(args):
    dest = args.out / "rankings" / args.task / args.request
    raw = read_json(dest / "raw-rkme.json")
    rows = read_episode_returns(raw, args.truth)
    for retrieval, method, k in settings(len(raw["pool"])):
        label = name(retrieval, method, k)
        run = read_json(dest / f"{label}.json")
        if (run["pool"] != raw["pool"] or run["episode_indices"] != raw["episode_indices"] or
                run["horizon"] != raw["horizon"] or run["gamma"] != raw["gamma"]):
            raise ValueError(f"unpaired request ranking: {dest}/{label}")
        result = score_returns(run, rows)
        # Detailed judge outcomes live in the truth panel; summary needs only paired comparisons.
        values = result.pop("mean_returns")
        result.pop("episode_returns")
        oracle = max(values[n] for n in run["pool"])
        result["oracle_return"] = oracle
        result["hit_at_k"] = any(values[n] == oracle for n in run["shortlist"])
        estimates = list(run["estimates"].values())
        result["n_estimates"] = len(estimates)
        result["nonfinite"] = sum(v is None for v in estimates)
        max_return = float(np.sum(run["gamma"] ** np.arange(run["horizon"])))
        result["outside_return_range"] = sum(v is not None and not 0 <= v <= max_return
                                             for v in estimates)
        result["request_seconds"] = run["seconds"]["request_call"]
        result["fresh_process_seconds"] = run["seconds"]["fresh_process"]
        result["timing_host"] = run["timing_host"]
        result["label"] = label
        write_json(args.out / "scores" / args.task / args.request / f"{label}.json", result)


def group_summary(rows):
    out = {"requests": len(rows), "selected": sum(r["selected"] is not None for r in rows)}
    for field in ("chosen_return", "recall_loss", "rerank_loss", "total_regret", "hit_at_k"):
        valid = [r[field] for r in rows if r[field] is not None]
        out[field] = float(np.mean(valid)) if valid else None
    for field in ("request_seconds", "fresh_process_seconds"):
        out[field] = dict(zip(("p50", "p95"), np.percentile([r[field] for r in rows], [50, 95]).tolist()))
    for field in ("n_estimates", "nonfinite", "outside_return_range"):
        out[field] = sum(r[field] for r in rows)
    return out


def summarize_round(args):
    by_task, pooled = defaultdict(list), defaultdict(list)
    for path in sorted((args.out / "scores").glob("*/*/*.json")):
        row = read_json(path)
        by_task[(row["setting"]["task"], row["label"])].append(row)
        pooled[row["label"]].append(row)
    if not pooled:
        raise ValueError("no scored requests")
    task_results = defaultdict(dict)
    for (task, label), rows in by_task.items():
        task_results[task][label] = group_summary(rows)
    write_json(args.out / "summary.json", {
        "tasks": task_results, "pooled_requests": {k: group_summary(v) for k, v in pooled.items()},
        "timing": "Independent fresh interpreter for every setting. request_seconds measures the "
                  "rank call including metadata, estimates and progress writes. fresh_process_seconds "
                  "also includes Python startup, imports and intermediate result serialization. "
                  "Shared-filesystem caches are uncontrolled. No simulated network latency.",
        "full_pool": "At k=N both retrieval families expose every candidate. The measured endpoint "
                     "is direct all-candidate FQE/AM. No RKME/random retrieval time at k=N is imputed.",
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("rank")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--catalog", type=Path, required=True)
    r.add_argument("--requests", type=Path, required=True)
    r.add_argument("--request", required=True)
    r.add_argument("--steps", type=int, default=4000)
    r.add_argument("--budget", type=int, default=4)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--device", default="cpu")
    r.add_argument("--one", nargs=3, help=argparse.SUPPRESS)
    r.add_argument("--pending", type=Path, help=argparse.SUPPRESS)
    r.add_argument("--progress", type=Path, help=argparse.SUPPRESS)
    s = sub.add_parser("score")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--task", required=True)
    s.add_argument("--request", required=True)
    s.add_argument("--truth", type=Path, required=True)
    sub.add_parser("summary").add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.command == "rank":
        run_setting(args) if args.one else run_request(args)
    elif args.command == "score":
        score_request(args)
    else:
        summarize_round(args)


if __name__ == "__main__":
    main()
