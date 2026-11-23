"""Run and resume the shared CPU queue for the paired full-pool OPE benchmark."""
import argparse
from collections import Counter
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from dev4_pilot import CODE, now, read, write

METHODS = ("is", "wis", "pdis", "wpdis", "dr", "wdr", "mrdr", "finite_dualdice",
           "finite_bestdice", "fqe", "am")


def initialize(args):
    previous = args.previous.resolve()
    if previous.is_dir():
        previous = previous / "manifest.json"
    settings = read(previous)
    loggers = read(args.loggers)
    for task, data in settings["tasks"].items():
        for req in data["requests"]:
            q = req["id"]
            raw = read(previous.parent / "rankings" / task / q / "raw-rkme.json")
            req["episode_indices"] = raw["episode_indices"]
            if len(req["episode_indices"]) != settings["user_budget"] or len(raw["pool"]) != settings["pool_size"]:
                raise ValueError(f"archived request size/budget differs: {q}")
            source = loggers[task]
            logger = source[q] if isinstance(source, dict) else source
            if logger.endswith(".json") and not (Path(logger).is_absolute() and Path(logger).is_file()):
                raise ValueError(f"expected an existing absolute logger-spec path: {logger}")
            req["logger"] = logger
    manifest = {key: settings[key] for key in ("tasks", "pool_size", "judge_episodes", "horizon",
                                               "gamma", "user_budget", "steps", "seed")}
    manifest.update(previous_manifest=str(previous), revision=args.revision, scale=args.scale,
                    folds=2, judge_block=args.judge_block, methods=list(METHODS))
    path = args.root / "manifest.json"
    if path.exists() and read(path) != manifest:
        raise ValueError(f"use a new output directory for changed settings: {args.root}")
    write(path, manifest)
    print(f"{len(schedule(args.root, manifest))} jobs prepared in {args.root}")


@dataclass
class Job:
    key: str
    dependencies: tuple
    command: list


def schedule(root, manifest):
    rank = [str(CODE / "scripts/full_ope_rank.py"), "--root", str(root)]
    work, per_request, score_keys = [], [], []
    # Interleave tasks at each of the four development conditions.
    subjects = [(i, task, data, req) for task, data in manifest["tasks"].items()
                for i, req in enumerate(data["requests"])]
    for _, task, data, req in sorted(subjects, key=lambda row: row[:2]):
        q = req["id"]
        panel = root / "panels" / task / q
        prep = f"prepare.{q}"
        logger = req["logger"]
        cmd = ["-m", "policy_learnware.probability_benchmark", "--prepare-only",
               "--catalog", data["catalog"], "--manifest", data["manifest"], "--requests", data["users"],
               "--request", q, "--out", str(panel), "--episodes", str(manifest["user_budget"]),
               "--scale", str(manifest["scale"]), "--seed", str(manifest["seed"]),
               "--query-indices", *map(str, req["episode_indices"]),
               "--logger-spec" if logger.endswith(".json") else "--logger", logger]
        work.append(Job(prep, (), cmd))
        measure = ["--task", task, "--request", q]
        ranks = {m: Job(f"rank.{q}.{m}", (prep,), [*rank, "rank", *measure, "--method", m])
                 for m in manifest["methods"]}
        judge = []
        common = ["--catalog", str(panel / "catalog.json"), "--out", str(panel / "judge")]
        block, size = manifest["judge_block"], manifest["pool_size"]
        for start in range(0, size, block):
            judge.append(Job(f"judge.{q}.{start:03}", (prep,), [
                "-m", "policy_learnware.target_judge", "run", *common, "--manifest", data["manifest"],
                "--request", q, "--start", str(start), "--stop", str(min(start + block, size))]))
        index = Job(f"index.{q}", tuple(j.key for j in judge),
                    ["-m", "policy_learnware.target_judge", "index", *common, "--requests", q])
        score = Job(f"score.{q}", (index.key, *(r.key for r in ranks.values())),
                    [*rank, "score", *measure])
        # Begin both timing and judging as soon as logs exist. Intersperse short
        # jobs with the trainable estimators, so neither stream is starved.
        order = ("is", "wis", "mrdr", "dr", "finite_dualdice", "fqe", "wdr",
                 "finite_bestdice", "am", "pdis", "wpdis")
        local = []
        for i, method in enumerate(order):
            local.append(ranks[method])
            if i < len(judge):
                local.append(judge[i])
        per_request.append([*local, *judge[len(order):], index, score])
        score_keys.append(score.key)
    for batch in zip(*per_request):
        work.extend(batch)
    work.append(Job("summary", tuple(score_keys), [*rank, "summary"]))
    return work


def receipts(root, state):
    return {p.stem for p in (root / "jobs" / state).glob("*.json")}


def execute(root, job, slot, lock):
    record_path = root / "jobs" / "running" / f"{job.key}.json"
    log = root / "logs" / f"{job.key}.log"
    log.parent.mkdir(exist_ok=True)
    record = dict(host=socket.gethostname(), slot=slot, pid=os.getpid(), started=now(),
                  affinity=sorted(os.sched_getaffinity(0)), log=str(log))
    write(record_path, record)
    start = time.monotonic()
    with log.open("a") as stream:
        print(f"\n{record['started']} {record['host']} {slot}", file=stream, flush=True)
        # prepare publishes the whole panel by atomic rename. A worker can die
        # after publication but before its receipt, in which case reuse it.
        published = job.key.startswith("prepare.") and (
            Path(job.command[job.command.index("--out") + 1]) / "requests.json").is_file()
        code = 0 if published else subprocess.run([sys.executable, "-u", *job.command], cwd=root,
                                                  stdout=stream, stderr=subprocess.STDOUT,
                                                  pass_fds=(lock.fileno(),)).returncode
        if code == 0 and job.key == "summary" and not read(root / "summary.json")["complete"]:
            print("final summary is missing request-method scores", file=stream)
            code = 1
    state = "failed" if code else "done"
    record.update(finished=now(), seconds=time.monotonic() - start, exit_code=code, state=state)
    write(root / "jobs" / state / record_path.name, record)
    record_path.unlink(missing_ok=True)
    print(record["finished"], state, job.key, flush=True)


def worker(root, slot):
    jobs = schedule(root, read(root / "manifest.json"))
    locks = root / "locks"
    locks.mkdir(exist_ok=True)
    while True:
        done = receipts(root, "done")
        failed = receipts(root, "failed")
        if "summary" in done:
            return 0
        for job in jobs:
            if job.key in done or job.key in failed or not done.issuperset(job.dependencies):
                continue
            with (locks / job.key).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if any((root / "jobs" / st / f"{job.key}.json").exists() for st in ("done", "failed")):
                    continue
                print(now(), "start", job.key, flush=True)
                execute(root, job, slot, lock)
                break
        else:
            time.sleep(10)


def status(root, details):
    jobs = schedule(root, read(root / "manifest.json"))
    done, failed = receipts(root, "done"), receipts(root, "failed")
    running = receipts(root, "running") - done - failed
    states = {}
    for job in jobs:
        state = ("done" if job.key in done else "failed" if job.key in failed else
                 "running" if job.key in running else "ready" if done.issuperset(job.dependencies)
                 else "waiting")
        states.setdefault(job.key.split(".")[0], Counter())[state] += 1
    for stage, counts in states.items():
        print(f"{stage:8} {sum(counts.values()):3} | " +
              " ".join(f"{s}={counts[s]}" for s in ("done", "running", "ready", "waiting", "failed")))
    for key in sorted(failed):
        print("FAILED", key, root / "logs" / f"{key}.log")
    if details:
        for key in sorted(running):
            path = root / "jobs/running" / f"{key}.json"
            try:
                record = read(path)
            except FileNotFoundError:  # job finished during this read
                continue
            progress = ""
            if key.startswith("rank."):
                _, q, method = key.split(".")
                path = root / "progress/rank" / q.split("_")[0] / q / (method + ".json")
                if path.is_file():
                    progress = str(read(path))
            print(key, record["host"], record["slot"], record["started"], progress)
    print("summary:", "complete" if "summary" in done else "pending")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    modes = parser.add_subparsers(dest="action", required=True)
    init = modes.add_parser("init")
    init.add_argument("--previous", required=True, type=Path)
    init.add_argument("--loggers", required=True, type=Path)
    init.add_argument("--revision", required=True)
    init.add_argument("--scale", type=float, default=.35)
    init.add_argument("--judge-block", type=int, default=25)
    modes.add_parser("worker").add_argument("--slot", required=True)
    modes.add_parser("status").add_argument("--details", action="store_true")
    modes.add_parser("retry").add_argument("job", nargs="+", help="failed job keys shown by status")
    args = parser.parse_args()
    root = args.root = args.root.resolve()
    if args.action == "init":
        initialize(args)
    elif args.action == "worker":
        return worker(root, args.slot)
    elif args.action == "status":
        status(root, args.details)
    else:
        for key in args.job:
            path = root / "jobs/failed" / f"{key}.json"
            if not path.is_file():
                raise ValueError(f"not a failed job: {key}")
            path.unlink()
            print("requeued", key)


if __name__ == "__main__":
    sys.exit(main())
