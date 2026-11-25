"""Queue the paired DOPE retrieval experiment on a shared filesystem."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from dev4_pilot import CODE, now, read, write
from full_ope_campaign import execute, receipts

TASKS = ("hopper", "halfcheetah", "walker2d")
SPLITS = ("medium-replay", "medium-expert")
MODELS = {"adm-L1": ("adm", 1), "pam": ("pam", 1), "pcm": ("pcm", 1),
          "adm-L4": ("adm", 4), "adm-v2-L4": ("adm-v2", 4)}
EXTRA = ("is", "wis", "pdis", "wpdis", "mrdr", "dr", "wdr", "dualdice", "bestdice")
SEEDS = range(3)
REQUESTS = tuple(f"q{i:02d}" for i in range(10))
STEPS = 4000
BASE = Path("/share/songyf/policy-learnware-runs/dope-six-v02-20261125")


@dataclass
class Job:
    key: str
    lane: str
    dependencies: tuple
    inputs: tuple
    command: list


def schedule(root, bench):
    jobs = []
    def add(key, lane, deps, inputs, script, *args):
        jobs.append(Job(key, lane, tuple(deps), tuple(inputs), [str(CODE / "scripts" / script), *map(str, args)]))
        return key
    # Complete early paired requests from every configuration before later replicates.
    for seed in SEEDS:
        for split in SPLITS:
            for task in TASKS:
                tag = f"{task}.{split}"
                bundle = root / "bundles" / task / split / "adm-v2"
                ready = tuple(bundle / f for f in ("catalog.json", "train.json", "requests.json"))
                models = root / "models" / task / split / f"seed-{seed}"
                judge = bench / "judges" / task / "adm-v2"
                ids = [f"dope-{task}-online-{i}" for i in range(10 if task == "walker2d" else 11)]
                dependencies = {}
                for method, (backbone, span) in MODELS.items():
                    dependencies[method] = [add(f"am.{tag}.{seed}.{method}", "am", (), ready, "dope_fit.py",
                                                "--bundle", bundle, "--backbone", backbone, "--span", span,
                                                "--steps", STEPS, "--seed", seed, "--device", "cuda",
                                                "--out", models / f"{method}.pt")]
                fqedir = models / "fqe"
                dependencies["fqe"] = [add(f"fqe.{tag}.{seed}.{name}", "fqe", (), ready, "dope_campaign_rank.py",
                                        "fit-fqe", "--bundle", bundle, "--candidate", name, "--seed", seed,
                                        "--steps", STEPS, "--out", fqedir / f"{name}.pt") for name in ids]
                for q in REQUESTS:
                    for method in (("raw",) if seed == 0 else ()) + tuple(dependencies):
                        dest = root / "results" / task / split / f"seed-{seed}" / q / f"{method}.json"
                        model = [] if method == "raw" else ["--model", fqedir if method == "fqe" else models / f"{method}.pt"]
                        add(f"rank.{tag}.{seed}.{q}.{method}", "rank", dependencies.get(method, ()),
                            ready, "dope_campaign_rank.py", "rank", "--bundle", bundle, "--request", q,
                            "--method", method, "--seed", seed, "--judge", judge, "--out", dest, *model)
    for q in REQUESTS:
        for method in EXTRA:
            for split in SPLITS:
                for task in TASKS:
                    bundle = root / "bundles" / task / split / "google"
                    dest = root / "extra" / task / split / q / f"{method}.json"
                    add(f"extra.{task}.{split}.{q}.{method}", "extra", (),
                        (bundle / "catalog.json", bundle / "requests.json"), "dope_campaign_extra.py",
                        "--catalog", bundle / "catalog.json", "--requests", bundle / "requests.json",
                        "--request", q, "--judge", bench / "judges" / task / "google", "--method", method,
                        "--seed", 0, "--steps", STEPS, "--out", dest)
    return jobs


def idle_gpu():
    def lines(*query):
        return subprocess.check_output(["nvidia-smi", *query, "--format=csv,noheader,nounits"],
                                       text=True).splitlines()
    occupied = set(lines("--query-compute-apps=gpu_uuid"))
    for row in lines("--query-gpu=index,uuid,memory.used,utilization.gpu"):
        i, uuid, mib, util = map(str.strip, row.split(","))
        if uuid not in occupied and int(mib) < 150 and int(util) < 10:
            return i
    return None


def worker(root, bench, lane, slot):
    all_jobs = schedule(root, bench)
    tasks = [j for j in all_jobs if j.lane == lane]
    locks = root / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"slot.{slot}").open("a") as singleton:
        try:
            fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while True:
            done, failed = receipts(root, "done"), receipts(root, "failed")
            remaining = [j for j in tasks if j.key not in done and j.key not in failed]
            if not remaining:
                if len(done) == len(all_jobs):
                    with (locks / "final-report").open("a") as final_lock:
                        fcntl.flock(final_lock, fcntl.LOCK_EX)
                        if not (root / "completion.json").exists():
                            summary(root)
                            write(root / "completion.json", {"state": "complete", "jobs": len(done), "finished": now()})
                return
            gpu = idle_gpu() if lane == "am" else None
            if lane == "am" and gpu is None:
                time.sleep(20)
                continue
            exists = lru_cache(maxsize=None)(Path.is_file)
            for job in remaining:
                if not done.issuperset(job.dependencies) or not all(map(exists, job.inputs)) or not exists(Path(job.command[0])):
                    continue
                with (locks / job.key).open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if any((root / "jobs" / state / (job.key + ".json")).exists() for state in ("done", "failed")):
                        continue
                    os.environ["CUDA_VISIBLE_DEVICES"] = gpu if gpu is not None else ""
                    execute(root, job, f"{slot}/gpu{gpu}" if gpu is not None else slot, lock)
                    break
            else:
                time.sleep(8)


def start(root, bench, counts):
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for lane, count in counts.items():
        for i in range(count):
            slot = f"{socket.gethostname()}-{lane}{i}"
            with (logs / (slot + ".log")).open("a") as out:
                env = {**os.environ, **dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                       "NUMEXPR_NUM_THREADS"), "1")}
                p = subprocess.Popen([sys.executable, "-u", __file__, "--root", str(root), "--bench", str(bench),
                                      "worker", "--lane", lane, "--slot", slot], env=env, stdin=subprocess.DEVNULL,
                                     stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                print(slot, p.pid)


def status(root, bench, details):
    expected = Counter(j.lane for j in schedule(root, bench))
    states = {s: receipts(root, s) for s in ("done", "running", "failed")}
    print(now(), str(root))
    for lane, total in expected.items():
        finished, running, failed = (sum(key.startswith(lane + ".") for key in ids) for ids in states.values())
        print(f"{lane:6s}  {finished:4d}/{total} done, {running} running, {failed} failed")
    print("catalogs", len(list((root / "bundles").glob("*/*/*/catalog.json"))), "/ 12")
    if details:
        for state in ("failed", "running"):
            for key in sorted(states[state]):
                try:
                    row = read(root / "jobs" / state / (key + ".json"))
                except FileNotFoundError:
                    continue
                print(state, row["slot"], key, row["started"], row["log"])


def summary(root):
    """Pair each measured shortlist with the full run from the same request and training seed."""
    from statistics import mean, median, quantiles
    rows = defaultdict(list)
    pairs = defaultdict(list)
    for path in sorted((root / "results").glob("*/*/*/*/*.json")):
        result = read(path)
        full = result["arms"].get("all")
        for arm, row in result["arms"].items():
            run = row["run"]
            key = (run["task"], run["split"], result["method"], arm)
            seconds = run["seconds"]["request_call"]
            rows[key].append((row["score"], seconds))
            if full and arm in ("rkme-2", "rkme-4", "random-2", "random-4"):
                pairs[key].append((row["score"], full["score"], seconds, full["run"]["seconds"]["request_call"]))
    for path in sorted((root / "extra").glob("*/*/*/*.json")):
        result = read(path)
        for method, score in result["scores"].items():
            run = result["runs"][method]
            rows[run["task"], run["split"], method, "google-all"].append(
                (score, run.get("seconds", {}).get("request_call")))
    output = []
    for (task, split, method, arm), group in sorted(rows.items()):
        times = [t for _, t in group if t is not None]
        entry = dict(task=task, split=split, method=method, arm=arm, requests=len(group),
                     valid=sum(s.get("selected") is not None for s, _ in group))
        for key in ("chosen_return", "raw_regret_at_1", "normalized_regret_at_1", "recall_loss",
                    "rerank_loss", "normalized_mae", "spearman", "pearson"):
            values = [s[key] for s, _ in group if s.get(key) is not None]
            entry[key] = mean(values) if values else None
        entry.update(p50_seconds=median(times) if times else None,
                     p95_seconds=quantiles(times, n=100, method="inclusive")[94] if len(times)>1 else None)
        output.append(entry)
    deltas = []
    for (task, split, method, arm), group in sorted(pairs.items()):
        valid = [(a, b) for a, b, _, _ in group if a.get("selected") is not None and b.get("selected") is not None]
        timed = [(a, b, t, u) for a, b, t, u in group if t is not None and u is not None]
        delta = dict(task=task, split=split, method=method, arm=arm, reference="all",
                     request_seed_pairs=len(group), both_selected_pairs=len(valid),
                     timed_pairs=len(timed),
                     timed_without_both_selected=sum(a.get("selected") is None or b.get("selected") is None
                                                     for a, b, _, _ in timed))
        for key in ("chosen_return", "raw_regret_at_1", "normalized_regret_at_1"):
            differences = [a[key] - b[key] for a, b in valid if a.get(key) is not None and b.get(key) is not None]
            delta[key + "_pairs"] = len(differences)
            delta["mean_" + key + "_shortlist_minus_all"] = mean(differences) if differences else None
        seconds = [t - u for _, _, t, u in timed]
        speedups = [u / t for _, _, t, u in timed if t > 0 and u > 0]
        delta.update(mean_request_seconds_shortlist_minus_all=mean(seconds) if seconds else None,
                     speedup_pairs=len(speedups), mean_paired_speedup_all_over_shortlist=mean(speedups) if speedups else None)
        deltas.append(delta)
    write(root / "summary.json", {"updated": now(), "panels": output, "paired_deltas": deltas})
    print(len(output), "panels ->", root / "summary.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--bench", type=Path, default=BASE)
    sub = p.add_subparsers(dest="action", required=True)
    launch = sub.add_parser("start")
    for lane in ("am", "fqe", "rank", "extra"):
        launch.add_argument("--" + lane, type=int, default=1)
    w = sub.add_parser("worker")
    w.add_argument("--lane", required=True)
    w.add_argument("--slot", required=True)
    sub.add_parser("status").add_argument("--details", action="store_true")
    sub.add_parser("summary")
    retry = sub.add_parser("retry")
    retry.add_argument("key", nargs="+")
    args = p.parse_args()
    root = args.root.resolve()
    if args.action == "start":
        start(root, args.bench, {s: getattr(args, s) for s in ("am", "fqe", "rank", "extra")})
    elif args.action == "worker":
        worker(root, args.bench, args.lane, args.slot)
    elif args.action == "status":
        status(root, args.bench, args.details)
    elif args.action == "summary":
        summary(root)
    elif args.action == "retry":
        for key in args.key:
            (root / "jobs/failed" / (key + ".json")).unlink()


if __name__ == "__main__":
    main()
