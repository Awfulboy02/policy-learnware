"""Prioritise four source pilots, then fill the two FingerTurnHard source pools."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

from dev4_pilot import now
from pool_queue import REPO, environment, gpu_query, locked, read, write
from source_pilot import train_commands

REFERENCES = {"FishSwim": 844.3, "FingerSpin": 978.2, "ReacherHard": 973., "HopperHop": 560.4}
FINGER = "FingerTurnHard"
BUDGET = 10_000_000
SOURCES = ("s0", "s1")
ALGOS = ("sac", "d4pg")
TERMINAL = {"done", "error"}


def training(task, source, algorithm, seed, kind):
    return dict(id=f"{task}-{source}-{algorithm}-{seed}", kind=kind, task=task, source=source,
                algorithm=algorithm, seed=seed, state="queued")


@contextmanager
def queue_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "queue.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        yield


def initialize(root, previous):
    jobs = []
    for seed in (501, 502, 503):
        for algorithm in ALGOS:
            for source in SOURCES:
                jobs.extend(training(task, source, algorithm, seed, "pilot") for task in REFERENCES)
    for result in sorted((previous / "runs").glob(f"{FINGER}-*/result.json")):
        row = read(result)
        if row["task"] == FINGER and row["qualification"]["passed"]:
            job = training(FINGER, row["source"], row["algorithm"], row["seed"], "import")
            job["run_dir"] = str(result.parent)
            ident = "{}-{}-r{}".format(row["algorithm"], row["source"], row["seed"])
            marker = root / FINGER / "assets" / ident / "asset.json"
            if marker.is_file() and read(marker)["evidence"] == str(result):
                job.update(state="done", passed=True, score=row["qualification"]["mean_return"],
                           trainer_seconds=row["training_seconds"], ended=now(), seconds=0)
            jobs.append(job)
    if not any(j["kind"] == "import" for j in jobs):
        raise ValueError(f"could not find any accepted {FINGER} source runs under {previous}/runs")
    plan = dict(budget=BUDGET, checkpoints=[2, 3, 4, 5, 8, 10], production_per_source=100,
                preferred_d4pg_per_source=5, previous=str(previous),
                floors={t: round(max(800., .9 * v), 2) for t, v in {**REFERENCES, FINGER: 974.4}.items()},
                pilot_seeds=[501, 502, 503], selection_episodes=4, verification_episodes=16)
    with queue_lock(root):
        if (root / "manifest.json").exists() and read(root / "manifest.json") != plan:
            raise ValueError("this directory already contains another campaign")
        write(root / "manifest.json", plan)
        if not (root / "ledger.json").exists():
            write(root / "ledger.json", {j["id"]: j for j in jobs})


def route_available(rows):
    recent = sorted((r for r in rows if r["state"] in TERMINAL), key=lambda r: r["ended"])
    # Fail over to the other algorithm after repeated engineering failures or a dry qualification streak.
    return not ((len(recent) >= 2 and all(r["state"] == "error" for r in recent[-2:]))
                or (len(recent) >= 12 and all(not r.get("passed") for r in recent[-12:])))


def candidates(jobs, plan):
    rows = list(jobs.values())
    for task in REFERENCES:
        pilots = [r for r in rows if r["kind"] == "pilot" and r["task"] == task]
        key = "transfer-" + task
        if (key not in jobs and all(r["state"] in TERMINAL for r in pilots)
                and any(r["state"] == "done" for r in pilots)):
            yield dict(id=key, kind="transfer", task=task, state="queued")
    for kind in ("transfer", "pilot", "import", "pool", "finalize"):
        yield from (r for r in rows if r["kind"] == kind and r["state"] not in TERMINAL)

    pool = [r for r in rows if r["kind"] in ("import", "pool")]
    def reserved(r):
        return r["state"] not in TERMINAL or r.get("passed", False)

    quota = plan["production_per_source"]
    counts = Counter(r["source"] for r in pool if reserved(r))
    for source in sorted(SOURCES, key=lambda s: counts[s]):
        if counts[source] >= quota:
            continue
        own = [r for r in pool if r["source"] == source]
        preferred = sum(reserved(r) for r in own if r["algorithm"] == "d4pg") < plan["preferred_d4pg_per_source"]
        order = ("d4pg", "sac") if preferred else ALGOS
        for algo in order:
            runs = [r for r in own if r["kind"] == "pool" and r["algorithm"] == algo]
            if route_available(runs):
                seed = 1 + max([1000] + [r["seed"] for r in own if r["algorithm"] == algo])
                yield training(FINGER, source, algo, seed, "pool")
                break
    if ("finalize" not in jobs and all(counts[s] == quota for s in SOURCES)
            and all(r["state"] in TERMINAL for r in pool)):
        yield dict(id="finalize", kind="finalize", task=FINGER, state="queued")


def take(root, plan, slot):
    # The shared queue lock protects quota reservations. The job lock spans execution
    # and permits a different worker to recover an assignment after its owner exits.
    ledger = root / "ledger.json"
    (root / "locks").mkdir(exist_ok=True)
    with queue_lock(root):
        jobs = read(ledger)
        for row in candidates(jobs, plan):
            key = row["id"]
            lock = (root / "locks" / key).open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            job = dict(row, state="running", slot=slot, started=now())
            jobs[key] = job
            write(ledger, jobs)
            return job, lock
        if all(r["state"] in TERMINAL for r in jobs.values()):
            final = jobs.get("finalize", {}).get("state") == "done"
            complete = final and all(r["state"] == "done" for r in jobs.values()
                                     if r["kind"] != "pool")
            write(root / "results.json", dict(state="done" if complete else "needs_review",
                                               pool_verified=final, finished=now()))
    return None, None


def perform(root, job, plan, env, stream, lock):
    def run(command):
        print(shlex.join(command), file=stream, flush=True)
        subprocess.run(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True,
                       pass_fds=(lock.fileno(),))

    task, key, kind = job["task"], job["id"], job["kind"]
    module = [sys.executable, "-u", "-m", "policy_learnware.pool_assets"]
    if kind == "finalize":
        run(module + ["finalize", "--pool-dir", str(root), "--task", task])
        return {}
    if kind == "transfer":
        paths = [root / "runs" / r["id"] for r in read(root / "ledger.json").values()
                 if r["kind"] == "pilot" and r["task"] == task and r["state"] == "done"]
        out = root / "transfer" / f"{task}.json"
        run([sys.executable, "-u", "-m", "policy_learnware.pilot_transfer", "--task", task,
             "--runs", *map(str, paths), "--out", str(out)])
        return {"target_status": read(out)["status"], "completed_trainings": len(paths)}

    out = Path(job["run_dir"]) if kind == "import" else root / "runs" / key
    result = out / "result.json"
    if kind != "import" and not result.exists():
        commands = train_commands(root, job, {"floor": plan["floors"][task], "budget": plan["budget"]})
        if out.exists() and not (out / "stage-0.complete").exists():
            # Preserve interrupted checkpoints and start the same seed in a clean directory.
            out.rename(out.with_name(out.name + ".interrupted-" + str(time.time_ns())))
        for index, command in enumerate(commands):
            marker = out / f"stage-{index}.complete"
            if not marker.exists():
                run(command)
                marker.touch()
    result = read(result)
    if any(result[k] != job[k] for k in ("task", "source", "algorithm", "seed")):
        raise ValueError("result identity differs from assigned training")
    q = result["qualification"]
    if q["passed"] and kind in ("import", "pool"):
        run(module + ["publish", "--run-dir", str(out), "--pool-dir", str(root)])
        asset = "{}-{}-r{}".format(job["algorithm"], job["source"], job["seed"])
        if not (root / task / "assets" / asset / "asset.json").exists():
            raise ValueError("asset publication did not produce its marker")
    return dict(passed=q["passed"], score=q["mean_return"], trainer_seconds=result["training_seconds"])


def worker(root, gpu):
    plan = read(root / "manifest.json")
    slot = f"{socket.gethostname().split('.')[0]}-{gpu}"
    env = environment()
    env.update(CUDA_VISIBLE_DEVICES=gpu_query(gpu, "--query-gpu=uuid"), MUJOCO_GL="egl",
               JAX_COMPILATION_CACHE_DIR=str(root / "jax-cache"), XLA_PYTHON_CLIENT_PREALLOCATE="false",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cores = sorted(os.sched_getaffinity(0))
    subset = cores[gpu * len(cores) // 8:(gpu + 1) * len(cores) // 8]
    if subset:
        os.sched_setaffinity(0, subset)
    (root / "logs").mkdir(exist_ok=True)
    with locked(root / "workers" / (slot + ".lock")):
        while not (root / "results.json").exists():
            if gpu_query(gpu, "--query-compute-apps=pid") or int(gpu_query(gpu, "--query-gpu=memory.used")) >= 256:
                time.sleep(15)
                continue
            job, lock = take(root, plan, slot)
            if job is None:
                if not (root / "results.json").exists():
                    time.sleep(8)
                continue
            with lock:
                started = time.monotonic()
                with (root / "logs" / (job["id"] + ".log")).open("a", buffering=1) as stream:
                    try:
                        result = dict(state="done", **perform(root, job, plan, env, stream, lock))
                    except Exception as exc:
                        result = dict(state="error", error=str(exc))
                        print(f"{now()} {exc}", file=stream)
                with queue_lock(root):
                    jobs = read(root / "ledger.json")
                    jobs[job["id"]].update(result, ended=now(), seconds=time.monotonic() - started)
                    write(root / "ledger.json", jobs)


def status(root):
    jobs = list(read(root / "ledger.json").values())
    for task in (*REFERENCES, FINGER):
        for source in SOURCES:
            for algo in ALGOS:
                rows = [r for r in jobs if (r["task"], r.get("source"), r.get("algorithm")) == (task, source, algo)]
                counts = Counter(r["state"] for r in rows)
                passed = sum(bool(r.get("passed")) for r in rows)
                hours = sum(r.get("seconds", 0) for r in rows if r["kind"] != "import") / 3600
                print(f"{task:15} {source} {algo:5} qualified={passed} job_GPU_h={hours:.2f} {dict(counts)}")
        path = root / "transfer" / f"{task}.json"
        if path.exists():
            row = read(path)
            print("  transfer", row["status"], row.get("equal_request_mean"), str(path))
    for job in jobs:
        if job["state"] in ("running", "error"):
            print(job["state"], job["slot"], job["id"], job.get("error", ""))
    result = root / "results.json"
    print("campaign", read(result) if result.exists() else "running")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init").add_argument("--previous", type=Path, required=True)
    sub.add_parser("worker").add_argument("--gpu", type=int, required=True)
    sub.add_parser("status")
    sub.add_parser("retry").add_argument("job")
    args = p.parse_args()
    root = args.root.resolve()
    if args.command == "init":
        initialize(root, args.previous.resolve())
    elif args.command == "worker":
        worker(root, args.gpu)
    elif args.command == "status":
        status(root)
    else:
        with queue_lock(root):
            jobs = read(root / "ledger.json")
            row = jobs[args.job]
            if row["state"] != "error":
                raise ValueError("only completed engineering errors can be retried")
            if row["kind"] in ("pool", "import"):
                occupied = sum(r["kind"] in ("pool", "import") and r["source"] == row["source"]
                               and (r["state"] not in TERMINAL or r.get("passed", False)) for r in jobs.values())
                if occupied >= read(root / "manifest.json")["production_per_source"]:
                    raise ValueError("source quota is already reserved or filled")
            row.update(state="queued")
            if row["kind"] == "pilot":
                key = "transfer-" + row["task"]
                if key in jobs and jobs[key]["state"] == "running":
                    raise ValueError("let this task's current transfer finish before retrying its training")
                jobs.pop(key, None)
            write(root / "ledger.json", jobs)
            (root / "results.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
