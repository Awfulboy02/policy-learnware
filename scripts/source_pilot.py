"""Dispatch a fixed 24-training pilot on GPU slots released by the preceding experiment."""
import argparse
from collections import Counter
from pathlib import Path
import socket
import subprocess
import sys
import time

from dev4_pilot import claim, now, read, write
from pool_queue import gpu_query


TASKS = {
    "FingerTurnHard": dict(budget=10_000_000, floor=876.96, reference=974.4,
                           feature="target height minus hinge height", boundary=0., unit="m"),
    "CartpoleSwingup": dict(budget=5_000_000, floor=800., reference=845.5,
                            feature="absolute native initial angle deviation from pi",
                            boundary=0.006744897501960817, unit="rad"),
}
SEEDS = (501, 502, 503)


def initialize(root, revision):
    jobs = []
    for seed in SEEDS:
        for source in ("s0", "s1"):
            for task in TASKS:
                for algorithm in ("d4pg", "sac"):
                    jobs.append(dict(task=task, algorithm=algorithm, source=source, seed=seed,
                                     id=f"{task}-{source}-{algorithm}-{seed}"))
    plan = dict(revision=revision, tasks=TASKS, jobs=jobs, horizon=1000, gamma=1,
                eligibility="16 source episodes, mean >= max(800, 0.90 * DMC Table 1 state D4PG)",
                reference_url="https://arxiv.org/pdf/1801.00690#page=21",
                selection_episodes=4, verification_episodes=16,
                target_s0_weights=[.125, .375, .625, .875], target_select_per_source=16,
                target_report_per_source=32)
    path = root / "manifest.json"
    if path.exists() and read(path) != plan:
        raise ValueError("different pilot already initialized in this directory")
    write(path, plan)


def train_commands(root, row, config):
    out = root / "runs" / row["id"]
    base = [sys.executable, "-u", "-m"]
    opts = ["--task", row["task"], "--source", row["source"], "--seed", str(row["seed"]),
            "--out", str(out), "--floor", str(config["floor"])]
    if row["algorithm"] == "sac":
        return [base + ["policy_learnware.production_sac", mode, *opts, "--budget", str(config["budget"])]
                for mode in ("train", "evaluate")]
    steps = [str(int(x * 1e6)) for x in (2, 3, 4, 5, 8, 10) if x * 1e6 <= config["budget"]]
    return [base + ["policy_learnware.expansion", *opts, "--algorithm", "d4pg", "--steps", *steps,
                    "--num-envs", "16", "--batch-size", "128", "--width", "128", "--warmup", "1024"]]


def states(root):
    return {p.stem: read(p) for p in (root / "jobs").glob("*.json")}


def execute(root, key, slot, commands):
    path = root / "jobs" / f"{key}.json"
    log = root / "logs" / f"{key}.log"
    log.parent.mkdir(exist_ok=True)
    row = dict(started=now(), slot=slot, state="running")
    write(path, row)
    start = time.monotonic()
    try:
        with log.open("a") as stream:
            for cmd in commands:
                print(" ".join(cmd), file=stream, flush=True)
                subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True, cwd=root)
        row.update(state="done")
    except (OSError, subprocess.CalledProcessError) as err:
        row.update(state="error", error=str(err))
    write(path, dict(row, finished=now(), gpu_seconds=time.monotonic() - start, log=str(log)))


def ready_jobs(root, plan, rows):
    for j in plan["jobs"]:
        if rows.get(j["id"], {}).get("state") not in ("done", "error"):
            yield j["id"], train_commands(root, j, plan["tasks"][j["task"]])
    for task in plan["tasks"]:
        inputs = [j["id"] for j in plan["jobs"] if j["task"] == task]
        key = "transfer-" + task
        if rows.get(key, {}).get("state") not in ("done", "error") and all(rows.get(k, {}).get("state") == "done" for k in inputs):
            yield key, [[sys.executable, "-u", "-m", "policy_learnware.pilot_transfer", "--task", task,
                         "--runs", *(str(root / "runs" / k) for k in inputs),
                         "--out", str(root / "transfer" / f"{task}.json")]]


def finalize(root, plan, rows):
    """Return True after all executable jobs have a receipt, including failed attempts."""
    all_results = {}
    groups = {}
    for j in plan["jobs"]:
        key = j["id"]
        if rows.get(key, {}).get("state") not in ("done", "error"):
            return False
        task = j["task"]
        key_group = "/".join([task, j["source"], j["algorithm"]])
        group = groups.setdefault(key_group, dict(planned=0, passed=0, reviewed=0, errors=0,
                                                 job_gpu_hours=0., unmeasured_jobs=0, trainer_gpu_hours=0.))
        group["planned"] += 1
        receipt = rows[key]
        if receipt["gpu_seconds"] is None:
            group["unmeasured_jobs"] += 1
        else:
            group["job_gpu_hours"] += receipt["gpu_seconds"] / 3600
        if receipt["state"] == "error":
            group["errors"] += 1
            continue
        result = read(root / "runs" / key / "result.json")
        group["reviewed"] += 1
        group["passed"] += int(result["qualification"]["passed"])
        group["trainer_gpu_hours"] += result["training_seconds"] / 3600
    for task in plan["tasks"]:
        task_groups = [row for k, row in groups.items() if k.startswith(task + "/")]
        if any(g["errors"] for g in task_groups):
            all_results[task] = {"status": "incomplete_training"}
            continue
        key = "transfer-" + task
        if rows.get(key, {}).get("state") not in ("done", "error"):
            return False
        if rows[key]["state"] == "error":
            all_results[task] = {"status": "transfer_error"}
            continue
        transfer = read(root / "transfer" / f"{task}.json")
        all_results[task] = dict(target_status=transfer["status"],
                                 qualified=transfer["qualified"],
                                 qualified_by_source=transfer["qualified_by_source"],
                                 equal_request_mean=transfer["equal_request_mean"],
                                 target_gpu_hours=rows[key]["gpu_seconds"] / 3600)
    for g in groups.values():
        g["pass_rate_among_reviewed"] = g["passed"] / g["reviewed"] if g["reviewed"] else None
        g["job_gpu_hours_per_passed"] = g["job_gpu_hours"] / g["passed"] if g["passed"] and not g["unmeasured_jobs"] else None
    write(root / "results.json", dict(state="incomplete" if any(r["state"] == "error" for r in rows.values())
                                      else "done", finished=now(), groups=groups, tasks=all_results))
    return True


def worker(root, gpu, previous):
    plan = read(root / "manifest.json")
    host = socket.gethostname().split(".")[0]
    slot = f"{host}-{gpu}"
    statefile = root / "workers" / f"{slot}.json"
    last = None

    def status(label):
        nonlocal last
        if label != last:
            write(statefile, dict(state=label, updated=now(), slot=slot))
            last = label

    # Read only the preceding experiment's receipts. Never signal its processes.
    prev = previous / "final.json"
    while not (prev.is_file() and read(prev)["state"] == "done"):
        status("waiting for prior experiment")
        time.sleep(20)
    while not (root / "results.json").exists():
        rows = states(root)
        with claim(root / "locks/summary.lock") as acquired:
            if acquired and finalize(root, plan, rows):
                break
        if gpu_query(gpu, "--query-compute-apps=pid") or int(gpu_query(gpu, "--query-gpu=memory.used")) >= 128:
            status("waiting for an idle GPU")
            time.sleep(20)
            continue
        for key, commands in ready_jobs(root, plan, rows):
            with claim(root / "locks" / f"{key}.lock") as acquired:
                if not acquired:
                    continue
                record = root / "jobs" / f"{key}.json"
                if record.is_file():
                    previous_run = read(record)
                    if previous_run["state"] == "running":
                        # The owner no longer holds the lock. Retain partial checkpoints for inspection.
                        write(record, dict(previous_run, state="error", finished=now(), gpu_seconds=None,
                                           error="worker interrupted; GPU time unavailable",
                                           log=str(root / "logs" / f"{key}.log")))
                    continue
                status(key)
                execute(root, key, slot, commands)
                break
        else:
            status("waiting for training or transfer results")
            time.sleep(12)
    status("finished")


def report(root):
    plan = read(root / "manifest.json")
    rows = states(root)
    for task in plan["tasks"]:
        ids = [j["id"] for j in plan["jobs"] if j["task"] == task]
        counts = Counter(rows.get(k, {}).get("state", "queued") for k in ids)
        passed = sum(read(root / "runs" / k / "result.json")["qualification"]["passed"]
                     for k in ids if rows.get(k, {}).get("state") == "done")
        hours = sum((rows.get(k, {}).get("gpu_seconds") or 0) for k in ids) / 3600
        print(f"{task}: {dict(counts)} | qualified {passed} | completed job GPU-h {hours:.3f} | "
              f"target {rows.get('transfer-' + task, {}).get('state', 'pending')}")
    for path in sorted((root / "workers").glob("*.json")):
        w = read(path)
        print(f"  {w['slot']:14} {w['state']}")
    for k, r in rows.items():
        if r["state"] == "error":
            print("ERROR", k, r["log"])
    f = root / "results.json"
    print("final:", read(f)["state"] if f.exists() else "pending")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("init").add_argument("--revision", required=True)
    w = subs.add_parser("worker")
    w.add_argument("--gpu", required=True, type=int)
    w.add_argument("--after", required=True, type=Path)
    subs.add_parser("status")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "init":
        initialize(root, args.revision)
    elif args.command == "worker":
        worker(root, args.gpu, args.after)
    else:
        report(root)


if __name__ == "__main__":
    main()
