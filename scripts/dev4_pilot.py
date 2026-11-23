"""Dispatch the three-task development pilot on shared storage and finish its report."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parents[1]
TASKS = ("CheetahRun", "WalkerWalk", "ReacherEasy")
BLOCK = 25


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init(args):
    root = args.root
    tasks = {}
    for task in TASKS:
        catalog = args.pool / task / "catalog.json"
        requests = args.users / task / "requests.json"
        manifest = args.campaign / "data" / task / "manifest.json"
        candidates = read(catalog)["policies"]
        users = read(requests)["requests"]
        groups = sorted((g for g in read(manifest)["groups"]
                         if users[g["task_group"]]["split"] == "development"),
                        key=lambda g: g["mixture_weight_s0"])
        if len(candidates) != 200 or len(groups) != 20:
            raise ValueError(f"{task}: expected 200 candidates and 20 development conditions")
        chosen = []
        for g in groups[2::5]:
            q = g["task_group"]
            if (len(users[q]["episodes"]) != 16 or len(set(g["effect_resets"])) != 8
                    or len(g["effect_policy_seeds"]) != 8
                    or set(g["effect_resets"]).intersection(g["query_resets"])):
                raise ValueError(f"{q}: incomplete or overlapping query and judge panels")
            chosen.append({"id": q, "weight_s0": g["mixture_weight_s0"]})
        tasks[task] = dict(catalog=str(catalog), users=str(requests),
                           manifest=str(manifest), requests=chosen)
    manifest = dict(revision=args.revision, tasks=tasks, pool_size=200, judge_episodes=8,
                    horizon=1000, gamma=1, user_budget=4, seed=0, steps=4000,
                    k=[1, 2, 4, 8, 200], ranking_device="cpu")
    path = root / "manifest.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("use a new output directory when changing a submitted experiment")
    write(path, manifest)


def subjects(manifest):
    for i in range(4):
        for task, data in manifest["tasks"].items():
            yield task, data, data["requests"][i]["id"]


def jobs(manifest, role):
    for task, data, q in subjects(manifest):
        if role == "judge":
            for start in range(0, manifest["pool_size"], BLOCK):
                yield q + f".{start:03}", [
                    "-m", "policy_learnware.target_judge", "run",
                    "--catalog", data["catalog"], "--manifest", data["manifest"],
                    "--request", q, "--out", "judge/" + task,
                    "--start", str(start), "--stop", str(start + BLOCK)]
        else:
            yield q, [str(CODE / "scripts/pilot_rank.py"), "rank", "--catalog", data["catalog"],
                      "--requests", data["users"], "--request", q, "--out", ".",
                      "--budget", str(manifest["user_budget"]), "--steps", str(manifest["steps"]),
                      "--device", manifest["ranking_device"], "--seed", str(manifest["seed"])]


@contextmanager
def claim(lockpath):
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    with lockpath.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def worker(root, role):
    manifest = read(root / "manifest.json")
    for key, command in jobs(manifest, role):
        path = root / "jobs" / role / (key + ".json")
        with claim(path.with_suffix(".lock")) as acquired:
            if not acquired or (path.exists() and read(path)["state"] in ("done", "failed")):
                continue
            log = root / "logs" / role / (key + ".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            record = dict(host=socket.gethostname(), pid=os.getpid(), started=now(),
                          affinity=sorted(os.sched_getaffinity(0)), device=os.getenv("CUDA_VISIBLE_DEVICES", ""))
            write(path, dict(record, state="running"))
            print(now(), "start", key, flush=True)
            with log.open("a") as stream:
                result = subprocess.run([sys.executable, "-u", *command], cwd=root,
                                        stdout=stream, stderr=subprocess.STDOUT)
            write(path, dict(record, state="done" if result.returncode == 0 else "failed",
                             finished=now(), exit_code=result.returncode, log=str(log)))
            print(now(), "exit", key, result.returncode, flush=True)
            if result.returncode:
                # Let other workers keep their valid jobs while preserving the exact error.
                return result.returncode
    return 0


def receipts(root, role):
    return {p.stem: read(p) for p in (root / "jobs" / role).glob("*.json")}


def finalize(root):
    manifest = read(root / "manifest.json")
    final_path = root / "final.json"
    plan = {role: [key for key, _ in jobs(manifest, role)] for role in ("rank", "judge")}
    write(final_path, dict(state="waiting", updated=now()))
    while True:
        pending = False
        for role, keys in plan.items():
            rows = receipts(root, role)
            failed = [k for k in keys if rows.get(k, {}).get("state") == "failed"]
            if failed:
                write(final_path, dict(state="failed", role=role, jobs=failed, updated=now()))
                return 1
            pending |= any(rows.get(k, {}).get("state") != "done" for k in keys)
        if not pending:
            break
        time.sleep(20)
    write(final_path, dict(state="scoring", updated=now()))
    try:
        for task, data in manifest["tasks"].items():
            queries = [r["id"] for r in data["requests"]]
            directory = root / "judge" / task
            subprocess.run([sys.executable, "-m", "policy_learnware.target_judge", "index",
                            "--catalog", data["catalog"], "--out", str(directory),
                            "--requests", *queries], check=True)
            for q in queries:
                subprocess.run([sys.executable, str(CODE / "scripts/pilot_rank.py"), "score",
                                "--task", task, "--request", q, "--truth", str(directory / "truth.json"),
                                "--out", str(root)], check=True)
        subprocess.run([sys.executable, str(CODE / "scripts/pilot_rank.py"), "summary",
                        "--out", str(root)], check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        write(final_path, dict(state="failed", stage="scoring", error=str(error), updated=now()))
        raise
    write(final_path, dict(state="done", summary="summary.json", episodes=19200, updated=now()))
    return 0


def status(root):
    m = read(root / "manifest.json")
    for role in ("judge", "rank"):
        rows = receipts(root, role)
        keys = [key for key, _ in jobs(m, role)]
        counts = {s: sum(row["state"] == s for row in rows.values()) for s in ("done", "running", "failed")}
        print(f"{role}: {len(keys)} jobs | " + " | ".join(f"{s} {v}" for s, v in counts.items()))
        if role == "judge":
            print(f"  finished blocks cover {counts['done'] * BLOCK * 8:,}/19,200 episodes")
        for key, row in sorted(rows.items()):
            if row["state"] == "failed":
                print(f"  FAILED {key}: {row['log']}")
            if row["state"] == "running" and role == "rank":
                p = root / "progress" / "rank" / key.split("_")[0] / (key + ".json")
                progress = read(p) if p.exists() else {}
                print(" ", key, row["host"], progress.get("setting", "starting"),
                      f"{progress.get('candidate_done', '-')}/{progress.get('candidate_total', '-')}")
    path = root / "final.json"
    print("final:", read(path) if path.exists() else "not started")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    subs = p.add_subparsers(dest="command", required=True)
    s = subs.add_parser("init")
    for k in ("pool", "users", "campaign"):
        s.add_argument("--" + k, type=Path, required=True)
    s.add_argument("--revision", required=True)
    s = subs.add_parser("worker")
    s.add_argument("role", choices=["judge", "rank"])
    subs.add_parser("finalize")
    subs.add_parser("status")
    args = p.parse_args()
    args.root = args.root.resolve()
    if args.command == "init":
        return init(args)
    if args.command == "worker":
        return worker(args.root, args.role)
    if args.command == "finalize":
        return finalize(args.root)
    return status(args.root)


if __name__ == "__main__":
    sys.exit(main())
