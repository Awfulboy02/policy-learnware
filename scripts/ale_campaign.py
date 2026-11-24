"""Run one SpaceInvaders pilot on one GPU after the four DMC transfer panels finish."""
import argparse
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from dmc_campaign import REFERENCES, queue_lock
from pool_queue import REPO, gpu_query, locked, read, write

SEEDS = (501, 502, 503)
CHECKPOINTS = (1_000_000, 2_500_000, 5_000_000)


def dmc_reports(root):
    rows = read(root / "ledger.json")
    result = {}
    for task in REFERENCES:
        state = rows.get("transfer-" + task, {}).get("state", "pending")
        if state == "done" and not (root / "transfer" / f"{task}.json").is_file():
            state = "missing_report"
        result[task] = state
    return result


def idle_dmc_pid(dmc, gpu):
    """Return the resident dispatcher's PID only if it is the expected tmux command."""
    session = f"pldmc-{gpu}"
    proc = subprocess.run(["tmux", "list-panes", "-t", "=" + session, "-F", "#{pane_pid}"],
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if proc.returncode:
        return None
    pid = int(proc.stdout.strip())
    cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
    args = [str(dmc / "code/scripts/dmc_campaign.py"), "--root", str(dmc), "worker", "--gpu", str(gpu)]
    if cmd[1:-1] != ["-u", *args] or Path(f"/proc/{pid}").stat().st_uid != os.getuid():
        raise RuntimeError(f"unexpected DMC dispatcher in {session}")
    return pid


@contextmanager
def gpu_reservation(uuid):
    # The existing DMC worker checks both GPU memory and compute processes before
    # each dispatch. Keep the card visible as occupied across training and CPU QC.
    code = ("import sys, torch; lease=torch.empty(272*1024*1024, dtype=torch.uint8, "
            "device='cuda'); torch.cuda.synchronize(); print('ready',flush=True); "
            "sys.stdin.buffer.read()")
    with subprocess.Popen([sys.executable, "-c", code], env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as guard:
        try:
            if guard.stdout.readline().strip() != b"ready":
                raise RuntimeError("could not reserve idle GPU")
            yield guard
        finally:
            guard.stdin.close()


def slot_running(dmc, slot):
    return any(row.get("slot") == slot and row["state"] == "running"
               for row in read(dmc / "ledger.json").values())


def dispatcher_idle(dmc, gpu, slot):
    pid = idle_dmc_pid(dmc, gpu)
    if pid is None:
        try:
            with locked(dmc / "workers" / (slot + ".lock")):
                return True
        except BlockingIOError:
            return False
    # An idle dispatcher sleeps between polls. Once it is back in that loop
    # the CUDA reservation excludes the device from all future DMC dispatches.
    try:
        return Path(f"/proc/{pid}/wchan").read_text().strip() in ("hrtimer_nanosleep", "do_nanosleep")
    except FileNotFoundError:
        return False


@contextmanager
def reserve_slot(dmc, gpus):
    host = socket.gethostname().split(".")[0]
    while True:
        used = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used",
               "--format=csv,noheader,nounits"], text=True)
        idle = {int(line.split(",")[0]) for line in used.splitlines() if int(line.split(",")[1]) < 256}
        for gpu in gpus:
            if gpu not in idle:
                continue
            slot = f"{host}-{gpu}"
            with ExitStack() as lease:
                with queue_lock(dmc):
                    if (slot_running(dmc, slot) or gpu_query(gpu, "--query-compute-apps=pid")
                            or int(gpu_query(gpu, "--query-gpu=memory.used")) >= 256):
                        continue
                    uuid = gpu_query(gpu, "--query-gpu=uuid")
                    guard = lease.enter_context(gpu_reservation(uuid))
                # A DMC worker may already have passed its GPU test just before
                # our reservation. Yield promptly if its in-flight claim wins.
                for _ in range(60):
                    with queue_lock(dmc):
                        busy = slot_running(dmc, slot)
                        ready = not busy and dispatcher_idle(dmc, gpu, slot)
                    if busy or ready:
                        break
                    time.sleep(.25)
                if ready and set(gpu_query(gpu, "--query-compute-apps=pid").split()) == {str(guard.pid)}:
                    yield gpu, slot, (guard.stdin.fileno(),)
                    return
        time.sleep(.25)


def run_pool(root, ref, gpu, slot, fds):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_query(gpu, "--query-gpu=uuid"))
    py = [sys.executable, "-u"]
    quality = py + [str(REPO / "scripts/ale_quality.py")]
    state = root / "status.json"
    timings = root / "timings.json"
    elapsed = read(timings) if timings.exists() else {}

    def run(stage, args):
        write(state, dict(state="running", slot=slot, stage=stage))
        print(stage, flush=True)
        start = time.monotonic()
        with (root / (stage + ".log")).open("a") as log:
            subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=fds)
        elapsed[stage] = time.monotonic() - start
        write(timings, elapsed)

    if not (root / "calibration.json").is_file():
        run("calibrate", quality + ["calibrate", "--reference", str(ref), "--out", str(root)])
    for seed in SEEDS:
        for algo in ("dqn", "c51"):
            for mode in (0, 1):
                name = f"{algo}-m{mode}-r{seed}"
                out = root / "runs" / name
                if (root / "assets" / name / "result.json").is_file():
                    continue
                if not (out / f"checkpoint-{CHECKPOINTS[-1]}.pt").is_file():
                    run("train-" + name, py + ["-m", "policy_learnware.ale_train", "--mode", str(mode),
                        "--algorithm", algo, "--seed", str(seed), "--out", str(out), "--steps",
                        str(CHECKPOINTS[-1]), "--checkpoints", *map(str, CHECKPOINTS)])
                run("qualify-" + name, quality + ["qualify", "--mode", str(mode), "--algorithm", algo,
                    "--seed", str(seed), "--run", str(out), "--out", str(root)])
    run("judge", quality + ["judge", "--out", str(root)])
    write(state, dict(state="done", slot=slot, result="transfer.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--dmc", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    args = p.parse_args()
    root, dmc, ref = args.root.resolve(), args.dmc.resolve(), args.reference.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with locked(root / "campaign.lock"):
        if (root / "transfer.json").is_file():
            return
        if not ref.is_file():
            raise FileNotFoundError(ref)
        write(root / "plan.json", dict(task="SpaceInvaders", modes=[0, 1], algorithms=["dqn", "c51"],
              seeds=SEEDS, checkpoints_decisions=CHECKPOINTS, dmc=str(dmc), reference=str(ref),
              validation=list(REFERENCES), gpu_limit=1))
        while True:
            progress = dmc_reports(dmc)
            if all(v == "done" for v in progress.values()):
                break
            write(root / "status.json", dict(state="waiting_dmc", transfer=progress))
            time.sleep(30)
        write(root / "status.json", dict(state="waiting_gpu", transfer=progress))
        try:
            with reserve_slot(dmc, args.gpus) as (gpu, slot, fds):
                run_pool(root, ref, gpu, slot, fds)
        except Exception as exc:
            write(root / "status.json", {**read(root / "status.json"), "state": "error", "error": str(exc)})
            raise


if __name__ == "__main__":
    main()
