"""Queue the paired SpaceInvaders budget comparison and Breakout source pilot."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import os
import fcntl
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

from pool_queue import REPO, environment, gpu_query, locked, read, write


CHECKPOINTS = (5_000_000, 10_000_000)
PANELS = ('space_invaders-previous', 'space_invaders-5000000', 'space_invaders-10000000',
          'breakout-10000000')


def jobs():
    rows = []
    for seed in (501, 502, 503):
        for source in (0, 1):
            for game, mode, algorithm, recipe in (
                ("space_invaders", source, "c51", "current"),
                ("breakout", source * 12, "dqn", "current"),
                ("space_invaders", source, "c51", "dopamine"),
                ("breakout", source * 12, "c51", "current"),
            ):
                key = f"{game}-m{mode}-{algorithm}-{recipe}-r{seed}"
                rows.append(dict(id=key, game=game, mode=mode, algorithm=algorithm, recipe=recipe, seed=seed))
    return rows


def init(root, previous):
    rows = jobs()
    for game in ("space_invaders", "breakout"):
        for step in CHECKPOINTS:
            candidates = [dict(id=row['id'], mode=row['mode'],
                               path=str(root / 'runs' / row['id'] / f'checkpoint-{step}.pt'))
                          for row in rows if row['game'] == game]
            write(root / 'candidates' / f'{game}-{step}.json', candidates)
    if previous:
        old = [read(p) for p in sorted((previous / 'assets').glob('*/result.json'))]
        if len(old) != 12 or not all(Path(x['checkpoint']).is_file() for x in old):
            raise ValueError(f'expected 12 previously reviewed checkpoints in {previous}')
        write(root / 'candidates' / 'space_invaders-previous.json',
              [dict(id=x['candidate'], mode=x['mode'], path=x['checkpoint']) for x in old])
        calibration = read(previous / 'calibration.json')['by_mode']
        write(root / 'space_invaders_floors.json', {m: v['floor'] for m, v in calibration.items()})
    write(root / 'plan.json', rows)
    print(f'{len(rows)} training jobs in {root}')


def train(root, row, slot, env, lock_fd):
    key = row['id']
    out = root / 'runs' / key
    record = root / 'status' / f'{key}.json'
    started = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    metadata = dict(slot=slot, started=started)
    write(record, dict(state='running', **metadata))
    log_path = root / 'logs' / f'{key}.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-u', '-m', 'policy_learnware.ale_train', '--game', row['game'],
           '--mode', str(row['mode']), '--algorithm', row['algorithm'], '--recipe', row['recipe'],
           '--seed', str(row['seed']), '--out', str(out), '--steps', str(CHECKPOINTS[-1]),
           '--checkpoints', *map(str, CHECKPOINTS)]
    with log_path.open('a') as stream:
        print(shlex.join(cmd), file=stream, flush=True)
        result = subprocess.run(cmd, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                pass_fds=(lock_fd,))
    finished = result.returncode == 0 and all((out / f'checkpoint-{n}.pt').is_file() for n in CHECKPOINTS)
    write(record, dict(state='done' if finished else 'failed', seconds=time.monotonic() - start,
                       returncode=result.returncode, **metadata))
    print(slot, key, 'done' if finished else f'failed: {log_path}', flush=True)
    return finished


def idle(gpu):
    if gpu_query(gpu, '--query-compute-apps=pid'):
        return False
    used, utilization = map(int, gpu_query(gpu, '--query-gpu=memory.used,utilization.gpu').split(','))
    return used < 32 and utilization < 10


def worker(root, gpu):
    slot = f'{socket.gethostname().split(".")[0]}-{gpu}'
    rows = read(root / 'plan.json')
    env = environment()
    env.update(CUDA_VISIBLE_DEVICES=gpu_query(gpu, '--query-gpu=uuid'), OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    claims = root / 'claims'
    claims.mkdir(exist_ok=True)
    with locked(root / 'workers' / (slot + '.lock')):
        while True:
            for row in rows:
                key = row['id']
                with (claims / (key + '.lock')).open('a') as handle:
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    record = root / 'status' / f'{key}.json'
                    if record.is_file() and read(record)['state'] in ('done', 'failed'):
                        continue
                    if idle(gpu):
                        print(slot, key, 'starting', flush=True)
                        if not train(root, row, slot, env, handle.fileno()):
                            raise SystemExit(1)
                        continue
                # Leave the job available to workers on other cards while this one is busy.
                print(f'{slot} waiting for idle GPU', flush=True)
                time.sleep(30)
                break
            else:
                return


def status(root):
    states = Counter()
    running = []
    for row in read(root / 'plan.json'):
        key = row['id']
        path = root / 'status' / (key + '.json')
        record = read(path) if path.exists() else dict(state='pending')
        state = record['state']
        states[state] += 1
        if state in ('running', 'failed'):
            progress = ''
            log = root / 'logs' / f'{key}.log'
            if log.exists():
                with log.open('rb') as stream:
                    stream.seek(max(0, os.fstat(stream.fileno()).st_size - 131072))
                    lines = stream.read().decode(errors='replace').splitlines()
                progress = next((line for line in reversed(lines) if line.startswith('step=')), '')
            running.append(f"{state:7} {record['slot']:18} {key} {progress}  logs/{key}.log")
    print(' '.join(f'{s}={states[s]}' for s in ('done', 'running', 'pending', 'failed')))
    for line in running:
        print(line)
    for panel in PANELS:
        manifest = root / 'candidates' / (panel + '.json')
        if not manifest.exists():
            continue
        out = root / 'judges' / panel
        if (out / 'summary.json').exists():
            held = read(out / 'summary.json')['equal_mode_mean']
            print(f"{panel}: done, held-out gain={held['gain']:.2f}, paired 95% CI={held['paired_95ci']}")
        else:
            cells = [read(p) for p in (out / 'cells').glob('*.json')]
            parts = sum(len(phases) for cell in cells for phases in cell['returns'].values())
            ready = sum(Path(x['path']).exists() for x in read(manifest))
            print(f"{panel}: checkpoints={ready}/12, scored candidate/mode/phase={parts}/48")


def judge(root, panel, workers):
    manifest = root / 'candidates' / (panel + '.json')
    candidates = read(manifest)
    while any(not Path(x['path']).is_file() for x in candidates):
        for x in candidates:
            state = root / 'status' / (x['id'] + '.json')
            if state.exists() and read(state)['state'] == 'failed' and not Path(x['path']).is_file():
                raise RuntimeError(f"training failed: {x['id']}; inspect training log")
        time.sleep(45)
    game = panel.rsplit('-', 1)[0]
    out = root / 'judges' / panel
    subprocess.run([sys.executable, '-u', str(REPO / 'scripts/ale_paired_judge.py'), '--game', game,
                    '--candidates', str(manifest), '--out', str(out), '--workers', str(workers)],
                   env=environment(), check=True)
    if game == 'space_invaders' and panel != 'space_invaders-previous':
        floor_path = root / 'space_invaders_floors.json'
        if not floor_path.exists():
            return
        floors = read(floor_path)
        means = read(out / 'summary.json')['candidate_means']
        plan = {row['id']: row for row in read(root / 'plan.json')}
        grouped = {}
        for x in candidates:
            m = str(x['mode'])
            by_seed = grouped.setdefault(f"m{m}-{plan[x['id']]['recipe']}", {})
            score = means[x['id']][m]['holdout']
            by_seed[plan[x['id']]['seed']] = dict(source_holdout=score, above_old_floor=score >= floors[m])
        write(out / 'source_by_recipe.json', dict(floors=floors, groups=grouped))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('init').add_argument('--previous', type=Path)
    commands.add_parser('worker').add_argument('--gpu', type=int, required=True)
    commands.add_parser('status')
    judges = commands.add_parser('judge')
    judges.add_argument('--panel', required=True, choices=PANELS)
    judges.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == 'worker':
        worker(root, args.gpu)
    elif args.command == 'init':
        init(root, args.previous)
    elif args.command == 'judge':
        judge(root, args.panel, args.workers)
    else:
        status(root)


if __name__ == '__main__':
    main()
