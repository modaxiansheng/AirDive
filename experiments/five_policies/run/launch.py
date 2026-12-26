"""python3 run/launch.py PHASE [--policy NAME ...] [--start NAME] [--card N] [--workers K]
Runs the episodes of a phase on one card: one policy server and K simulator workers, one policy after the other. Standard library only, FIVE_HOME must be set.

PHASE     trial (720 episodes), counted (10,800) or rerun (first 200 only, 600 listed)
--policy  Pi0.5 OpenVLA-OFT-R OpenVLA-OFT-S X-VLA SmolVLA (default: all five)
--start   one start, for example s0r-v275: its three branches none, look and restart. The names are the middle part of the episode ids in analysis/lists
--workers simulator processes (default: those of the study, 5 to 8). One worker is enough for one start

Rows go to $FIVE_HOME/data/PHASE/out. An episode that has a row is not run again, so a stopped launch can be repeated. Two launches on two cards share the work.
Ctrl-C ends after the running episodes. Written for this release. It replaces the queue of our shared server."""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time

import common

WORKERS = {'Pi0.5': 5, 'OpenVLA-OFT-R': 8, 'OpenVLA-OFT-S': 8, 'X-VLA': 8, 'SmolVLA': 6}
S, H = common.S, common.H


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('phase', choices=list(common.LIST))
    a.add_argument('--policy', nargs='+', choices=list(common.POLICY), default=list(common.POLICY))
    a.add_argument('--start', default='')
    a.add_argument('--card', type=int, default=0)
    a.add_argument('--workers', type=int)
    a = a.parse_args()
    if a.card < 0 or (a.workers is not None and a.workers < 1):
        a.error("select a nonnegative card and at least one worker")
    if not H.is_absolute() or not H.is_dir():
        a.error("set FIVE_HOME to an existing absolute directory")
    for x in ('control', 'logs', 'pids', 'sock', 'tmp', 'tmp_policy'):
        (H / x).mkdir(exist_ok=True)
    data, _ = common.folder(a.phase)
    asked = []
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: asked.append(1))

    def left(policy):
        rows = [r for r in common.rows(a.phase) if r['policy'] == policy and a.start in ('', r['eid'].split('-', 1)[1].rsplit('-', 2)[0])]
        if not rows:
            sys.exit(f'no episode of {policy} with the start {a.start!r} in the list {a.phase}')
        return sum(not (data / 'out' / f"{r['eid']}.json").exists() for r in rows)

    failed = 0
    for policy in a.policy:
        n = left(policy)
        if not n or asked:
            print(policy, 'nothing left' if not n else 'not started')
            continue
        tag = f'c{a.card}-{os.getpid()}'
        sock, stop = H / 'sock' / f'{tag}.sock', H / 'control' / f'{tag}.stop'
        stop.unlink(missing_ok=True)
        print(time.strftime('%T'), policy, n, 'episodes to run. Loading the policy.', flush=True)
        server = subprocess.run(['bash', str(S / 'policy/serve.sh'), common.POLICY[policy], str(a.card), str(sock)],
                                env={**os.environ, 'OWNER': str(os.getpid())}, stdin=subprocess.DEVNULL, start_new_session=True, capture_output=True, text=True)
        if server.returncode:
            print(server.stdout[-3000:], server.stderr[-1000:], f'{policy}: the server did not start. Log: {H}/logs/server-{tag}.log', sep='\n')
            failed = 1
            continue
        weights = json.loads(server.stdout.split('READY', 1)[1].splitlines()[0])['weights_sha']
        with open(S / 'policy/weights.tsv', newline='', encoding='utf8') as f:
            known = {r['policy']: r['folder_sha256'] for r in csv.DictReader(f, delimiter='\t')}
        if weights != known[policy]:
            Path(str(sock) + '.stop').touch()
            sys.exit(f"{policy}: loaded files differ from the release manifest")
        print(time.strftime('%T'), 'ready, file digest matches release', flush=True)
        jobs = []
        for i in range(min(n, a.workers or WORKERS[policy])):
            tmp = H / 'tmp' / f'{tag}-{i}'
            tmp.mkdir(parents=True, exist_ok=True)
            live = tmp / 'live'
            live.write_text('')
            with open(H / 'logs' / f'worker-{tag}-{i}.log', 'a') as log:
                p = subprocess.Popen(['bash', str(S / 'run/worker.sh'), str(tmp), str(a.card), '--phase', a.phase, '--policy', policy, '--sock', str(sock),
                                      '--stop', str(stop), '--live', str(live), '--owner', str(os.getpid()), '--start', a.start],
                                     stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
            (H / 'pids' / f'worker-{tag}-{i}.pid').write_text(f'{p.pid}\n')
            jobs.append((p, live, i))
        said = time.time()
        try:
            while any(p.poll() is None for p, _, _ in jobs):
                time.sleep(1)
                if asked:
                    stop.touch()
                for p, live, i in jobs:
                    if p.poll() is None and time.time() - live.stat().st_mtime > 600:       # no sign of life for 10 minutes
                        print('worker', i, 'hangs and is ended')
                        p.kill()
                if time.time() - said > 60:
                    said = time.time()
                    print(time.strftime('%T'), policy, left(policy), 'episodes left', flush=True)
        finally:
            stop.touch()
            for p, _, i in jobs:
                p.wait()
                (H / 'pids' / f'worker-{tag}-{i}.pid').unlink(missing_ok=True)
            pid = H / 'pids' / f'server-{tag}.pid'
            for _ in range(60):
                if not pid.exists():
                    break
                (H / 'sock' / f'{tag}.sock.stop').touch()
                time.sleep(1)
            (H / 'sock' / f'{tag}.sock.stop').unlink(missing_ok=True)
            stop.unlink(missing_ok=True)
        m = left(policy)
        failed |= m > 0
        print(time.strftime('%T'), policy, 'done' if not m else f'{m} episodes have no row, see {H}/logs/worker-{tag}-*.log', flush=True)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
