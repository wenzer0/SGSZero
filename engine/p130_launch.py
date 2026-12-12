import subprocess, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, '.venv', 'Scripts', 'python.exe')
procs = []
for i in range(4):
    sidx = i * 400000
    logp = os.path.join(ROOT, f'p130_w{i}.log')
    log = open(logp, 'w', encoding='utf-8')
    p = subprocess.Popen([PY, os.path.join(ROOT, 'engine', 'p130_douzero_fullrule.py'),
                          '--worker-id', str(i), '--games', '250000',
                          '--seed-start', str(sidx),
                          '--ckpt-at', '25000,75000,150000,250000',
                          '--log-every', '25000'],
                         stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    procs.append((i, p, log))
    print('started', i, p.pid, flush=True)
for i, p, log in procs:
    rc = p.wait()
    log.close()
    print('worker', i, 'exit', rc, flush=True)
print('ALL DONE', flush=True)
