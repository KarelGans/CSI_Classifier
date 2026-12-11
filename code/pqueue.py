"""Parallel GPU job queue.

Each non-empty line of jobs/<queue>.txt is a train.py argument string. Up to --k jobs run at once.
A new job starts only when the GPU has at least --min_free_mib free (the GPU is shared with other
users' processes), and at most one job starts every --gap seconds so its memory shows up before the
next check. Lines can be appended while it runs. Finished lines go to jobs/<queue>.done.
"""
import argparse, os, subprocess, time, datetime

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--queue", default="par")
p.add_argument("--k", type=int, default=3)
p.add_argument("--min_free_mib", type=int, default=13000)
p.add_argument("--gap", type=int, default=120)
a = p.parse_args()

qf = os.path.join(WS, "jobs", f"{a.queue}.txt")
df = os.path.join(WS, "jobs", f"{a.queue}.done")
lf = os.path.join(WS, f"logs_queue_{a.queue}.txt")
os.makedirs(os.path.join(WS, "logs"), exist_ok=True)
open(qf, "a").close()
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")


def log(msg):
    line = f"{datetime.datetime.now():%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    open(lf, "a").write(line + "\n")


def free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])


def pop():
    L = open(qf).read().splitlines()
    for i, l in enumerate(L):
        if l.strip() and not l.strip().startswith("#"):
            del L[i]
            open(qf, "w").write("\n".join(L) + ("\n" if L else ""))
            return l.strip()
    return None


def n_training():
    """Number of this user's train.py processes (also counts jobs started before a queue restart)."""
    out = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "args="], capture_output=True, text=True).stdout
    return sum(1 for l in out.splitlines() if "/code/train.py" in l and "python" in l.split()[0])


def pending():
    return any(l.strip() and not l.strip().startswith("#") for l in open(qf))


running, last = {}, 0.0
while True:
    for pr in list(running):
        if pr.poll() is not None:
            line = running.pop(pr)
            log(f"END({pr.returncode}) {line}")
            open(df, "a").write(f"{datetime.datetime.now():%m-%d %H:%M} END({pr.returncode}) {line}\n")
    if not running and not pending() and n_training() == 0:
        log("queue empty, exiting")
        break
    if n_training() < a.k and pending() and time.time() - last > a.gap:
        fm = free_mib()
        if fm >= a.min_free_mib:
            line = pop()
            if line:
                name = "".join(ch if ch.isalnum() or ch in "._" else "_" for ch in line.replace("-", ""))[:120]
                fh = open(os.path.join(WS, "logs", f"{name}.log"), "w")
                pr = subprocess.Popen([os.path.join(WS, ".venv", "bin", "python"), os.path.join(WS, "code", "train.py")]
                                      + line.split(), stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=WS)
                running[pr] = line
                last = time.time()
                log(f"START (free {fm} MiB, running {len(running)}) {line}")
    time.sleep(15)
