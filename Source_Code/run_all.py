"""Run all experiments through a memory-aware queue: run_all.py [max_parallel]
Finished runs (existing JSON results) are skipped, so the queue can be restarted after an interruption."""
import ctypes, json, subprocess, sys, time
from pathlib import Path
RESULTS = Path(__file__).resolve().parents[1] / "Results"
class MS(ctypes.Structure): _fields_ = [("l", ctypes.c_ulong), ("p", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in "abcdefg"]
def free_gb():                                             # smaller of free physical memory and free commit charge
    m = MS(); m.l = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return min(m.b, m.d) / 2**30
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
J = [(f"nbaiot_main_{d}_s0", ["02_nbaiot.py", d, 0]) for d in range(9)] + [(f"iot23_W{w}_s{s}", ["03_iot23.py", w, s]) for s in range(5) for w in (600, 60)] \
    + [(f"nbaiot_main_{d}_s{s}", ["02_nbaiot.py", d, s]) for s in (1, 2) for d in range(9)] + [(f"nbaiot_abl_{d}_s0", ["02_nbaiot.py", d, 0, "ablation"]) for d in range(9)]
def valid(p):                                                # a file cut off by a power failure does not count as finished
    try: s = open(p).read(); json.loads(s); return "_abl_" in p.name or "Hybrid-Adv" in s
    except (OSError, ValueError): return False
J = [j for j in J if not valid(RESULTS / f"{j[0]}.json")]; run = []; logs = RESULTS / "logs"; logs.mkdir(exist_ok=True); last = 0
while J or run:
    for r in run[:]:
        if r[1].poll() is not None: run.remove(r); print(time.strftime("%H:%M:%S"), r[0], "exit", r[1].returncode, flush=True)
    if J and len(run) < N and time.time() - last > 25 and free_gb() > 4.0:
        n, a = J.pop(0); run.append((n, subprocess.Popen([sys.executable, *map(str, a)], stdout=open(logs / f"{n}.txt", "w"), stderr=subprocess.STDOUT))); last = time.time()
    time.sleep(3)
print("ALL DONE")
