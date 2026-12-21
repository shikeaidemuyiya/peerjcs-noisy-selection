# -*- coding: utf-8 -*-
"""Pilot orchestrator: 4 datasets x 4 scenarios x 2 seeds = 32 realizations on 8 workers
pinned to logical cores 8-15, BELOW_NORMAL priority, resumable via checkpoints."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import ctypes
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = r"D:\trae-workspace\projects\peerjcs-noisy-selection"
CHECK_DIR = os.path.join(ROOT, "checkpoints", "pilot")
RESULTS = os.path.join(ROOT, "results")
LOG = os.path.join(ROOT, "logs", "run_pilot.log")
os.makedirs(CHECK_DIR, exist_ok=True)

CORE_MASK = sum(1 << i for i in range(8, 16))  # logical cores 8..15
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def _set_proc():
    try:
        k32 = ctypes.windll.kernel32
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.c_size_t(CORE_MASK))
        k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
        return True
    except Exception:
        return False


def init_worker():
    _set_proc()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


def run_task(task):
    ds, scen, seed = task
    fn = os.path.join(CHECK_DIR, f"{ds}__{scen}__seed{seed}.json")
    if os.path.exists(fn):
        try:
            with open(fn, encoding="utf-8") as f:
                r = json.load(f)
            return {"task": task, "status": "cached", "wall_s": r.get("wall_seconds"), "n_fits": r.get("n_fits")}
        except Exception:
            pass
    try:
        from run_one import run_realization
        t0 = time.time()
        rec = run_realization(ds, scen, seed, level=0, write=True)
        return {"task": task, "status": "done", "wall_s": time.time() - t0, "n_fits": rec["n_fits"]}
    except Exception as e:
        return {"task": task, "status": "error", "error": f"{type(e).__name__}: {e}",
                "tb": traceback.format_exc()[-1500:]}


def aggregate():
    rows = []
    for fn in sorted(os.listdir(CHECK_DIR)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(CHECK_DIR, fn), encoding="utf-8") as f:
            r = json.load(f)
        rows.append(r)
    out = os.path.join(RESULTS, "pilot_realizations.jsonl")
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    return len(rows)


def main():
    _set_proc()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from config import PILOT_DATASETS, PILOT_SCENARIOS, PILOT_SEEDS

    tasks = [(ds, sc, sd) for ds in PILOT_DATASETS for sc in PILOT_SCENARIOS for sd in PILOT_SEEDS]
    # longest-processing-time-first heuristic (largest n first)
    tasks.sort(key=lambda t: -PILOT_DATASETS[t[0]]["n"])
    log(f"total tasks={len(tasks)} workers=8 cores=8-15(0x{CORE_MASK:X}) priority=BELOW_NORMAL")
    t_all = time.time()
    done = 0
    errors = []
    with ProcessPoolExecutor(max_workers=8, initializer=init_worker) as ex:
        futs = {ex.submit(run_task, t): t for t in tasks}
        for fu in as_completed(futs):
            try:
                res = fu.result()
            except Exception as e:
                res = {"task": futs[fu], "status": "error", "error": str(e)}
            done += 1
            if res["status"] == "error":
                errors.append(res)
                log(f"[{done}/{len(tasks)}] ERROR {res['task']} {res['error']}")
            else:
                log(f"[{done}/{len(tasks)}] {res['status']} {res['task']} wall={res.get('wall_s', 0):.0f}s fits={res.get('n_fits')}")
    n = aggregate()
    log(f"ALL DONE in {(time.time()-t_all)/60:.1f} min; aggregated={n}; errors={len(errors)}")
    if errors:
        with open(os.path.join(ROOT, "logs", "pilot_errors.json"), "w", encoding="utf-8") as f:
            json.dump(errors, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
