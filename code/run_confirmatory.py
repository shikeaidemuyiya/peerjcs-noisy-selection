# -*- coding: utf-8 -*-
"""Confirmatory orchestrator (STAGE 2 / after In-Principle Acceptance only).

Frozen design: 20 primary datasets x 12 scenarios x 10 seeds = 2,400 realizations, L0 pool (39 configs),
305 fits per realization. 8 workers pinned to logical cores 8-15, BELOW_NORMAL priority, resumable via
checkpoints. Pre-declared in-run budget monitoring: at 240 (10%) and 600 (25%) completed realizations,
extrapolate total CPU-hours from cumulative per-realization CPU time; if projection > B_max (750 CPU-h),
cancel pending tasks, write a pause marker and stop for user decision.

Usage:
  python run_confirmatory.py --list-only     # validate task list / counts only (no fitting)
  python run_confirmatory.py --self-test     # end-to-end dry run on tiny synthetic data (not confirmatory)
  python run_confirmatory.py                 # launch / resume the 2,400 confirmatory realizations
Options: --limit N (stop after N freshly scheduled tasks, for staged launches).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import ctypes
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = r"D:\trae-workspace\projects\peerjcs-noisy-selection"
CODE = os.path.join(ROOT, "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

CORE_MASK = sum(1 << i for i in range(8, 16))  # logical cores 8..15
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
WORKERS = 8
MONITOR_NODES = {240: "10%", 600: "25%"}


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


def log(msg, log_path=None):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if log_path:
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def checkpoint_path(check_dir, task):
    ds, scen, seed = task
    return os.path.join(check_dir, f"{ds}__{scen}__seed{seed}.json")


def run_task(task):
    """Run (or reuse) one realization. Returns dict with status, wall_s, cpu_s, n_fits."""
    ds, scen, seed = task
    check_dir = os.environ.get("PEERJCS_CHECKPOINT_DIR")
    fn = checkpoint_path(check_dir, task)
    if os.path.exists(fn):
        try:
            with open(fn, encoding="utf-8") as f:
                r = json.load(f)
            cpu_cached = float(r.get("wall_seconds") or sum((r.get("fit_seconds") or {}).values()))
            return {"task": task, "status": "cached", "wall_s": r.get("wall_seconds"),
                    "cpu_s": cpu_cached, "n_fits": r.get("n_fits")}
        except Exception:
            pass
    try:
        from run_one import run_realization
        t0 = time.time()
        c0 = time.process_time()
        rec = run_realization(ds, scen, seed, level=0, write=True)
        cpu = time.process_time() - c0
        return {"task": task, "status": "done", "wall_s": time.time() - t0, "cpu_s": cpu,
                "n_fits": rec["n_fits"]}
    except Exception as e:
        return {"task": task, "status": "error", "error": f"{type(e).__name__}: {e}",
                "tb": traceback.format_exc()[-1500:]}


def aggregate(check_dir, out_jsonl):
    rows, names = [], []
    for fn in sorted(os.listdir(check_dir)):
        if not fn.endswith(".json"):
            continue
        try:
            with open(os.path.join(check_dir, fn), encoding="utf-8") as f:
                rows.append(json.load(f))
            names.append(fn)
        except Exception as e:
            print("aggregate skip", fn, e, flush=True)
    tmp = out_jsonl + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out_jsonl)
    return len(rows)


def build_tasks(names_n):
    """Order: scenario -> seed -> dataset, so that the 240- and 600-realization monitoring
    nodes (10% / 25%) cover all 20 datasets (and at 600, three scenario blocks), making the
    simple linear CPU extrapolation representative instead of biased by the largest datasets."""
    from config import CONFIRMATORY_SCENARIOS, CONFIRMATORY_SEEDS
    return [(ds, sc, sd) for sc in CONFIRMATORY_SCENARIOS for sd in CONFIRMATORY_SEEDS
            for ds, _ in names_n]


def execute(tasks, check_dir, proc_dir, out_jsonl, monitor_json, status_json, log_path,
            limit_cpu_h, limit_tasks=None, n_workers=WORKERS, progress_every=25):
    os.environ["PEERJCS_CHECKPOINT_DIR"] = check_dir
    os.environ["PEERJCS_PROC_DIR"] = proc_dir
    os.makedirs(check_dir, exist_ok=True)
    _set_proc()

    # cumulative CPU: count checkpoints already on disk as cached (use stored wall_seconds as CPU proxy)
    cached_on_disk = []
    for t in tasks:
        fn = checkpoint_path(check_dir, t)
        if os.path.exists(fn):
            try:
                with open(fn, encoding="utf-8") as f:
                    r = json.load(f)
                cached_on_disk.append((t, float(r.get("wall_seconds") or 0.0)))
            except Exception:
                pass
    total = len(tasks)
    cum_cpu = sum(c for _, c in cached_on_disk)
    done = 0
    fresh_done = 0
    errors = []
    monitors = []
    if os.path.exists(monitor_json):
        try:
            with open(monitor_json, encoding="utf-8") as f:
                monitors = json.load(f)
        except Exception:
            monitors = []
    monitor_done = {int(m.get("node")) for m in monitors if isinstance(m, dict) and "node" in m}
    paused = False
    pause_info = None
    t_all = time.time()
    log(f"start: tasks={total} on_disk_cached={len(cached_on_disk)} workers={n_workers} "
        f"cores=8-15(0x{CORE_MASK:X}) B_max={limit_cpu_h} CPU-h check_dir={check_dir}", log_path)

    def check_monitor(done_count):
        nonlocal paused, pause_info
        for node, label in MONITOR_NODES.items():
            if done_count >= node and node not in monitor_done:
                monitor_done.add(node)
                proj = (cum_cpu * total / done_count) / 3600.0
                avg = cum_cpu / done_count / 3600.0
                rec = {"node": node, "label": label, "completed": done_count, "total": total,
                       "cum_cpu_h": cum_cpu / 3600.0, "avg_cpu_h_per_realization": avg,
                       "projected_total_cpu_h": proj, "b_max_cpu_h": limit_cpu_h,
                       "elapsed_min": (time.time() - t_all) / 60.0,
                       "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "within_budget": proj <= limit_cpu_h}
                monitors.append(rec)
                with open(monitor_json, "w", encoding="utf-8") as f:
                    json.dump(monitors, f, ensure_ascii=False, indent=1)
                log(f"MONITOR {label} ({node} realizations): cum_cpu={rec['cum_cpu_h']:.2f} h, "
                    f"avg={avg:.4f} h/real, projected={proj:.1f} CPU-h vs B_max={limit_cpu_h}: "
                    f"{'OK' if rec['within_budget'] else 'EXCEEDS -> PAUSE'}", log_path)
                if not rec["within_budget"] and not paused:
                    paused = True
                    pause_info = rec
                    with open(os.path.join(os.path.dirname(status_json), "confirmatory_PAUSED_BUDGET.json"),
                              "w", encoding="utf-8") as f:
                        json.dump(rec, f, ensure_ascii=False, indent=1)
                    log("BUDGET PAUSE: pending tasks cancelled; report to user for decision.", log_path)

    # note: cached tasks are already reflected in cum_cpu; check unrecorded monitor nodes at start
    # (do NOT pre-set `done`: cached tasks are replayed as futures below and counted there exactly once)
    if len(cached_on_disk) >= min(MONITOR_NODES):
        check_monitor(len(cached_on_disk))

    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker) as ex:
        futs = {} if paused else {ex.submit(run_task, t): t for t in tasks}
        for fu in as_completed(futs):
            if paused:
                break
            try:
                res = fu.result()
            except Exception as e:
                res = {"task": futs[fu], "status": "error", "error": str(e), "cpu_s": 0.0}
            done += 1
            if res["status"] != "cached":
                fresh_done += 1
            # cached tasks were already counted in cum_cpu from the on-disk pre-scan; do not double count
            cpu = 0.0 if res["status"] == "cached" else float(res.get("cpu_s") or 0.0)
            cum_cpu += cpu
            if res["status"] == "error":
                errors.append(res)
                log(f"[{done}/{total}] ERROR {res['task']} {res['error']}", log_path)
            else:
                if done % progress_every == 0 or done <= 3:
                    proj = (cum_cpu * total / done) / 3600.0 if done else float("nan")
                    log(f"[{done}/{total}] {res['status']} {res['task']} wall={res.get('wall_s', 0):.0f}s "
                        f"cpu={cpu:.0f}s fits={res.get('n_fits')} | cum={cum_cpu/3600:.2f}h proj={proj:.1f}h",
                        log_path)
            check_monitor(done)
            if paused:
                break
            if limit_tasks is not None and fresh_done >= limit_tasks:
                log(f"limit_tasks={limit_tasks} reached; stopping (resumable).", log_path)
                break
        if paused:
            for f in futs:
                f.cancel()
    if paused:
        for fu in list(futs):
            fu.cancel()

    n_agg = aggregate(check_dir, out_jsonl) if os.path.isdir(check_dir) else 0
    if errors:
        with open(os.path.join(ROOT, "logs", "confirmatory_errors.json"), "w", encoding="utf-8") as f:
            json.dump(errors, f, ensure_ascii=False, indent=1)
    status = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "total_tasks": total,
              "completed_this_run": done, "fresh_this_run": fresh_done, "aggregated": n_agg,
              "errors": len(errors), "paused": paused, "pause_info": pause_info,
              "monitor_nodes_done": sorted(monitor_done),
              "cum_cpu_h": cum_cpu / 3600.0,
              "elapsed_min": (time.time() - t_all) / 60.0}
    with open(status_json, "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, indent=1)
    log(f"END: fresh={fresh_done} done_total={done} aggregated={n_agg} errors={len(errors)} paused={paused} "
        f"elapsed={(time.time()-t_all)/60:.1f} min", log_path)
    return status


def load_primary_names():
    fz = os.path.join(ROOT, "data", "frozen", "confirmatory_datasets_frozen.json")
    with open(fz, encoding="utf-8") as f:
        j = json.load(f)
    recs = j["primary_binary"] + j["primary_multiclass"]
    return [(r["name"], int(r["n"])) for r in recs]


def self_test():
    """End-to-end dry run on tiny synthetic data (NOT a confirmatory dataset, NOT empirical)."""
    proc_dir = os.path.join(ROOT, "data", "processed_selftest")
    check_dir = os.path.join(ROOT, "checkpoints", "_selftest")
    os.makedirs(proc_dir, exist_ok=True)
    rng = np.random.RandomState(12345)
    n, d, K = 480, 5, 3
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (np.arange(n) % K).astype(np.int16)
    for k in range(K):
        X[y == k, 0] += 1.0 * k
    np.savez_compressed(os.path.join(proc_dir, "_selftest.npz"), X=X, y=y,
                        feature_names=np.array([f"f{i}" for i in range(d)], dtype=object),
                        classes=np.array(["0", "1", "2"], dtype=object))
    tasks = [("_selftest", "N0", 0)]
    status = execute(tasks, check_dir, proc_dir,
                     os.path.join(ROOT, "results", "selftest_realizations.jsonl"),
                     os.path.join(ROOT, "results", "selftest_budget_monitor.json"),
                     os.path.join(ROOT, "results", "selftest_status.json"),
                     os.path.join(ROOT, "logs", "selftest_confirmatory.log"),
                     limit_cpu_h=750.0, n_workers=1, progress_every=1)
    fn = checkpoint_path(check_dir, tasks[0])
    rec = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    print("SELF_TEST:", json.dumps({"status": status, "checkpoint_exists": os.path.exists(fn),
                                    "n_fits": rec.get("n_fits"), "pool_size": rec.get("pool_size"),
                                    "n_selectors": len(rec.get("selectors", {}))}, ensure_ascii=False))
    assert os.path.exists(fn), "self-test checkpoint missing"
    assert rec.get("n_fits") == 305, rec.get("n_fits")
    assert rec.get("pool_size") == 39, rec.get("pool_size")
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    names_n = load_primary_names()
    tasks = build_tasks(names_n)
    if args.list_only:
        from config import CONFIRMATORY_SCENARIOS, CONFIRMATORY_SEEDS, B_MAX_CPU_H
        print(json.dumps({"datasets": len(names_n), "scenarios": CONFIRMATORY_SCENARIOS,
                          "seeds": CONFIRMATORY_SEEDS, "tasks": len(tasks),
                          "unique_tasks": len(set(tasks)), "b_max_cpu_h": B_MAX_CPU_H,
                          "first5": tasks[:5], "last3": tasks[-3:]}, ensure_ascii=False, indent=1))
        assert len(tasks) == 2400 and len(set(tasks)) == 2400
        return
    from config import B_MAX_CPU_H
    execute(tasks, os.path.join(ROOT, "checkpoints", "confirmatory"),
            os.path.join(ROOT, "data", "processed_confirmatory"),
            os.path.join(ROOT, "results", "confirmatory_realizations.jsonl"),
            os.path.join(ROOT, "results", "confirmatory_budget_monitor.json"),
            os.path.join(ROOT, "results", "confirmatory_status.json"),
            os.path.join(ROOT, "logs", "run_confirmatory.log"),
            limit_cpu_h=B_MAX_CPU_H, limit_tasks=args.limit)


if __name__ == "__main__":
    main()
