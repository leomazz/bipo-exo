"""T13: re-optimise an already solved case with the 'grid' objective (BIPO_OBJ; used by the SLSQP
only, all reported metrics exact), starting from its own z as is (no warm-start walk), default
optimiser options. Output: studies/T13_grid/out/<cfg><tag>/.
  python studies/T13_grid/case_grid.py <cfg> [mode=grid] [max_hours=4] [n_workers=4] [tag] [start]
start (optional): z file, relative to studies/, used instead of the case's own z; truncated to the
case's number of variables (e.g. the human part of a B solution as the start of an R case).
'human.npy+exo.npy': human part (z[:18]) from the first file, exo part (z[18:]) from the second.
cfg: A, or any case of runner.TASKS T6 / T7p1 / T8p1 (e.g. B_mu0.24_cf0, B_k3000_b50_p1_cf0).
"""
import os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS_USED = ("T6", "T7p1", "T8p1", "T11")


# CPU affinity (Windows): CPU_AFFINITY_MASK (hex) or, by default on the pesquisador3, logical
# processors 16-31 (efficiency cores). Set before the worker pool starts; child processes inherit it.
AFFINITY_DEFAULT = {"DESKTOP-9PES5ML": "FFFF0000"}


def set_affinity():
    import platform
    mask = os.environ.get("CPU_AFFINITY_MASK") or AFFINITY_DEFAULT.get(platform.node().upper())
    if not mask or os.name != "nt":
        return
    import ctypes
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    ok = k32.SetProcessAffinityMask(ctypes.c_void_p(k32.GetCurrentProcess()), ctypes.c_size_t(int(mask, 16)))
    print(f"CPU affinity mask {mask}: {'ok' if ok else 'FAILED'}", flush=True)


def main(cfg, mode="grid", max_hours=4.0, nw=4, tag="", start=""):
    set_affinity()
    os.environ["BIPO_OBJ"] = mode                       # before gait is imported; workers inherit it
    sys.path.insert(0, str(HERE.parent / "T6_mass"))
    import runner as R
    from concurrent.futures import ProcessPoolExecutor
    if cfg == "A":
        meta, src = {}, R.T1 / "out" / "z_A.npy"
    else:
        hits = [(t, m) for t in TASKS_USED for c, m in R.TASKS[t]["cases"] if c == cfg]
        if hits:
            t, m = hits[0]
            meta = {k: v for k, v in m.items() if k not in ("copy", "fallback", "start_alt", "feas_only")}
            src = R.ROOT / R.TASKS[t]["dir"] / "out" / f"z_{cfg}.npy"
        elif start:                                     # any gait.py case string, with an explicit start
            meta, src = dict(case=cfg), None
        else:
            raise SystemExit(f"{cfg}: not in runner.TASKS {TASKS_USED} and no start given")
    out = HERE / "out" / f"{cfg}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    if start:
        import numpy as np
        n, parts = R.G.n_vars(cfg), start.split("+")      # "human.npy[+exo.npy]"
        z = np.load(HERE.parent / parts[0])[:18]
        if n > 18:                                          # exo part: 2nd file, or the 1st one
            z = np.r_[z, np.load(HERE.parent / parts[-1])[18:n]]
        src = out / f"z_start_{cfg}.npy"
        np.save(src, z)
    meta.update(start=src, warm_start=False, obj=mode, restore_tol=1e-3)   # restore: rejected near-feasible rounds
    R.O.OUT = out; R.O.N_WORKERS = nw; R.MAX_HOURS = max_hours
    with open(out / "progress.log", "a") as log, ProcessPoolExecutor(nw) as pool:
        R.run_case(cfg, meta, out, pool, log)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1] if len(a) > 1 else "grid", float(a[2]) if len(a) > 2 else 4.0,
         int(a[3]) if len(a) > 3 else 4, a[4] if len(a) > 4 else "", a[5] if len(a) > 5 else "")
