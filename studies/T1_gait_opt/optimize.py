"""T1 -- optimise a periodic HZD gait for A, B, C at the same period and step length.

  python studies/T1_gait_opt/optimize.py [A B C]     (default: all, in this order)
Per configuration: SLSQP (min human W+/m s.t. periodicity, T, L, torque, friction,
clearance) with parallel forward-difference Jacobians -> least_squares polish of the
periodicity (|x_{k+1} - x_k| < 1e-6) -> 30-step validation. B and C are warm-started from
the A solution (exo state taken from a short walk). Results in out/.
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import OptimizeResult, minimize, least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gait as G

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
N_WORKERS = 2
FD_H = 1e-5


def _eval(args):
    z, cfg = args
    r = G.evaluate_step(z, cfg)
    return r.get("J_obj", r["J"]), r["eq"], r["ineq"]       # J_obj only if BIPO_OBJ is set (T12)


class Problem:
    """Caches evaluations; computes value + forward-difference Jacobian in parallel."""
    def __init__(self, cfg, pool, log):
        self.cfg, self.pool, self.log = cfg, pool, log
        self.cache, self.jcache = {}, {}
        self.n_eval = 0; self.t0 = time.time(); self.it = 0
        self.deadline = None; self.z_last = None

    def val(self, z):
        k = z.tobytes()
        if k not in self.cache:
            self.cache[k] = _eval((z, self.cfg)); self.n_eval += 1
        return self.cache[k]

    def jac(self, z):
        k = z.tobytes()
        if k not in self.jcache:
            f0 = self.val(z)
            h = FD_H * np.maximum(1.0, np.abs(z))
            pts = [z + h[i] * np.eye(len(z))[i] for i in range(len(z))]
            res = list(self.pool.map(_eval, [(p, self.cfg) for p in pts]))
            self.n_eval += len(pts)
            dJ = np.array([(r[0] - f0[0]) / h[i] for i, r in enumerate(res)])
            dE = np.array([(r[1] - f0[1]) / h[i] for i, r in enumerate(res)]).T
            dI = np.array([(r[2] - f0[2]) / h[i] for i, r in enumerate(res)]).T
            self.jcache[k] = (dJ, dE, dI)
        return self.jcache[k]

    def callback(self, z):
        self.it += 1
        J, E, I = self.val(z)
        msg = (f"[{self.cfg}] it {self.it:3d}  J={J:9.4f} J/m  |eq|max={np.abs(E).max():.2e}  "
               f"min ineq={I.min():+.2e}  evals={self.n_eval}  {time.time() - self.t0:7.0f}s")
        print(msg, flush=True); self.log.write(msg + "\n"); self.log.flush()
        np.save(OUT / f"z_{self.cfg}_last.npy", z)
        self.z_last = np.array(z)
        if self.deadline is not None and time.time() > self.deadline:
            raise TimeLimit


class TimeLimit(Exception):
    """Raised by Problem.callback when the optional max_hours of solve_slsqp is reached."""


def bounds(z0, cfg):
    lo = z0.copy(); hi = z0.copy()
    lo[:16] -= 0.8; hi[:16] += 0.8
    lo[16], hi[16] = 0.8, 1.45
    lo[17], hi[17] = -5.0, -0.2
    if G.has_exo(cfg):
        lo[18:23], hi[18:23] = -0.2, 0.2
        lo[23:28], hi[23:28] = -15.0, 15.0
        lo[28:30], hi[28:30] = -0.03, 0.03
        # boxes extended to contain the start (misaligned cuffs put the exo state outside them)
        m = np.r_[np.full(5, 0.1), np.full(5, 5.0), np.full(2, 0.02)]
        lo[18:30] = np.minimum(lo[18:30], z0[18:30] - m); hi[18:30] = np.maximum(hi[18:30], z0[18:30] + m)
    return list(zip(lo, hi))


def _say(log, msg):
    print(msg, flush=True); log.write(msg + "\n"); log.flush()


def feasibility(pb, z0, cfg, log, max_nfev=60, z_ref=None):
    """Phase 1: trust-region least squares on [eq, min(ineq, 0)] (bounded steps).
    max_nfev: iteration cap (default 60); z_ref: point the global box is built around
    (default z0; a repeated feasibility keeps the box of the original start)."""
    def r(z):
        _, E, I = pb.val(z)
        return np.r_[E, 3 * np.minimum(I, 0)]

    def jr(z):
        _, E, I = pb.val(z)
        _, dE, dI = pb.jac(z)
        return np.vstack([dE, 3 * dI * (I < 0)[:, None]])
    lo, hi = np.array(bounds(z0 if z_ref is None else z_ref, cfg)).T
    sol = least_squares(r, z0 if z_ref is None else np.clip(z0, lo, hi), jac=jr, bounds=(lo, hi), x_scale="jac", xtol=1e-12,
                        ftol=1e-12, gtol=1e-12, max_nfev=max_nfev)
    z = sol.x
    _, E, I = pb.val(z)
    _say(log, f"[{cfg}] feasibility: |eq|max={np.abs(E).max():.2e} min ineq={I.min():+.2e} "
              f"J={pb.val(z)[0]:.3f} ({sol.nfev} it, {time.time() - pb.t0:.0f}s)")
    return z


def solve_slsqp(cfg, z0, pool, log, rounds=25, delta0=0.1, maxiter=25, max_hours=None,
                delta_max=0.4, feas_nfev=60, feas_retry_tol=None, hours_after_feas=False,
                restore_tol=None, restore_nfev=20):
    """Phase 1 (feasibility) + phase 2: SLSQP in a moving box |z - zc| <= delta (sequential
    trust region): accept a round if it stays feasible, shrink delta otherwise.
    max_hours (optional): stop SLSQP after that wall time; the last iterate is accepted by the
    usual round test and the returned result has status 99 (stopped by time).
    Optional (T11, D cases; the defaults reproduce the original behaviour):
      delta_max       cap of the trust-region box growth (default 0.4)
      feas_nfev       max_nfev of the feasibility phase (default 60)
      feas_retry_tol  if set and |eq|max > feas_retry_tol after the feasibility phase, repeat it
                      once from its result (same global box)
      hours_after_feas  max_hours counted from the end of the feasibility phase instead of the start
    Optional (T13; default None = original behaviour):
      restore_tol     a rejected round whose end point has viol < restore_tol and lower J is pulled
                      back to feasibility (least squares, restore_nfev iterations) and accepted if it
                      is then feasible (same test) with J still lower than the current point
    The result carries feas_time_s (wall time of the feasibility phase) and eq_start (|eq|max at z0)."""
    pb = Problem(cfg, pool, log)
    if max_hours is not None and not hours_after_feas:
        pb.deadline = pb.t0 + max_hours * 3600
    eq_start = float(np.abs(pb.val(z0)[1]).max())
    zc = feasibility(pb, z0, cfg, log, max_nfev=feas_nfev)
    if feas_retry_tol is not None and np.abs(pb.val(zc)[1]).max() > feas_retry_tol:
        _say(log, f"[{cfg}] |eq|max > {feas_retry_tol:g} after feasibility: repeating it once")
        zc = feasibility(pb, zc, cfg, log, max_nfev=feas_nfev, z_ref=z0)
    feas_time_s = time.time() - pb.t0
    if max_hours is not None and hours_after_feas:
        pb.deadline = time.time() + max_hours * 3600
    gb_lo, gb_hi = np.array(bounds(z0, cfg)).T
    delta = delta0; res = None
    viol = lambda z: max(np.abs(pb.val(z)[1]).max(), -min(pb.val(z)[2].min(), 0))
    for k in range(rounds):
        scale = np.ones_like(zc)
        scale[23:28] = 10.0                             # exo joint velocities [rad/s]
        lo =np.maximum(gb_lo, zc - delta * scale); hi = np.minimum(gb_hi, zc + delta * scale)
        cons = [dict(type="eq", fun=lambda z: pb.val(z)[1], jac=lambda z: pb.jac(z)[1]),
                dict(type="ineq", fun=lambda z: pb.val(z)[2], jac=lambda z: pb.jac(z)[2])]
        try:
            res = minimize(lambda z: pb.val(z)[0], zc, jac=lambda z: pb.jac(z)[0], method="SLSQP",
                           bounds=list(zip(lo, hi)), constraints=cons, callback=pb.callback,
                           options=dict(maxiter=maxiter, ftol=1e-8))
        except TimeLimit:
            res = OptimizeResult(x=pb.z_last, status=99, success=False,
                                 message=f"stopped by time limit ({max_hours} h)")
        zn = res.x
        Jc, Jn, vc, vn = pb.val(zc)[0], pb.val(zn)[0], viol(zc), viol(zn)
        accept = vn < max(1e-6, 2 * vc) and (Jn < Jc - 1e-6 or vn < vc)
        _say(log, f"[{cfg}] round {k:2d} delta={delta:.3f}  J {Jc:.4f} -> {Jn:.4f}  viol {vc:.1e} -> {vn:.1e}"
                  f"  {'accept' if accept else 'reject'}  ({res.message})  {time.time() - pb.t0:.0f}s")
        if not accept and restore_tol is not None and vn < restore_tol and Jn < Jc - 1e-6:
            zr = feasibility(pb, zn, cfg, log, max_nfev=restore_nfev, z_ref=z0)
            Jr, vr = pb.val(zr)[0], viol(zr)
            accept = vr < max(1e-6, 2 * vc) and Jr < Jc - 1e-6
            _say(log, f"[{cfg}] restore from round end: J {Jn:.4f} -> {Jr:.4f}  viol {vn:.1e} -> {vr:.1e}"
                      f"  {'accept' if accept else 'reject'}  {time.time() - pb.t0:.0f}s")
            if accept:
                zn = zr
        if res.status == 99:
            if accept:
                zc = zn
                np.save(OUT / f"z_{cfg}_last.npy", zc)
            break
        if accept:
            moved = np.abs(zn - zc).max()
            zc = zn
            np.save(OUT / f"z_{cfg}_last.npy", zc)
            if res.status == 0 and moved < 0.5 * delta * scale.min():
                break                                   # converged inside the box
            if moved > 0.9 * delta * scale.min():
                delta = min(delta * 1.5, delta_max)
        else:
            delta *= 0.4
            if delta < 1e-3:
                break
    _say(log, f"[{cfg}] SLSQP done: J={pb.val(zc)[0]:.4f} viol={viol(zc):.1e} evals={pb.n_eval}")
    if res is not None and res.status != 99 and pb.deadline is not None and time.time() > pb.deadline:
        res.status, res.message = 99, f"stopped by time limit ({max_hours} h)"
    if res is not None:
        res.feas_time_s, res.eq_start = feas_time_s, eq_start
    return zc, res


# ------------------------------------------------------------------ periodicity polish
def full_residual(z, cfg):
    """x_{k+1} - x_k for the complete post-impact state (human 10 [+ exo 10 + pin 2])."""
    r = G.evaluate_step(z, cfg)
    if not r["ok"]:
        return np.full(10 + (12 if G.has_exo(cfg) else 0), 1.0), r
    w, x0, oh, oe, geo = G.setup(z, cfg)
    xp = r["xp"]
    res = list(xp[:10] - x0[:10])
    if G.has_exo(cfg):
        oe_n = r["info"]["exo_foot_gap"]                     # = oe_new - oh_new
        res += list(xp[10:20] - x0[10:20]) + list(oe_n - (oe - oh))
    return np.array(res), r


def polish(cfg, z, log):
    """Fix h_d, th_m; solve periodicity for dth_p (+ exo state) with least_squares."""
    idx = [17] + (list(range(18, 30)) if G.has_exo(cfg) else [])

    def f(v):
        zz = z.copy(); zz[idx] = v
        return full_residual(zz, cfg)[0]
    sol = least_squares(f, z[idx], xtol=1e-14, ftol=1e-14, gtol=1e-14, diff_step=1e-7, max_nfev=200)
    zz = z.copy(); zz[idx] = sol.x
    err = np.abs(f(sol.x)).max()
    msg = f"[{cfg}] polish: max|x_k+1 - x_k| = {err:.2e}  ({sol.nfev} evals)"
    print(msg, flush=True); log.write(msg + "\n"); log.flush()
    return zz, err


# ------------------------------------------------------------------ warm start for B, C
def warm_start(cfg, zA, n=8):
    """Take h_d from A; get dth_p and the exo state from a short walk of config cfg."""
    z = np.r_[zA[:18], np.zeros(G.N_EXO)]
    w, x0, oh, oe, geo = G.setup(z, cfg)
    logs = w.walk(x0, n, oh, oe, **G.SIM_KW)
    lg = logs[-1]
    if lg.ended_by != "touchdown":
        return z
    xp, oh_n, oe_n, info = w.apply_impact(lg.x[-1], lg.oh, lg.oe)
    z[17] = xp[5]
    z[18:23] = xp[10:15] - xp[:5]; z[23:28] = xp[15:20]; z[28:30] = oe_n - oh_n
    return z


def validate(cfg, z, n=30):
    """Walk n steps from the solution; report period drift and the metrics table row."""
    from bipoexo.metrics import summarize
    w, x0, oh, oe, geo = G.setup(z, cfg)
    logs = w.walk(x0, n, oh, oe if oe is not None else (0, 0), **G.SIM_KW)
    T = np.array([lg.t[-1] for lg in logs])
    ok = len(logs) == n and all(lg.ended_by == "touchdown" for lg in logs)
    s = summarize(logs, w.ph, w.pe, w.cuffs, n_last=3)
    s.update(cfg=cfg, all_touchdown=ok, n_steps=len(logs), period_min=T.min(), period_max=T.max(),
             period_variation=float(np.ptp(T)), periods=T.tolist(), limit_cycle_ok=bool(ok and np.ptp(T) < 1e-4))
    return s, logs


def main(cfgs):
    log = open(OUT / "progress.log", "a")
    with ProcessPoolExecutor(N_WORKERS) as pool:
        zA = None
        for cfg in cfgs:
            if cfg == "A":
                z0 = G.initial_guess("A")
            elif cfg[0] == "D" and (OUT / "z_C.npy").exists():
                z0 = warm_start(cfg, np.load(OUT / "z_C.npy"))      # assistive exo: start from C
            else:
                if zA is None:
                    zA = np.load(OUT / "z_A.npy")
                z0 = warm_start(cfg, zA)
            t0 = time.time()
            z, res = solve_slsqp(cfg, z0, pool, log)
            z, err = polish(cfg, z, log)
            np.save(OUT / f"z_{cfg}.npy", z)
            if cfg == "A":
                zA = z
            r = G.evaluate_step(z, cfg)
            s, _ = validate(cfg, z)
            s.update(slsqp_status=int(res.status), slsqp_message=str(res.message), periodicity_err=err,
                     J_opt=r["J"], eq_max=float(np.abs(r["eq"]).max()), ineq_min=float(r["ineq"].min()),
                     wall_time_s=time.time() - t0)
            (OUT / f"result_{cfg}.json").write_text(json.dumps(s, indent=1, default=lambda v: np.asarray(v).tolist()))
            msg = (f"[{cfg}] DONE  W+/m={r['J']:.3f}  periodicity={err:.1e}  30-step period ptp="
                   f"{s['period_variation']:.1e} s  limit_cycle_ok={s['limit_cycle_ok']}")
            print(msg, flush=True); log.write(msg + "\n"); log.flush()


if __name__ == "__main__":
    main(sys.argv[1:] or ["A", "B", "C"])
