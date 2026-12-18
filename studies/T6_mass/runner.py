"""Sequential, resumable runner of re-optimised gait cases (T6, T7, T8).

Per case (name = gait.py case string, e.g. 'R_mu0.12', 'B_mu0.36', 'B_k1000_b50_p2'):
  warm start (R: z_A; B: z_B + short walk for the exo state; or z_<case>_last.npy if a
  previous run was interrupted) -> T1 SLSQP + polish -> 30-step validation -> Poincare
  eigenvalues (T4 jacobian, no pushes) -> traj_<case>.npz -> result_<case>.json -> rewrite
  summary.csv. A case with result_<case>.json is skipped, so the task can be resumed.
ok = limit cycle (30 steps, period ptp < 1e-4 s) and viol < 1e-6; non-converged cases are
recorded with ok=False, constraints are never relaxed.
Run from the repo root:  python studies/T6_mass/runner.py T6|T7|T8|T7p1|T8p1|T11 [case ... | restore] [--max-hours H]
--max-hours H: stop the SLSQP of each case after H hours (z_<case>_last.npy kept), then polish +
validation as usual; the result gets stopped_by_time=True. Without it: no time limit.
Optional per-case optimiser options in meta (T11 D cases only; absent = original behaviour):
feas_nfev (+ one repeated feasibility if |eq|max > 1e-5), delta0, delta_max, hours_after_feas
(--max-hours counted from the end of the feasibility phase), warm_start=False (start from the
stored z as is, no short walk), feas_only=True (continuation stepping stone: feasibility phase
only, then z_<case>.npy; no SLSQP / validation / Poincare / traj; ok = |eq|max < FEAS_ONLY_EQ).
Tasks with stop_on_fail stop at the first case with ok=False.
"""
from __future__ import annotations
import sys, json, time, shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T1 = ROOT / "T1_gait_opt"
sys.path.insert(0, str(T1)); sys.path.insert(0, str(ROOT / "T4_stability"))
import gait as G
import optimize as O
import summary as S
import traj as TR
import stability as ST

VIOL_MAX = 1e-6
MU_TRUE = lambda mu: mu / G.MU_NOM * G.MU0
T6OUT = ROOT / "T6_mass" / "out"
CPHI_E = lambda cfg: G.exo_params_default().cphi * G.case_tags(cfg).get("cf", 1.0)

TASKS = {
    "T6": dict(dir="T6_mass", cases=[
        # rigid coupling first (~1 h each), then the passive exo (B_mu0.24 = T1 B, copied)
        ("R_mu0.12", dict(case="R", mu=0.12)), ("R_mu0.24", dict(case="R", mu=0.24)),
        ("R_mu0.36", dict(case="R", mu=0.36)),
        ("B_mu0.24", dict(case="B", mu=0.24, copy="B")),
        ("B_mu0.12", dict(case="B", mu=0.12)),
        # B_mu0.36 (with exo friction) dropped by T9 -- interrupted, not used
        # added: R without the exo joint friction (cphi = human only) -> mass effect alone;
        # the specified R sums cphi (1 + 0.5), which alone costs ~7.5 J/m even at mu -> 0
        ("R_mu0.12_cf0", dict(case="R_cf0", mu=0.12)), ("R_mu0.24_cf0", dict(case="R_cf0", mu=0.24)),
        ("R_mu0.36_cf0", dict(case="R_cf0", mu=0.36)),
        # T9: passive exo without joint friction (cphi_e = 0); fallback cphi_e = 0.01 (cf0.02)
        # only if the frictionless case fails numerically
        ("B_mu0.24_cf0", dict(case="B_cf0", mu=0.24, start=T1 / "out" / "z_B.npy", fallback="B_mu0.24_cf0.02")),
        ("B_mu0.12_cf0", dict(case="B_cf0", mu=0.12, start=T6OUT / "z_B_mu0.12.npy",
                              fallback="B_mu0.12_cf0.02")),
        ("B_mu0.36_cf0", dict(case="B_cf0", mu=0.36, start=T6OUT / "z_B_mu0.24_cf0.npy",
                              fallback="B_mu0.36_cf0.02")),
        # active exo without joint friction (T1 C cuffs, k = 5e3, b = 50), from z_C
        ("C_mu0.24_cf0", dict(case="C_cf0", mu=0.24, start=T1 / "out" / "z_C.npy")),
        # T10: assistive exo (cuff-force control, beta = 0.25 / 0.50) without exo joint friction
        ("D25_mu0.24_cf0", dict(case="D25_cf0", mu=0.24, start=T6OUT / "z_C_mu0.24_cf0.npy")),
        ("D50_mu0.24_cf0", dict(case="D50_cf0", mu=0.24, start=T6OUT / "z_D25_mu0.24_cf0.npy",
                                start_alt=T6OUT / "z_C_mu0.24_cf0.npy"))]),
    # T7/T8 with cphi_e = 0 (T9), from the frictionless passive gait B_mu0.24_cf0
    "T7": dict(dir="T7_stiffness", cases=[
        (f"B_k{k:g}_b50_p2_cf0", dict(case="B_cf0", mu=0.24, k=k, b=50.0, cuff_points=2,
                                      start=T6OUT / "z_B_mu0.24_cf0.npy" if k in (1e3, 3e4) else
                                      ROOT / "T7_stiffness" / "out" / "z_B_k1000_b50_p2_cf0.npy"))
        for k in (1e3, 3e4, 3e3, 1e4)]),                   # extremes first; inner k from k = 1e3
    "T8": dict(dir="T8_misalignment", cases=[
        (f"B_k5000_b50_p2_dn{dn:g}_ds{ds:g}_cf0", dict(case="B_cf0", mu=0.24, k=5e3, b=50.0, cuff_points=2,
                                                     dn_mm=dn, ds_mm=ds, start=T6OUT / "z_B_mu0.24_cf0.npy"))
        for dn, ds in ((5, 0), (10, 0), (0, 10), (0, 20))]),
}
# T11: assistive exo, continuation in beta (D0 -> D5 -> D10 -> D18 -> D25 -> D37 -> D50), each case
# from the previous one, stored z used as is (the warm-start walk puts T ~0.06 s off target);
# D5 / D18 / D37 are feasibility-only stepping stones. Optimiser options only for these cases.
# The chain stops at the first ok=False.
T11OUT = ROOT / "T11_assist" / "out"
FEAS_ONLY_EQ = 1e-4
D_OPT = dict(feas_nfev=200, delta0=0.04, delta_max=0.08, hours_after_feas=True, warm_start=False)
D_STEP = dict(feas_nfev=200, warm_start=False, feas_only=True)
_z11 = lambda b: T11OUT / f"z_D{b}_mu0.24_cf0.npy"
TASKS["T11"] = dict(dir="T11_assist", stop_on_fail=True, cases=[
    ("D0_mu0.24_cf0", dict(case="D0_cf0", mu=0.24, start=T6OUT / "z_C_mu0.24_cf0.npy", **D_OPT)),
    ("D5_mu0.24_cf0", dict(case="D5_cf0", mu=0.24, start=_z11(0), **D_STEP)),
    ("D10_mu0.24_cf0", dict(case="D10_cf0", mu=0.24, start=_z11(5),
                            start_alt=T6OUT / "z_C_mu0.24_cf0.npy", **D_OPT)),
    ("D18_mu0.24_cf0", dict(case="D18_cf0", mu=0.24, start=_z11(10), **D_STEP)),
    ("D25_mu0.24_cf0", dict(case="D25_cf0", mu=0.24, start=_z11(18),
                            start_alt=T6OUT / "z_D25_mu0.24_cf0_last.npy", **D_OPT)),
    ("D37_mu0.24_cf0", dict(case="D37_cf0", mu=0.24, start=_z11(25), **D_STEP)),
    ("D50_mu0.24_cf0", dict(case="D50_cf0", mu=0.24, start=_z11(37), **D_OPT))])
SLSQP_OPTS = ("delta0", "delta_max", "feas_nfev", "hours_after_feas", "restore_tol")

# single-point cuffs (faithful to the original MMM model); k = 5e3 aligned is B_mu0.24_cf0 (T6).
# Continuation: each k / offset starts from its already solved neighbour. Own summary_p1.csv
# so the _p2_ summaries are kept.
T7OUT, T8OUT = ROOT / "T7_stiffness" / "out", ROOT / "T8_misalignment" / "out"
_B0 = T6OUT / "z_B_mu0.24_cf0.npy"
TASKS["T7p1"] = dict(dir="T7_stiffness", summary="summary_p1.csv", cases=[
    (f"B_k{k:g}_b50_p1_cf0", dict(case="B_cf0", mu=0.24, k=k, b=50.0, cuff_points=1, start=st, start_alt=_B0))
    for k, st in ((3e3, _B0), (1e3, T7OUT / "z_B_k3000_b50_p1_cf0.npy"),
                  (1e4, _B0), (3e4, T7OUT / "z_B_k10000_b50_p1_cf0.npy"))])
TASKS["T8p1"] = dict(dir="T8_misalignment", summary="summary_p1.csv", cases=[
    (f"B_k5000_b50_p1_dn{dn:g}_ds{ds:g}_cf0", dict(case="B_cf0", mu=0.24, k=5e3, b=50.0, cuff_points=1,
                                                 dn_mm=dn, ds_mm=ds, start=st, start_alt=_B0))
    for dn, ds, st in ((5, 0, _B0), (10, 0, T8OUT / "z_B_k5000_b50_p1_dn5_ds0_cf0.npy"),
                       (0, 10, _B0), (0, 20, T8OUT / "z_B_k5000_b50_p1_dn0_ds10_cf0.npy"))])


def _say(log, msg):
    msg = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(msg, flush=True); log.write(msg + "\n"); log.flush()


def x0_of(z, cfg):
    w, x0, oh, oe, geo = G.setup(z, cfg)
    return x0 if not G.has_exo(cfg) else np.r_[x0, oe - oh]


def eigen(cfg, z, pool):
    X0 = x0_of(z, cfg)
    Xn, _ = ST.poincare(X0, cfg, z)
    Jp = ST.jacobian(cfg, z, X0, pool)
    lam = np.linalg.eigvals(Jp)
    lam = lam[np.argsort(-np.abs(lam))]
    return float(np.abs(Xn - X0).max()), lam, Jp


def force_err(cfg, z, logs):
    """D cases: time RMS of (tau_cuff - beta tau_h0) / time RMS of beta tau_h0 over the logged
    steps, tau_cuff = -Qe_c[1:] (torque delivered through the cuffs), tau_h0 = unassisted human VC
    torque; resampled on a uniform time grid (the solver samples cluster after the impact)."""
    w = G.setup(z, cfg)[0]
    beta, vc = G.beta_of(cfg), w.ctrl_h.vc
    e2 = c2 = 0.0
    for lg in logs:
        cmd = np.array([beta * vc(t, x[:5], x[5:10], np.zeros(5), w.ph)[1:] for t, x in zip(lg.t, lg.x)])
        tn = np.linspace(0, lg.t[-1], 2000)
        e = np.array([np.interp(tn, lg.t, -lg.Qe_c[:, j + 1] - cmd[:, j]) for j in range(4)])
        c = np.array([np.interp(tn, lg.t, cmd[:, j]) for j in range(4)])
        e2 += np.mean(e ** 2) * lg.t[-1]; c2 += np.mean(c ** 2) * lg.t[-1]
    return float(np.sqrt(e2 / c2))


def viol_of(z, cfg):
    r = G.evaluate_step(z, cfg)
    return float(max(np.abs(r["eq"]).max(), -min(r["ineq"].min(), 0)))


def restore(cfg, z, err, pool, log):
    """The periodicity polish can leave viol slightly above VIOL_MAX: re-solve the full
    feasibility problem (least squares on eq and violated ineq, same constraints) from z."""
    v = viol_of(z, cfg)
    if v < VIOL_MAX or v > 1e-3:
        return z, err
    zr = O.feasibility(O.Problem(cfg, pool, log), z, cfg, log)
    vr = viol_of(zr, cfg)
    _say(log, f"[{cfg}] restore: viol {v:.1e} -> {vr:.1e}")
    if vr < v:
        return zr, float(np.abs(O.full_residual(zr, cfg)[0]).max())
    return z, err


def _jmeta(meta):
    return {k: str(v) if isinstance(v, Path) else v for k, v in meta.items()}


def all_cases(task):
    """Task cases plus the fallback variants (cphi_e = 0.01) of failed frictionless cases."""
    for cfg, meta in TASKS[task]["cases"]:
        yield cfg, meta
        if "fallback" in meta:
            m = {k: v for k, v in meta.items() if k != "fallback"}
            yield meta["fallback"], {**m, "case": meta["case"] + "_fb"}


def failed_numerically(p):
    """ok=False for a reason other than the small viol that restore() handles."""
    s = json.loads(p.read_text())
    return not s.get("ok") and ("error" in s or not s.get("limit_cycle_ok") or s.get("viol", 1) >= 1e-3)


MAX_HOURS = None                                        # set by --max-hours


def run_case(cfg, meta, out, pool, log):
    t0 = time.time()
    res_p = out / f"result_{cfg}.json"
    if "copy" in meta:                                  # already optimised in T1
        src = meta["copy"]
        z = np.load(T1 / "out" / f"z_{src}.npy")
        s = json.loads((T1 / "out" / f"result_{src}.json").read_text())
        _say(log, f"[{cfg}] copied from T1 '{src}'")
        run_cfg = src
    else:
        last = out / f"z_{cfg}_last.npy"
        if last.exists():
            z0 = np.load(last); _say(log, f"[{cfg}] resuming from {last.name}")
        elif cfg[0] == "R":
            z0 = np.load(meta.get("start", T1 / "out" / "z_A.npy"))
        else:
            src = Path(meta.get("start", T1 / "out" / "z_B.npy"))
            if not src.exists():                        # the source case needed its fallback
                src = src.with_name(src.name.replace("_cf0.npy", "_cf0.02.npy"))
            res_src = src.with_name(src.name.replace("z_", "result_", 1).replace(".npy", ".json"))
            if "start_alt" in meta and (not src.exists() or         # neighbour not solved / not
                                        (res_src.exists() and not json.loads(res_src.read_text()).get("ok"))):
                src = Path(meta["start_alt"])                       # converged: reference gait
            if meta.get("warm_start", True):
                _say(log, f"[{cfg}] warm start from {src.name}")
                z0 = O.warm_start(cfg, np.load(src))
            else:
                _say(log, f"[{cfg}] start from {src.name} as is (no warm-start walk)")
                z0 = np.load(src)
        _say(log, f"[{cfg}] start (warm start {time.time() - t0:.0f}s)")
        if meta.get("feas_only"):
            return feas_step(cfg, meta, z0, out, pool, log, t0)
        try:
            kw = {k: meta[k] for k in SLSQP_OPTS if k in meta}
            if "feas_nfev" in meta:
                kw["feas_retry_tol"] = 1e-5
            z, sres = O.solve_slsqp(cfg, z0, pool, log, max_hours=MAX_HOURS, **kw)
            z, err = O.polish(cfg, z, log)
            z, err = restore(cfg, z, err, pool, log)
            np.save(out / f"z_{cfg}.npy", z)
            s, logs = O.validate(cfg, z)
            if cfg[0] == "D":
                s["force_err_rms_rel"] = force_err(cfg, z, logs[-3:])
            s.update(slsqp_status=int(sres.status), slsqp_message=str(sres.message), periodicity_err=err)
            if MAX_HOURS is not None:
                s.update(max_hours=MAX_HOURS, stopped_by_time=bool(sres.status == 99))
            if kw:
                s.update(feas_time_s=sres.get("feas_time_s"), eq_start=sres.get("eq_start"))
        except Exception as e:                          # record and move on
            _say(log, f"[{cfg}] FAILED: {type(e).__name__}: {e}")
            res_p.write_text(json.dumps(dict(cfg=cfg, ok=False, error=f"{type(e).__name__}: {e}",
                                             wall_time_s=time.time() - t0, **_jmeta(meta)), indent=1))
            return
        run_cfg = cfg
    r = G.evaluate_step(z, run_cfg)
    viol = float(max(np.abs(r["eq"]).max(), -min(r["ineq"].min(), 0)))
    try:
        fp, lam, Jp = eigen(run_cfg, z, pool)
        np.save(out / f"jacobian_{cfg}.npy", Jp)
        lam_max = float(abs(lam[0]))
    except Exception as e:
        _say(log, f"[{cfg}] Poincare failed: {e}"); fp, lam_max = float("nan"), float("nan")
    try:
        TR.save_traj(z, run_cfg, out / f"traj_{cfg}.npz")
    except Exception as e:
        _say(log, f"[{cfg}] traj failed: {e}")
    if "copy" not in meta or "wall_time_s" not in s:
        s["wall_time_s"] = s.get("wall_time_s", time.time() - t0)
    s.update(cfg=cfg, run_cfg=run_cfg, J_opt=r["J"], viol=viol, eq_max=float(np.abs(r["eq"]).max()),
             ineq_min=float(r["ineq"].min()), max_abs_lambda=lam_max, fixed_point_err=fp,
             ok=bool(s["limit_cycle_ok"] and viol < VIOL_MAX), **_jmeta(meta))
    res_p.write_text(json.dumps(s, indent=1, default=lambda v: np.asarray(v).tolist()))
    np.save(out / f"z_{cfg}.npy", z)
    _say(log, f"[{cfg}] DONE ok={s['ok']}  W+/m={r['J']:.3f}  viol={viol:.1e}  ptp={s['period_variation']:.1e}  "
              f"max|lambda|={lam_max:.4f}  {s['wall_time_s'] / 3600:.2f} h")


def feas_step(cfg, meta, z0, out, pool, log, t0):
    """feas_only case: feasibility phase (+ one repeat if |eq|max > 1e-5), save the feasible z."""
    try:
        pb = O.Problem(cfg, pool, log)
        eq_start = float(np.abs(pb.val(z0)[1]).max())
        n = meta.get("feas_nfev", 60)
        z = O.feasibility(pb, z0, cfg, log, max_nfev=n)
        if np.abs(pb.val(z)[1]).max() > 1e-5:
            _say(log, f"[{cfg}] |eq|max > 1e-05 after feasibility: repeating it once")
            z = O.feasibility(pb, z, cfg, log, max_nfev=n, z_ref=z0)
        J, E, I = pb.val(z)
        eq = float(np.abs(E).max())
        np.save(out / f"z_{cfg}.npy", z)
        s = {**_jmeta(meta), **dict(cfg=cfg, feas_only=True, eq_start=eq_start, eq_max=eq, ineq_min=float(I.min()),
                                    J_feas=float(J), feas_time_s=time.time() - t0, wall_time_s=time.time() - t0,
                                    n_eval=pb.n_eval, ok=bool(eq < FEAS_ONLY_EQ))}
    except Exception as e:
        _say(log, f"[{cfg}] FAILED: {type(e).__name__}: {e}")
        s = {**_jmeta(meta), **dict(cfg=cfg, feas_only=True, ok=False, error=f"{type(e).__name__}: {e}",
                                    wall_time_s=time.time() - t0)}
    (out / f"result_{cfg}.json").write_text(json.dumps(s, indent=1))
    _say(log, f"[{cfg}] DONE (feasibility only) ok={s['ok']}  |eq|max {s.get('eq_start', np.nan):.1e} -> "
              f"{s.get('eq_max', np.nan):.1e}  {s['wall_time_s'] / 3600:.2f} h")


def write_summary(task, out):
    rows = []
    for cfg, meta in all_cases(task):
        p = out / f"result_{cfg}.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        extra = dict(case=meta["case"], mu=meta["mu"], mu_true=MU_TRUE(meta["mu"]), cphi_e=CPHI_E(cfg))
        for k in ("k", "b", "cuff_points", "dn_mm", "ds_mm"):
            if k in meta:
                extra[k] = meta[k]
        tail = dict(ok=s.get("ok", False), viol=s.get("viol", np.nan), max_abs_lambda=s.get("max_abs_lambda", np.nan),
                    wall_time_h=s.get("wall_time_s", np.nan) / 3600)
        if s.get("feas_only"):                         # continuation stepping stone
            rows.append(dict(cfg=cfg, description="feasibility only", eq_start=s.get("eq_start"),
                             eq_max=s.get("eq_max"), **tail, **extra)); continue
        if "limit_cycle_ok" not in s:                   # failed case
            rows.append(dict(cfg=cfg, description=s.get("error", "failed"), **tail, **extra)); continue
        r, _ = S.make_row(s.get("run_cfg", cfg), cfg, s, np.load(out / f"z_{cfg}.npy"))
        r["cfg"] = cfg
        rows.append({**r, **tail, **extra})
    if rows:
        S.write_csv(rows, out / TASKS[task].get("summary", "summary.csv"))


def restore_done(task, out, pool, log):
    """Post pass: cases recorded with ok=False only because of viol in [VIOL_MAX, 1e-3)."""
    for cfg, meta in all_cases(task):
        p = out / f"result_{cfg}.json"
        if not p.exists() or "copy" in meta:
            continue
        s = json.loads(p.read_text())
        if s.get("ok") or not s.get("limit_cycle_ok") or not (VIOL_MAX <= s.get("viol", 1) < 1e-3):
            continue
        z, err = restore(cfg, np.load(out / f"z_{cfg}.npy"), s["periodicity_err"], pool, log)
        v = viol_of(z, cfg)
        if v >= s["viol"]:
            continue
        s2, logs = O.validate(cfg, z)
        if cfg[0] == "D":
            s2["force_err_rms_rel"] = force_err(cfg, z, logs[-3:])
        r = G.evaluate_step(z, cfg)
        fp, lam, Jp = eigen(cfg, z, pool)
        np.save(out / f"z_{cfg}.npy", z); np.save(out / f"jacobian_{cfg}.npy", Jp)
        TR.save_traj(z, cfg, out / f"traj_{cfg}.npz")
        for k in ("slsqp_status", "slsqp_message", "wall_time_s"):
            s2[k] = s[k]
        s2.update(cfg=cfg, run_cfg=cfg, periodicity_err=err, J_opt=r["J"], viol=v,
                  eq_max=float(np.abs(r["eq"]).max()), ineq_min=float(r["ineq"].min()),
                  max_abs_lambda=float(abs(lam[0])), fixed_point_err=fp, restored=True,
                  ok=bool(s2["limit_cycle_ok"] and v < VIOL_MAX), **_jmeta(meta))
        p.write_text(json.dumps(s2, indent=1, default=lambda v: np.asarray(v).tolist()))
        _say(log, f"[{cfg}] restored: ok={s2['ok']}  W+/m={r['J']:.3f}  viol={v:.1e}")


def main(task, only=None):
    out = ROOT / TASKS[task]["dir"] / "out"
    out.mkdir(parents=True, exist_ok=True)
    O.OUT = out                                         # z_<case>_last.npy checkpoints go here
    log = open(out / "progress.log", "a")
    with ProcessPoolExecutor(O.N_WORKERS) as pool:
        if only == ["restore"]:
            restore_done(task, out, pool, log); write_summary(task, out); return
        for cfg, meta in TASKS[task]["cases"]:
            if only and cfg not in only:
                continue
            if (out / f"result_{cfg}.json").exists():
                _say(log, f"[{cfg}] already done, skipped"); continue
            run_case(cfg, meta, out, pool, log)
            write_summary(task, out)                    # after every case
            if TASKS[task].get("stop_on_fail") and not json.loads((out / f"result_{cfg}.json").read_text()).get("ok"):
                _say(log, f"[{cfg}] ok=False -> {task} chain stopped"); break
            fb = meta.get("fallback")
            if fb and failed_numerically(out / f"result_{cfg}.json") and not (out / f"result_{fb}.json").exists():
                _say(log, f"[{cfg}] failed -> fallback {fb} (cphi_e = 0.01)")
                run_case(fb, {k: v for k, v in meta.items() if k != "fallback"} | {"case": meta["case"] + "_fb"},
                         out, pool, log)
                write_summary(task, out)
    write_summary(task, out)
    _say(log, f"{task} finished")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--max-hours" in args:
        i = args.index("--max-hours")
        MAX_HOURS = float(args[i + 1])
        del args[i:i + 2]
    main(args[0], args[1:] or None)
