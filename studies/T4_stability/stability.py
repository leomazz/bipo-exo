"""T4 -- stability of the T1 limit cycles (A, B, C).

1. Poincare map on the post-impact section, full state X = [xh (10), xe (10), oe-oh (2)]
   (A: xh only). Jacobian by centred differences (eps = 1e-6), eigenvalues, max|lambda|.
2. Horizontal pushes at the human hip: constant F_x for 0.1 s at the start of a step,
   Q_ext = J_hip^T F (Walker.fext, not seen by the controller). Recovered = 10 steps without
   falling or pulling the ground, and the post-impact deviation from the cycle shrinking
   (step 10 < step 1). With max|lambda| ~ 0.95 the decay is slow (0.95^10 ~ 0.6), so a
   fixed "back within 1e-2" test would reject every push. Coarse grid 5..60 N, then 1 N
   refinement below the first failure.
Run from the repo root:  python studies/T4_stability/stability.py [A B C]
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "T1_gait_opt"
sys.path.insert(0, str(T1))
import gait as G
from bipoexo.fast import point_kin_link

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
EPS = 1e-6
AMPS = np.arange(5.0, 60.01, 5.0)
PUSH_T = 0.1
N_REC = 10


def load(cfg):
    z = np.load(T1 / "out" / f"z_{cfg}.npy")
    w, x0, oh, oe, geo = G.setup(z, cfg)
    X0 = x0 if not G.has_exo(cfg) else np.r_[x0, oe - oh]
    return z, X0


def poincare(X, cfg, z, push=0.0):
    """One step from post-impact state X; returns next post-impact X and step info."""
    w, _, _, _, _ = G.setup(z, cfg)
    oh = np.zeros(2)
    if G.has_exo(cfg):
        x, oe = X[:20], oh + X[20:22]
    else:
        x, oe = X, np.zeros(2)
    if push:
        def fext(t, q, dq):
            if t > PUSH_T:
                return np.zeros(5)
            J = point_kin_link(q, dq, 1, w.ph.l[1], 0.0, w.ph.l)[1]    # hip = end of stance thigh
            return J.T @ np.array([push, 0.0])
        w.fext = fext
    lg = w.step(x, oh, oe, **G.SIM_KW)
    if lg.ended_by != "touchdown":
        return None, dict(ended_by=lg.ended_by, T=lg.t[-1])
    xp, oh_n, oe_n, info = w.apply_impact(lg.x[-1], oh, oe)
    Fy = info["F_h"][1] + (info["F_e"][1] if G.has_exo(cfg) else 0)
    Xn = xp if not G.has_exo(cfg) else np.r_[xp, oe_n - oh_n]
    return Xn, dict(ended_by="touchdown" if Fy > 0 else "pulls ground", T=lg.t[-1],
                    L=(oh_n - oh)[0], Fy=Fy)


def _p(args):
    X, cfg, z = args
    Xn, _ = poincare(X, cfg, z)
    return Xn


def jacobian(cfg, z, X0, pool):
    n = len(X0)
    pts = [X0 + s * EPS * np.eye(n)[i] for i in range(n) for s in (1, -1)]
    res = list(pool.map(_p, [(p, cfg, z) for p in pts]))
    if any(r is None for r in res):
        raise RuntimeError("a perturbed step did not end in touchdown")
    return np.array([(res[2 * i] - res[2 * i + 1]) / (2 * EPS) for i in range(n)]).T


def _push_run(args):
    cfg, z, X0, F = args
    X = X0.copy(); steps = []; devs = []
    for k in range(N_REC):
        X, info = poincare(X, cfg, z, push=F if k == 0 else 0.0)
        steps.append(info)
        if X is None or info["ended_by"] != "touchdown":
            return dict(F=F, recovered=False, failed_step=k + 1, ended_by=info["ended_by"], steps=steps)
        devs.append(float(np.abs(X[:10] - X0[:10]).max()))
    return dict(F=F, recovered=devs[-1] < devs[0], dev_first=devs[0], final_dev=devs[-1],
                decay_per_step=(devs[-1] / devs[0]) ** (1 / (N_REC - 1)), steps=steps,
                periods=[s["T"] for s in steps])


def max_recoverable(results, sign):
    best = 0.0
    for r in sorted((r for r in results if np.sign(r["F"]) == sign), key=lambda r: abs(r["F"])):
        if not r["recovered"]:
            break
        best = abs(r["F"])
    return best


def main(cfgs):
    summary = {}
    with ProcessPoolExecutor(4) as pool:
        for cfg in cfgs:
            t0 = time.time()
            z, X0 = load(cfg)
            Xn, _ = poincare(X0, cfg, z)
            fp_err = float(np.abs(Xn - X0).max())
            Jp = jacobian(cfg, z, X0, pool)
            lam = np.linalg.eigvals(Jp)
            lam = lam[np.argsort(-np.abs(lam))]
            print(f"[{cfg}] fixed-point err {fp_err:.1e}  max|lambda| = {abs(lam[0]):.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
            pushes = list(pool.map(_push_run, [(cfg, z, X0, s * F) for F in AMPS for s in (1, -1)]))
            fine = []
            for sg in (1, -1):                  # 1 N refinement below the first coarse failure
                lo = max_recoverable(pushes, sg)
                if lo < AMPS[-1]:
                    fine += [sg * F for F in np.arange(lo + 1.0, lo + 5.0)]
            pushes += list(pool.map(_push_run, [(cfg, z, X0, F) for F in fine]))
            fwd, bwd = max_recoverable(pushes, 1), max_recoverable(pushes, -1)
            print(f"[{cfg}] max recoverable push: forward {fwd} N, backward {bwd} N  "
                  f"({time.time() - t0:.0f}s)", flush=True)
            np.save(OUT / f"jacobian_{cfg}.npy", Jp)
            summary[cfg] = dict(fixed_point_err=fp_err, max_abs_lambda=float(abs(lam[0])),
                                stable=bool(abs(lam[0]) < 1),
                                eigenvalues=[[float(l.real), float(l.imag)] for l in lam],
                                abs_eigenvalues=np.abs(lam).round(5).tolist(),
                                push_max_forward_N=fwd, push_max_backward_N=bwd,
                                pushes=[{k: v for k, v in r.items() if k != "steps"} for r in pushes])
            (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    rows = ["cfg,max_abs_lambda,stable,push_fwd_N,push_bwd_N"]
    rows += [f"{c},{s['max_abs_lambda']:.4f},{s['stable']},{s['push_max_forward_N']},{s['push_max_backward_N']}"
             for c, s in summary.items()]
    (OUT / "summary.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main(sys.argv[1:] or ["A", "B", "C"] + sorted(p.stem.split("_")[1] for p in
                                              (HERE.parent / "T1_gait_opt" / "out").glob("z_D??.npy")))
