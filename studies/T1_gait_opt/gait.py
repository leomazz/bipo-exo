"""T1 -- periodic HZD gait parameterisation (Westervelt et al. 2007, ch. 6) for Walker.

Decision vector z (see `unpack`):
  a[2..5]  Bezier (degree 5) coefficients of h_d(s) for q2..q5        16
  th_m     q1 at the end of the step (theta-)                           1
  dth_p    dq1 right after impact (dtheta+)                             1
  B, C:    exo post-impact state relative to the human:  qe-qh (5), dqe (5), oe-oh (2)
Impact invariance is built in: q- = [th_m, a5]; q+ = R q- + p gives th_p and a0; a1 follows
from the post-impact velocity direction. So the human always lives on the hybrid zero
dynamics surface and its periodicity reduces to dth_p.
Configurations:  A BIPO alone | B + passive exo | C + exo running the same h_d on its own
model (carries itself, no cuff compensation). The human compensates measured cuff forces
(B, C); a 'blind' human does not walk with the exo (REVIEW.md, D).
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
from math import comb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bipoexo.model import Params, impact_map, R_RELABEL, P_RELABEL, dynamics_terms, joint_friction
from bipoexo.fast import point_kin_link
from bipoexo.exo import exo_params_default
from bipoexo.coupling import default_cuffs, coupling_forces
from bipoexo.controllers import VirtualConstraints, zero_torque
from bipoexo.sim import Walker
from bipoexo.metrics import _work

T_STEP, L_STEP = 0.30, 0.09          # targets (same for A, B, C)
TAU_MAX, MU = 11.3, 0.6
FY_MIN = 2.0                         # N, keeps the stance foot loaded
CLEAR = 0.005                        # m, swing-foot clearance profile CLEAR*sin(pi s)
N_T = 40                             # time samples for path constraints
S_CLR = np.linspace(0.03, 0.97, 25)
SIM_KW = dict(rtol=1e-9, atol=1e-11, max_step=2e-3, t_max=0.6)
KP, KD = 400.0, 40.0
N_EXO = 12
KF = 5.0              # cuff-force feedback gain of the assistive exo (config D)
KA_P, KA_D = 20.0, 1.0  # its weak exo-to-human alignment PD [N m/rad, N m s/rad]
WALL_MAX = 90.0       # [s] per simulated step; a normal step takes 1-5 s


class Bezier:
    """h(s) = sum_j a_j B_j^5(s); call(s, nu) returns the nu-th s-derivative (like CubicSpline)."""
    def __init__(self, a):
        self.a = np.asarray(a, float)           # (6, 4)
        self.n = len(self.a) - 1

    def __call__(self, s, nu=0):
        n, a = self.n, self.a
        for _ in range(nu):
            a = (n) * np.diff(a, axis=0); n -= 1
        B = np.array([comb(n, j) * s ** j * (1 - s) ** (n - j) for j in range(n + 1)])
        return B @ a


def has_exo(cfg):
    return cfg[0] in "BCD"


def active_exo(cfg):
    return cfg[0] in "CD"


def beta_of(cfg):
    """D<nn>: assistive exo delivering nn % of the human's unassisted joint torque (D = D50)."""
    return int(cfg.split("_")[0][1:] or 50) / 100.0


# ---------------------------------------------------------------- case variants (T6-T8)
MU0 = exo_params_default().m.sum() / Params().m.sum()      # placeholder exo/human mass ratio
CASE_TAGS = ("mu", "k", "b", "p", "dn", "ds", "cf")


def case_tags(cfg):
    """'B_mu0.36', 'B_k1000_p2', 'B_dn5_ds0_p2', 'R_mu0.12' -> dict of tags (missing = default).
    mu = exo/human mass ratio, k [N/m], b [N s/m], p = cuff points (1/2), dn/ds [mm] thigh offsets,
    cf = factor on the exo joint friction cphi (cf0: frictionless exo, isolates the mass)."""
    tags = {}
    for part in cfg.split("_")[1:]:
        key = next(t for t in sorted(CASE_TAGS, key=len, reverse=True) if part.startswith(t))
        tags[key] = float(part[len(key):])
    return tags


MU_NOM = 0.24                                               # label of the placeholder (MU0 = 0.2411)


def exo_scaled(mu):
    """Exo with mass and inertia scaled by f = mu / MU_NOM (mu is a nominal label, so mu0.24
    is exactly the placeholder of z_B); geometry unchanged. True ratio = f * MU0."""
    return exo_params_default().scaled(mu / MU_NOM)


def combined_params(ph, pe):
    """Rigidly coupled human + exo as one biped (same kinematics, aligned cuffs): per link
    m = mh + me, COM by mass weighting, I by the parallel-axis theorem, cphi summed."""
    dh, de = ph.com_s(), pe.com_s()
    m = ph.m + pe.m
    d = (ph.m * dh + pe.m * de) / m
    I = ph.I + ph.m * (dh - d) ** 2 + pe.I + pe.m * (de - d) ** 2
    c = d.copy(); c[0] = ph.l[0] - d[0]; c[1] = ph.l[1] - d[1]     # Params.c convention
    return Params(m=m, I=I, l=ph.l.copy(), c=c, g=ph.g, cphi=ph.cphi + pe.cphi)


def cuffs_variant(ph, pe, k=5e3, b=50.0, dn=0.0, ds=0.0, npt=1):
    """default_cuffs with thigh misalignment (n_e = n_h - dn, s_e = s_h - ds) and optional
    2-point leg cuffs (40 mm apart, k/2 and b/2 each), as in T2; pelvis and shoe unchanged."""
    from bipoexo.coupling import Cuff
    out = []
    for c in default_cuffs(ph, pe, k=k, b=b):
        if c.name in ("stance thigh", "swing thigh"):
            c.n_e = c.n_h - dn
            c.s_e = c.s_h - ds
        if npt == 2 and c.name in ("stance shank", "stance thigh", "swing thigh", "swing shank"):
            for sgn in (-1, 1):
                out.append(Cuff(c.link, c.s_h + sgn * 0.02, c.s_e + sgn * 0.02, c.k_ax / 2, c.k_n / 2,
                                c.b_ax / 2, c.b_n / 2, c.n_h, c.n_e, name=f"{c.name} {'ab'[sgn > 0]}"))
        else:
            out.append(c)
    return out


def models(cfg):
    """(ph, pe, cuffs) for a case name; A/B/C/D without tags give the T1 defaults."""
    t = case_tags(cfg)
    pe = exo_scaled(t["mu"]) if "mu" in t else exo_params_default()
    if "cf" in t:
        pe.cphi *= t["cf"]
    if cfg[0] == "R":
        return combined_params(Params(), pe), None, None
    ph = Params()
    if not has_exo(cfg):
        return ph, None, None
    if any(k in t for k in ("k", "b", "p", "dn", "ds")):
        cuffs = cuffs_variant(ph, pe, k=t.get("k", 5e3), b=t.get("b", 50.0), dn=t.get("dn", 0.0) * 1e-3,
                              ds=t.get("ds", 0.0) * 1e-3, npt=int(t.get("p", 1)))
    else:
        cuffs = default_cuffs(ph, pe)
    return ph, pe, cuffs


class ForceAssist:
    """Exo cuff-force controller (config D). The exo compensates its own C + G + friction and
    regulates the torque it delivers to the human through the cuffs to beta * tau_h0, where
    tau_h0 is the human's unassisted VC torque (shared by HumanTap at each RHS call):
        tau_e = h_e + beta tau_h0 + KF (beta tau_h0 - tau_cuff),   tau_cuff = -Qe_c[1:]
    (same kinematics: torque on the human ~ -Qe_c). Quasi-statically tau_cuff = beta tau_h0
    exactly; the exo inertia error is reduced by 1 / (1 + KF). Only a weak alignment PD on
    qe - qh (KA_P, KA_D): a point cuff carries no moment, so without it the light exo pelvis
    spins freely; the cuff deflection that carries the force is only a few mrad."""
    def __init__(self, beta, tap, kf=KF, ka_p=KA_P, ka_d=KA_D):
        self.beta, self.tap, self.kf, self.ka_p, self.ka_d = beta, tap, kf, ka_p, ka_d

    def __call__(self, t, q, dq, Qc, p):
        M, C, G = dynamics_terms(q, dq, p)
        h = (C + G + joint_friction(dq, p))[1:]
        tau_d = self.beta * self.tap.tau0
        tau = h + tau_d + self.kf * (tau_d + Qc[1:])             - self.ka_p * (q - self.tap.q)[1:] - self.ka_d * (dq - self.tap.dq)[1:]
        return np.r_[0.0, np.clip(tau, -TAU_MAX, TAU_MAX)]


class HumanTap:
    """Wraps the human VC; also stores its unassisted torque (Qc = 0) for ForceAssist."""
    def __init__(self, vc):
        self.vc, self.tau0, self.q, self.dq = vc, np.zeros(4), np.zeros(5), np.zeros(5)

    def __call__(self, t, q, dq, Qc, p):
        self.q, self.dq = q, dq
        self.tau0 = self.vc(t, q, dq, np.zeros(5), p)[1:]
        return self.vc(t, q, dq, Qc, p)

    def __getattr__(self, k):                   # phase(), th_plus, ... of the wrapped VC
        if k == "vc":
            raise AttributeError(k)
        return getattr(self.vc, k)


def n_vars(cfg):
    return 18 + (N_EXO if has_exo(cfg) else 0)


def unpack(z, cfg):
    z = np.asarray(z, float)
    a25 = z[:16].reshape(4, 4)                  # rows = a2..a5
    th_m, dth_p = z[16], z[17]
    exo = z[18:30] if has_exo(cfg) else None
    return a25, th_m, dth_p, exo


def build_alpha(a25, th_m, ph: Params):
    """Complete a0, a1 from impact invariance. Returns alpha (6x4), th_p, th_m, q-, q+."""
    a5, a4 = a25[3], a25[2]
    qm = np.r_[th_m, a5]
    qp = R_RELABEL @ qm + P_RELABEL
    th_p = qp[0]
    c = -1.0 / (th_p - th_m)                     # ds/dq1
    dqm_dir = np.r_[1.0, 5 * (a5 - a4) * c]      # dq- per unit dq1-
    _, dqp_dir, _ = impact_map(qm, dqm_dir, ph)  # linear in dq-
    a0 = qp[1:]
    a1 = a0 + dqp_dir[1:] / dqp_dir[0] / (5 * c)
    return np.vstack([a0, a1, a25]), th_p, th_m, qm, qp


def make_vc(alpha, th_p, th_m, model, comp):
    vc = VirtualConstraints(np.linspace(0, 1, 6), alpha, model, kp=KP, kd=KD,
                            comp_coupling=comp, th_plus=th_p, th_minus=th_m)
    vc.sp = Bezier(alpha)
    return vc


def setup(z, cfg, ph=None, pe=None, cuffs=None):
    """Walker, initial state x0, oh, oe and gait geometry for decision vector z."""
    if ph is None or (has_exo(cfg) and (pe is None or cuffs is None)):
        ph0, pe0, cuffs0 = models(cfg)
        ph = ph or ph0
        pe = pe or pe0
        cuffs = cuffs if cuffs is not None else cuffs0
    a25, th_m, dth_p, exo = unpack(z, cfg)
    alpha, th_p, th_m, qm, qp = build_alpha(a25, th_m, ph)
    c = -1.0 / (th_p - th_m)
    dqp = np.r_[1.0, 5 * (alpha[1] - alpha[0]) * c] * dth_p
    vc_h = make_vc(alpha, th_p, th_m, ph, comp=has_exo(cfg))
    geo = dict(alpha=alpha, th_p=th_p, th_m=th_m, qm=qm, qp=qp, dqp=dqp)
    oh = np.zeros(2)
    if not has_exo(cfg):
        return Walker(ph, vc_h), np.r_[qp, dqp], oh, None, geo
    pe = pe or exo_params_default()
    cuffs = cuffs if cuffs is not None else default_cuffs(ph, pe)
    if cfg.split("_")[0] == "B":
        ctrl_e = zero_torque
    elif cfg.split("_")[0] == "C":
        ctrl_e = make_vc(alpha, th_p, th_m, pe, comp=False)
    else:
        vc_h = HumanTap(vc_h)
        ctrl_e = ForceAssist(beta_of(cfg), vc_h)
    w = Walker(ph, vc_h, pe, ctrl_e, cuffs)
    x0 = np.r_[qp, dqp, qp + exo[:5], exo[5:10]]
    return w, x0, oh, oh + exo[10:12], geo


def swing_y_on_manifold(geo, ph, s):
    """Swing-foot height along the zero-dynamics surface (pure kinematics)."""
    th = geo["th_p"] - s * (geo["th_p"] - geo["th_m"])
    q = np.r_[th, Bezier(geo["alpha"])(s)]
    return point_kin_link(q, np.zeros(5), 4, ph.l[4], 0.0, ph.l)[0]


def _resample(lg, n=N_T):
    tn = np.linspace(0, lg.t[-1], n)
    X = np.array([np.interp(tn, lg.t, lg.x[:, j]) for j in range(lg.x.shape[1])]).T
    return tn, X


def ground_force(w, t, x, oh, oe):
    """Total ground reaction on the stance foot(s) = sum m a_com + m g ey (cuffs internal)."""
    xd = w.evaluate(t, x, oh, oe)[0]
    F = np.zeros(2)
    bodies = [(w.ph, x[:5], x[5:10], xd[5:10])]
    if w.has_exo:
        bodies.append((w.pe, x[10:15], x[15:20], xd[15:20]))
    for p, q, dq, ddq in bodies:
        s_com = p.com_s()
        for i in range(5):
            _, J, a = point_kin_link(q, dq, i, s_com[i], 0.0, p.l)
            F += p.m[i] * (J @ ddq + a)
        F[1] += p.m.sum() * p.g
    return F


# T12 (opt-in): smoothed objective for the SLSQP only; r["J"] stays the exact W+/m.
# BIPO_OBJ = "" (default, unchanged) | "sp" (softplus) | "grid" (fixed 400-pt grid, Hermite) | "sp_grid"
OBJ = os.environ.get("BIPO_OBJ", "")
OBJ_EPS = float(os.environ.get("BIPO_OBJ_EPS", "0.01"))   # softplus width [W]
OBJ_N = 400


def _pos(P):
    return OBJ_EPS * np.logaddexp(0.0, P / OBJ_EPS) if "sp" in OBJ else np.clip(P, 0, None)


def objective_smooth(w, lg, oh, oe, dist):
    """Human W+/m with max(P, 0) -> softplus ("sp") and/or on a fixed grid of OBJ_N points in
    [0, T] ("grid": cubic Hermite of the state with the exact derivative, u recomputed), so the
    value no longer depends on the integrator's adaptive mesh."""
    oe = oe if oe is not None else np.zeros(2)
    if "grid" in OBJ:
        from scipy.interpolate import CubicHermiteSpline
        keep = np.r_[True, np.diff(lg.t) > 1e-12]
        t, X = lg.t[keep], lg.x[keep]
        Xd = np.array([w.evaluate(ti, xi, oh, oe)[0] for ti, xi in zip(t, X)])
        tn = np.linspace(0.0, t[-1], OBJ_N)
        Xn = CubicHermiteSpline(t, X, Xd, axis=0)(tn)
        uh = np.array([w.evaluate(ti, xi, oh, oe)[1] for ti, xi in zip(tn, Xn)])
        return np.trapezoid(_pos(uh[:, 1:] * Xn[:, 6:10]), tn, axis=0).sum() / dist
    return np.trapezoid(_pos(lg.uh[:, 1:] * lg.x[:, 6:10]), lg.t, axis=0).sum() / dist


def evaluate_step(z, cfg):
    """One step from the post-impact state defined by z. Returns dict with objective,
    equality (=0) and inequality (>=0) vectors of fixed size, plus logs."""
    ph = models(cfg)[0]
    n_eq = 4 + (N_EXO if has_exo(cfg) else 0)
    n_in = len(S_CLR) + N_T * 12 + 3 + (N_T * 8 if active_exo(cfg) else 0)
    try:
        w, x0, oh, oe, geo = setup(z, cfg, ph)
    except ValueError:                          # non-finite gait parameters
        return dict(ok=False, J=1e3, eq=np.full(n_eq, 10.0), ineq=-np.ones(n_in), log=None)
    _, th_m, dth_p, exo = unpack(z, cfg)
    # --- geometric constraints (no simulation)
    rf_end = point_kin_link(geo["qm"], np.zeros(5), 4, ph.l[4], 0.0, ph.l)[0]
    y_clr = np.array([swing_y_on_manifold(geo, ph, s)[1] for s in S_CLR]) - CLEAR * np.sin(np.pi * S_CLR)
    eq_geo = np.array([rf_end[1] / 0.01, (rf_end[0] - L_STEP) / 0.01])
    # --- simulation (guard: NaN states or > WALL_MAX s abort the step instead of stalling LSODA)
    ev, t_wall = w.evaluate, time.time()

    def guarded(t, x, *a):
        if not np.all(np.isfinite(x)) or time.time() - t_wall > WALL_MAX:
            raise RuntimeError("non-finite state or wall-time limit")
        return ev(t, x, *a)
    w.evaluate = guarded
    try:
        if not np.all(np.isfinite(x0)):
            raise RuntimeError("non-finite x0")
        lg = w.step(x0, oh, oe if oe is not None else (0, 0), **SIM_KW)
        ok = lg.ended_by == "touchdown"
    except Exception:
        ok = False
    finally:
        w.evaluate = ev
    if not ok:
        return dict(ok=False, J=1e3, eq=np.r_[eq_geo, np.full(n_eq - 2, 10.0)],
                    ineq=np.r_[y_clr, -np.ones(n_in - len(S_CLR))], log=None)
    xp, oh_n, oe_n, info = w.apply_impact(lg.x[-1], oh, oe if oe is not None else np.zeros(2))
    lg.impact = info
    T = lg.t[-1]
    pos, _ = _work(lg.t, lg.uh, lg.x[:, 5:10])
    dist = (oh_n - oh)[0]
    J = pos.sum() / dist
    eq_dyn = [(xp[5] - dth_p) / 0.1, (T - T_STEP) / 0.01]
    if has_exo(cfg):
        eq_dyn += list((xp[10:15] - xp[:5]) - exo[:5])          # qe - qh
        eq_dyn += list((xp[15:20] - exo[5:10]) * 0.1)           # dqe (scaled)
        eq_dyn += list(((oe_n - oh_n) - exo[10:12]) / 0.01)     # foot pin offset
    tn, X = _resample(lg)
    U = np.array([w.evaluate(t, x, oh, oe if oe is not None else np.zeros(2))[1:3] for t, x in zip(tn, X)])
    uh, ue = U[:, 0, 1:], U[:, 1, 1:]
    F = np.array([ground_force(w, t, x, oh, oe if oe is not None else np.zeros(2)) for t, x in zip(tn, X)])
    Fi = info["F_h"] + (info["F_e"] if has_exo(cfg) else 0)
    ineq = [y_clr, (TAU_MAX - uh).ravel() / TAU_MAX, (TAU_MAX + uh).ravel() / TAU_MAX,
            (F[:, 1] - FY_MIN) / 10, (MU * F[:, 1] - F[:, 0]) / 10, (MU * F[:, 1] + F[:, 0]) / 10,
            # remaining N_T slots: swing foot of the exo must not go far below ground
            np.zeros(N_T),
            np.array([Fi[1], MU * Fi[1] - Fi[0], MU * Fi[1] + Fi[0]]) / max(abs(Fi[1]), 1.0)]
    if has_exo(cfg):
        from bipoexo.model import swing_foot
        ye = np.array([swing_foot(x[10:15], x[15:20], w.pe)[0][1] + oe[1] for x in X])
        ineq[6] = (ye + 0.003) / 0.01                            # exo foot within 3 mm of ground
    if active_exo(cfg):
        ineq += [(TAU_MAX - ue).ravel() / TAU_MAX, (TAU_MAX + ue).ravel() / TAU_MAX]
    jo = {"J_obj": objective_smooth(w, lg, oh, oe, dist)} if OBJ else {}
    return dict(ok=True, J=J, **jo, eq=np.r_[eq_geo, eq_dyn], ineq=np.concatenate(ineq), log=lg,
                T=T, dist=dist, xp=xp, info=info, geo=geo)


def initial_guess(cfg="A"):
    """Fit the Bezier to the reference virtual constraints (Simulink step 8, lean 0.02)."""
    from bipoexo.scenarios import reference_controller, initial_state
    ph = Params()
    vc = reference_controller(ph)
    s = np.linspace(0, 1, 60)
    H = vc.sp(s)
    B = np.array([[comb(5, j) * si ** j * (1 - si) ** (5 - j) for j in range(6)] for si in s])
    alpha = np.linalg.lstsq(B, H, rcond=None)[0]
    x, _, _ = initial_state()
    z = np.r_[alpha[2:].ravel(), vc.th_minus, x[5]]
    if has_exo(cfg):
        z = np.r_[z, np.zeros(N_EXO)]
    return z
