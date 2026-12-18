"""Port of the original Simulink FL controller (FeedbackLin_w_exo.slx), human/BIPO only.

  calc_u      <- FeedbackLin_w_exo__calcU.m  (FL on Y = [torso abs, SWy, CoMy, SWx])
  high_level  <- FeedbackLin_w_exo__getDesiredCoords__High_Level_Controller_-_Bezier_(FL).m
                 (degree-7 Bezier references + capture point for the swing-foot target)
  walk        discrete controller (ZOH, 3 ms, clock reset at each impact) + plant.
Encoder/tachometer noise is ignored. Mest/Cest/Gest in calcU.m are the plant matrices,
so model.dynamics_terms is used (equal to the MATLAB export to 1e-12).
Actuators (walk(actuators=True)), block 'Motores' of FeedbackLin.slx: per joint q2..q5 a
discrete PI current loop (1 kHz, forward Euler, P=15, I=9853) on e = tau_ref - Kt Ia and a
DC motor without gearbox  La dIa/dt = V - Kt dq - Ra Ia,  tau = Kt Ia - Bm dq - Jm ddq.
Each step is a new sim() call in runNoErrorNoNoiseNoIncNoFext.m, so Ia and the PI state
restart at 0 after every impact. tests/data/FL_Results.mat was produced WITH actuators.
Kept as in the original (do not "fix" here, this is a reference port):
  * rCPend = rCP0 * exp(Tpasso - t)    (no omega = sqrt(g/z) in the exponent)
  * references are recomputed from the current state (DF moves) but treated as given by FL
  * t > Tpasso extrapolates the Bezier polynomials.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.integrate import solve_ivp
from .model import Params, dynamics_terms, joint_friction, impact_map, swing_foot
from .fast import point_kin_link

TPASSO = 0.35
LAMBDA_FL = 150.0
DT_CTRL = 0.003
DIST_CP = 0.005
FEET_H = 0.01
YREF_H = 0.29          # CoM height
AUX0 = 0.0             # torso reference
MOTOR = dict(Ra=1.0, La=1e-3, Kt=0.1, Bm=1e-4, Jm=5e-3, P=15.0, I=9853.0, Ts=1e-3)
B = np.vstack([np.zeros(4), np.eye(4)])
_J_TORSO = -np.array([1.0, 1.0, 1.0, 0.0, 0.0])


def outputs(q, dq, p: Params):
    """Y = [5pi/2 - th3, SWy, CoMy, SWx], dY/dq (4x5) and convective term dJ/dt dq."""
    rf, Jf, af = point_kin_link(q, dq, 4, p.l[4], 0.0, p.l)
    s_com = p.com_s()
    rc = np.zeros(2); Jc = np.zeros((2, 5)); ac = np.zeros(2)
    for i in range(5):
        r, J, a = point_kin_link(q, dq, i, s_com[i], 0.0, p.l)
        rc += p.m[i] * r; Jc += p.m[i] * J; ac += p.m[i] * a
    mt = p.m.sum(); rc /= mt; Jc /= mt; ac /= mt
    Y = np.array([2.5 * np.pi - q[:3].sum(), rf[1], rc[1], rf[0]])
    J = np.vstack([_J_TORSO, Jf[1], Jc[1], Jf[0]])
    a = np.array([0.0, af[1], ac[1], af[0]])
    return Y, J, a, rc, Jc @ dq


def calc_u(q, dq, Yd, dYd, ddYd, p: Params, lam=LAMBDA_FL):
    """calcU.m: input-output linearisation, v = ddYd - 2 lam (dY - dYd) - lam^2 (Y - Yd)."""
    M, C, G = dynamics_terms(q, dq, p)
    Y, J, a, _, _ = outputs(q, dq, p)
    f2 = -np.linalg.solve(M, C + G + joint_friction(dq, p))
    LfY = J @ dq
    Lf2Y = a + J @ f2
    LgLfY = J @ np.linalg.solve(M, B)
    v = ddYd - 2 * lam * (LfY - dYd) - lam ** 2 * (Y - Yd)
    return np.r_[0.0, np.linalg.solve(LgLfY, v - Lf2Y)], Y


def _bezier(b, tau):
    """Value and first two tau-derivatives of a Bezier curve (de Casteljau == Bernstein)."""
    from math import comb
    n = len(b) - 1
    bern = lambda k, j: comb(k, j) * tau ** j * (1 - tau) ** (k - j)
    val = sum(b[j] * bern(n, j) for j in range(n + 1))
    d1 = n * sum((b[j + 1] - b[j]) * bern(n - 1, j) for j in range(n))
    d2 = n * (n - 1) * sum((b[j + 2] - 2 * b[j + 1] + b[j]) * bern(n - 2, j) for j in range(n - 1))
    return val, d1, d2


def high_level(q, dq, t, q0, dq0, p: Params, Tpasso=TPASSO):
    """Bezier (FL) high-level controller. t = time since the step started, (q0, dq0) =
    post-impact state of the current step. Returns Yd, dYd, ddYd, info."""
    _, _, _, rc, vc = outputs(q, dq, p)
    rCP0 = rc[0] + vc[0] * np.sqrt(rc[1] / p.g)
    rCPend = rCP0 * np.exp(Tpasso - t) if Tpasso > t else rCP0
    Y0, J0, _, _, _ = outputs(q0, dq0, p)
    dY0 = J0 @ dq0
    qt0, ysw0, ycom0, xsw0 = Y0
    dqt0, dysw0, dycom0, dxsw0 = dY0
    DF = rCPend - DIST_CP
    b1 = xsw0 + dxsw0 * Tpasso / 7
    bx = [xsw0, b1, b1 + (DF - b1) * 3 / 5, b1 + (DF - b1) * 4 / 5, DF, DF, DF, DF]
    by = [ysw0, ysw0 + dysw0 * Tpasso / 7] + [FEET_H] * 5 + [-FEET_H / 2]

    def ramp(y0, dy0, yr):
        b1 = y0 + dy0 * Tpasso / 7
        return [y0, b1] + [b1 + (yr - b1) * k / 4 for k in (1, 2, 3)] + [yr] * 3
    bq = ramp(qt0, dqt0, AUX0)
    bc = ramp(ycom0, dycom0, YREF_H)
    tau = t / Tpasso
    out = np.array([_bezier(np.array(b), tau) for b in (bq, by, bc, bx)])   # 4 x 3
    Yd, dYd, ddYd = out[:, 0], out[:, 1] / Tpasso, out[:, 2] / Tpasso ** 2
    return Yd, dYd, ddYd, dict(rCP0=rCP0, rCPend=rCPend, DF=DF)


@dataclass
class OrigStep:
    t: np.ndarray            # dense time inside the step
    x: np.ndarray            # [q, dq] (+ [Ia(4), E_elec] with actuators)
    tk: np.ndarray           # FL sample times
    u: np.ndarray            # FL torque reference (ZOH) at tk  (= Ut in FL_Results.mat)
    Y: np.ndarray
    Yd: np.ndarray
    tau: np.ndarray          # torque actually applied at the joints, on t
    ended_by: str = ""
    impact: dict = field(default_factory=dict)


def _rhs(p, u_or_V, actuators, mot):
    """Plant (+ motors). Without actuators u_or_V is the joint torque, else the voltages."""
    if not actuators:
        def f(_, z):
            M, C, G = dynamics_terms(z[:5], z[5:], p)
            return np.r_[z[5:], np.linalg.solve(M, u_or_V - joint_friction(z[5:], p) - C - G)]
        return f
    Jm = mot["Jm"] * np.r_[0.0, np.ones(4)]

    def f(_, z):
        q, dq, Ia = z[:5], z[5:10], z[10:14]
        M, C, G = dynamics_terms(q, dq, p)
        tau = np.r_[0.0, mot["Kt"] * Ia - mot["Bm"] * dq[1:]]       # - Jm ddq moved to M
        ddq = np.linalg.solve(M + np.diag(Jm), tau - joint_friction(dq, p) - C - G)
        dIa = (u_or_V - mot["Kt"] * dq[1:] - mot["Ra"] * Ia) / mot["La"]
        return np.r_[dq, ddq, dIa, Ia @ u_or_V]
    return f


def applied_torque(st: OrigStep, p: Params, mot=MOTOR):
    """Joint torque applied by the motors on the dense grid (tau = Kt Ia - Bm dq - Jm ddq)."""
    out = []
    Jm = mot["Jm"] * np.r_[0.0, np.ones(4)]
    for z in st.x:
        q, dq, Ia = z[:5], z[5:10], z[10:14]
        M, C, G = dynamics_terms(q, dq, p)
        tau0 = np.r_[0.0, mot["Kt"] * Ia - mot["Bm"] * dq[1:]]
        ddq = np.linalg.solve(M + np.diag(Jm), tau0 - joint_friction(dq, p) - C - G)
        out.append(tau0 - Jm * ddq)
    return np.array(out)


def walk(p: Params, x0, n_steps, relabel_velocity=False, actuators=False, Tpasso=TPASSO,
         lam=LAMBDA_FL, dt=DT_CTRL, mot=MOTOR, t_min=0.05, t_max=1.0, min_ahead=None,
         rtol=1e-9, atol=1e-11):
    """Simulate the original FL controller on BIPO alone. Plant: model.dynamics_terms with
    joint friction; impact: model.impact_map(relabel_velocity) (False = Simulink bug A1).
    actuators=True adds the PI current loop + DC motors of the Simulink model.
    Touchdown = SWy <= 0 and t > t_min (checkImpact.m). min_ahead [m] (diagnostic only, not
    in the original) also requires SWx >= min_ahead, i.e. ignores scuffing behind the stance foot."""
    x = np.asarray(x0, float)[:10]
    h = mot["Ts"] if actuators else dt                 # integration tick (PI or FL period)
    n_fl = int(round(dt / h))
    steps = []
    for _ in range(n_steps):
        q0, dq0 = x[:5].copy(), x[5:].copy()
        z = np.r_[x, np.zeros(5)] if actuators else x.copy()       # Ia = 0, E = 0
        xi = np.zeros(4)                                           # PI integrators
        ts, zs, tk, us, Ys, Yds = [np.array([0.0])], [z[None]], [], [], [], []
        ended = "timeout"; k = 0
        while k * h < t_max:
            t = k * h
            if k % n_fl == 0:
                q, dq = z[:5], z[5:10]
                Yd, dYd, ddYd, _ = high_level(q, dq, t, q0, dq0, p, Tpasso)
                u, Y = calc_u(q, dq, Yd, dYd, ddYd, p, lam)
                tk.append(t); us.append(u); Ys.append(Y); Yds.append(Yd)
            if actuators:
                e = u[1:] - mot["Kt"] * z[10:14]
                cmd = mot["P"] * e + xi
                xi = xi + mot["I"] * h * e
            else:
                cmd = u

            def touchdown(tt, zz):
                rf = swing_foot(zz[:5], zz[5:10], p)[0]
                if tt <= t_min or (min_ahead is not None and rf[0] < min_ahead):
                    return abs(rf[1]) + 1.0
                return rf[1]
            touchdown.terminal = True; touchdown.direction = -1
            sol = solve_ivp(_rhs(p, cmd, actuators, mot), (t, t + h), z, method="DOP853",
                            events=touchdown, rtol=rtol, atol=atol)
            ts.append(sol.t[1:]); zs.append(sol.y.T[1:])
            z = sol.y[:, -1]; k += 1
            if sol.status == 1:
                ended = "touchdown"; break
            if swing_foot(z[:5], z[5:10], p)[0][1] < -0.08 or abs(z[0] - np.pi / 2) > 1.2:
                ended = "fall"; break
        T, Z = np.concatenate(ts), np.vstack(zs)
        st = OrigStep(T, Z, np.array(tk), np.array(us), np.array(Ys), np.array(Yds),
                      tau=np.empty((0, 5)), ended_by=ended)
        if actuators:
            st.tau = applied_torque(st, p, mot)
        else:
            st.tau = st.u[np.clip(np.searchsorted(st.tk, T, side="right") - 1, 0, len(st.tk) - 1)]
        steps.append(st)
        if ended != "touchdown":
            break
        qp, dqp, F = impact_map(z[:5], z[5:10], p, relabel_velocity=relabel_velocity)
        st.impact = dict(F=F, step_len=swing_foot(z[:5], z[5:10], p)[0][0],
                         E_elec=float(z[14]) if actuators else np.nan)
        x = np.r_[qp, dqp]
    return steps
