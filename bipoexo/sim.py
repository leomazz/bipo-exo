"""Hybrid simulation of BIPO alone or BIPO + exoskeleton.

Continuous phase: both bodies pinned at their own stance-foot point (origin),
  Mh ddqh + Ch + Gh = Uh - fric_h + Qh_c
  Me ddqe + Ce + Ge = Ue - fric_e + Qe_c
Impact: when the HUMAN swing foot reaches the ground, a rigid impact map is applied to
each body separately (coupling forces are finite -> carry no impulse) and both relabel
legs. Exo foot is assumed to land at the same instant (it is tied by the stiff 'shoe'
cuff); its new pin is wherever its swing foot is at that instant.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.integrate import solve_ivp
from .model import (Params, dynamics_terms, joint_friction, impact_map, joints,
                    swing_foot, energy)
from .coupling import coupling_forces


@dataclass
class StepLog:
    t: np.ndarray
    x: np.ndarray            # [qh, dqh, (qe, dqe)]
    uh: np.ndarray
    ue: np.ndarray
    Qh_c: np.ndarray
    Qe_c: np.ndarray
    Vc: np.ndarray           # cuff elastic energy
    Pc: np.ndarray           # cuff dissipated power
    oh: np.ndarray
    oe: np.ndarray
    impact: dict = field(default_factory=dict)
    ended_by: str = ""


class Walker:
    def __init__(self, ph: Params, ctrl_h, pe: Params | None = None, ctrl_e=None, cuffs=(),
                 ground_y=0.0):
        self.ph, self.pe, self.cuffs = ph, pe, list(cuffs)
        self.ctrl_h, self.ctrl_e = ctrl_h, ctrl_e
        self.has_exo = pe is not None
        self.ground_y = ground_y
        self.fext = None      # optional fext(t, qh, dqh) -> Q_ext (5,) on the human (not measured by ctrl)

    # ------------------------------------------------------------------ continuous
    def split(self, x):
        qh, dqh = x[:5], x[5:10]
        if self.has_exo:
            return qh, dqh, x[10:15], x[15:20]
        return qh, dqh, None, None

    def evaluate(self, t, x, oh, oe):
        qh, dqh, qe, dqe = self.split(x)
        if self.has_exo and self.cuffs:
            Qh_c, Qe_c, Vc, Pc = coupling_forces(qh, dqh, qe, dqe, self.ph, self.pe,
                                                 self.cuffs, oh, oe)
        else:
            Qh_c = np.zeros(5); Qe_c = np.zeros(5); Vc = Pc = 0.0
        uh = self.ctrl_h(t, qh, dqh, Qh_c, self.ph)
        Mh, Ch, Gh = dynamics_terms(qh, dqh, self.ph)
        Qx = self.fext(t, qh, dqh) if self.fext is not None else 0.0
        ddqh = np.linalg.solve(Mh, uh - joint_friction(dqh, self.ph) - Ch - Gh + Qh_c + Qx)
        if not self.has_exo:
            return np.r_[dqh, ddqh], uh, np.zeros(5), Qh_c, Qe_c, Vc, Pc
        ue = self.ctrl_e(t, qe, dqe, Qe_c, self.pe) if self.ctrl_e else np.zeros(5)
        Me, Ce, Ge = dynamics_terms(qe, dqe, self.pe)
        ddqe = np.linalg.solve(Me, ue - joint_friction(dqe, self.pe) - Ce - Ge + Qe_c)
        return np.r_[dqh, ddqh, dqe, ddqe], uh, ue, Qh_c, Qe_c, Vc, Pc

    # ------------------------------------------------------------------ one step
    def step(self, x0, oh, oe, t_max=1.0, t_min=0.05, min_ahead=0.02, max_step=2e-3, rtol=1e-7, atol=1e-9):
        oh = np.asarray(oh, float); oe = np.asarray(oe, float)
        if hasattr(self.ctrl_h, "reset"): self.ctrl_h.reset()
        if self.ctrl_e is not None and hasattr(self.ctrl_e, "reset"): self.ctrl_e.reset()
        f = lambda t, x: self.evaluate(t, x, oh, oe)[0]

        def touchdown(t, x):
            rf = swing_foot(x[:5], x[5:10], self.ph)[0]
            if t < t_min or rf[0] < min_ahead:   # foot must be ahead of the stance foot
                return max(rf[1] + oh[1] - self.ground_y, 1e-3) + 1.0
            return rf[1] + oh[1] - self.ground_y
        touchdown.terminal = True; touchdown.direction = -1

        def fall(t, x):
            return (joints(x[:5], self.ph, oh)[2][1] - oh[1]) - 0.5 * self.ph.l[:2].sum()
        fall.terminal = True; fall.direction = -1

        sol = solve_ivp(f, (0.0, t_max), x0, method="LSODA", events=(touchdown, fall),
                        max_step=max_step, rtol=rtol, atol=atol, dense_output=False)
        if not sol.success:
            raise RuntimeError(sol.message)
        ended = "touchdown" if sol.t_events[0].size else ("fall" if sol.t_events[1].size else "timeout")
        rec = [self.evaluate(t, x, oh, oe)[1:] for t, x in zip(sol.t, sol.y.T)]
        uh, ue, Qh, Qe, Vc, Pc = (np.array(v) for v in zip(*rec))
        return StepLog(sol.t, sol.y.T, uh, ue, Qh, Qe, Vc, Pc, oh, oe, ended_by=ended)

    def apply_impact(self, x, oh, oe):
        qh, dqh, qe, dqe = self.split(x)
        rfh = swing_foot(qh, dqh, self.ph)[0] + oh
        qhp, dqhp, Fh = impact_map(qh, dqh, self.ph)
        info = dict(F_h=Fh)
        oh_new = np.array([rfh[0], self.ground_y])
        if not self.has_exo:
            return np.r_[qhp, dqhp], oh_new, oe, info
        rfe = swing_foot(qe, dqe, self.pe)[0] + oe
        qep, dqep, Fe = impact_map(qe, dqe, self.pe)
        info.update(F_e=Fe, exo_foot_gap=rfe - rfh)
        return np.r_[qhp, dqhp, qep, dqep], oh_new, rfe, info

    # ------------------------------------------------------------------ many steps
    def walk(self, x0, n_steps, oh=(0, 0), oe=(0, 0), on_step=None, **kw):
        """on_step(logs, walker) is called after every step (e.g. cadence regulation)."""
        logs = []; x = np.asarray(x0, float); oh = np.asarray(oh, float); oe = np.asarray(oe, float)
        for _ in range(n_steps):
            lg = self.step(x, oh, oe, **kw)
            logs.append(lg)
            if on_step is not None and lg.ended_by == "touchdown":
                on_step(logs, self)
            if lg.ended_by != "touchdown":
                break
            x, oh, oe, info = self.apply_impact(lg.x[-1], oh, oe)
            lg.impact = info
            if info["F_h"][1] < 0:
                lg.ended_by = "touchdown (pulls ground!)"
        return logs


def total_energy(x, ph, pe=None, cuffs=(), oh=(0, 0), oe=(0, 0)):
    qh, dqh = x[:5], x[5:10]
    T, V = energy(qh, dqh, ph, oh)
    if pe is None:
        return T + V
    qe, dqe = x[10:15], x[15:20]
    Te, Ve = energy(qe, dqe, pe, oe)
    _, _, Vc, _ = coupling_forces(qh, dqh, qe, dqe, ph, pe, cuffs, oh, oe)
    return T + V + Te + Ve + Vc
