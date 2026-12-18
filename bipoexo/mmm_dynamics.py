"""Modular modelling methodology (Orsino 2016, Sec. 4.2) for human + exoskeleton + cuffs.

Hierarchy (leaves -> root):
  M1 = human  H : coordinates q_h (5), known model  f_H = u_h - c_h dq_h - C_h - G_h - M_h ddq_h
  M1 = exo    E : coordinates q_e (5), known model  f_E = u_e - c_e dq_e - C_e - G_e - M_e ddq_e
                  (no internal constraints: S_H = C_H = I, S_E = C_E = I; algorithm Case 1A)
  M0 = human+exo (Case 2):
     extra generalized coordinates  q_0.+ = p = [p_h,1..n, p_e,1..n]  (cuff points, massless)
     extra generalized effective forces f_0.+ = forces applied to those points by the cuff
         elements: +F_c on p_h,c and -F_c on p_e,c (constitutive law of the cuff)
     external constraint invariants (attachment of each point to its segment)
         p_h,c - r_h,c(q_h) = 0 ,  p_e,c - r_e,c(q_e) = 0
     2nd order:  A z'' + b = 0,  A = [[-J_h, 0, I, 0], [0, -J_e, 0, I]],  b = -[dJ_h dq_h; dJ_e dq_e]
     R_0 = blkdiag(I (extras), S_H, S_E) = I ;  B_0 = A_0.+ R_0 = A
     C_0 = an orthogonal complement of B_0  (A C_0 = 0)
     dynamic equations  C_0^T f_0 = 0 , together with A z'' + b = 0         (Orsino eqs. 4.6, 4.11)
No undetermined multipliers or constraint forces appear: the attachment constraints are
imposed by projection, not by forces added afterwards.

C_0 can be taken in closed form (the constraints give p explicitly, so
C_0 = [[I,0],[0,I],[J_h,0],[0,J_e]]) or computed numerically (null space of A); both are
provided and give the same accelerations (tests/test_mmm_dynamics.py).

The forward dynamics are solved for the full z''; the independent states (q, dq) are
integrated and the dependent points are recovered as p = r(q) (coordinate partitioning),
so the attachment constraints hold exactly at every step.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import null_space
from .model import Params, dynamics_terms, joint_friction, S as SEL
from .coupling import cuff_state, _rot
from .sim import Walker


def cuff_force(cf, d, dd, qh):
    """Constitutive law of one cuff: force on the human point (world frame) and, for an
    anisotropic cuff, the generalized force on q_h from the orientation of its frame."""
    th = SEL[cf.link] @ qh
    R = _rot(th)
    Kl = np.diag([cf.k_ax, cf.k_n]); Bl = np.diag([cf.b_ax, cf.b_n])
    Kw = R @ Kl @ R.T; Bw = R @ Bl @ R.T
    F = -Kw @ d - Bw @ dd
    Qtheta = np.zeros(5)
    if cf.k_ax != cf.k_n:
        dR = np.array([[-np.sin(th), -np.cos(th)], [np.cos(th), -np.sin(th)]])
        dK = dR @ Kl @ R.T + R @ Kl @ dR.T
        Qtheta = -0.5 * (d @ dK @ d) * SEL[cf.link]
    return F, Qtheta, 0.5 * d @ Kw @ d, dd @ Bw @ dd


def assemble(qh, dqh, qe, dqe, uh, ue, ph: Params, pe: Params, cuffs, oh=(0, 0), oe=(0, 0)):
    """Assemble the M0 quantities: z'' -> f_0 = f0 - Mz z'' ; A z'' + b = 0 ; closed-form C_0.
    Returns dict with Mz, f0, A, b, C_closed, and the cuff forces (for logging / control)."""
    n = len(cuffs); nz = 10 + 4 * n
    ih, ie = 10, 10 + 2 * n
    Mh, Ch, Gh = dynamics_terms(qh, dqh, ph)
    Me, Ce, Ge = dynamics_terms(qe, dqe, pe)
    Mz = np.zeros((nz, nz)); Mz[:5, :5] = Mh; Mz[5:10, 5:10] = Me   # cuff points: no inertia
    f0 = np.zeros(nz)
    f0[:5] = uh - joint_friction(dqh, ph) - Ch - Gh
    f0[5:10] = ue - joint_friction(dqe, pe) - Ce - Ge
    A = np.zeros((4 * n, nz)); b = np.zeros(4 * n)
    C = np.zeros((nz, 10)); C[:10, :10] = np.eye(10)
    Fs = []; Qths = []; V = 0.0; P = 0.0
    for i, cf in enumerate(cuffs):
        rh, Jh, ah, re, Je, ae = cuff_state(cf, qh, dqh, qe, dqe, ph, pe, oh, oe)
        sh = slice(ih + 2 * i, ih + 2 * i + 2); se = slice(ie + 2 * i, ie + 2 * i + 2)
        rows_h = slice(2 * i, 2 * i + 2); rows_e = slice(2 * n + 2 * i, 2 * n + 2 * i + 2)
        # external constraint invariants, 2nd order: p'' - J q'' - dJ dq = 0
        A[rows_h, :5] = -Jh; A[rows_h, sh] = np.eye(2); b[rows_h] = -ah
        A[rows_e, 5:10] = -Je; A[rows_e, se] = np.eye(2); b[rows_e] = -ae
        C[sh, :5] = Jh; C[se, 5:10] = Je
        # generalized effective forces of the extra coordinates (cuff element between the points)
        p_h, p_e = rh, re                       # p = r(q) by coordinate partitioning
        dp_h, dp_e = Jh @ dqh, Je @ dqe
        F, Qth, v, pw = cuff_force(cf, p_h - p_e, dp_h - dp_e, qh)
        f0[sh] += F; f0[se] -= F; f0[:5] += Qth
        Fs.append(F); Qths.append(Qth); V += v; P += pw
    return dict(Mz=Mz, f0=f0, A=A, b=b, C_closed=C, F=np.array(Fs), Qtheta=np.array(Qths), V=V, P=P, n=n)


def mmm_forward(qh, dqh, qe, dqe, uh, ue, ph, pe, cuffs, oh=(0, 0), oe=(0, 0), complement="closed"):
    """Forward dynamics of M0 by the modular methodology. complement: 'closed' | 'numeric'."""
    S = assemble(qh, dqh, qe, dqe, uh, ue, ph, pe, cuffs, oh, oe)
    C = S["C_closed"] if complement == "closed" else null_space(S["A"])
    # C^T (f0 - Mz z'') = 0  and  A z'' + b = 0
    lhs = np.vstack([C.T @ S["Mz"], S["A"]])
    rhs = np.r_[C.T @ S["f0"], -S["b"]]
    zdd = np.linalg.solve(lhs, rhs)
    S.update(zdd=zdd, C=C, constraint_residual=np.abs(S["A"] @ zdd + S["b"]).max())
    return zdd[:5], zdd[5:10], S


def measured_cuff_forces(qh, dqh, qe, dqe, ph, pe, cuffs, oh, oe, F):
    """Generalized cuff forces as measured by the controllers (sensor model only; they do not
    enter the dynamics, which are given by the projection above)."""
    Qh = np.zeros(5); Qe = np.zeros(5)
    for cf, Fc in zip(cuffs, F):
        _, Jh, _, _, Je, _ = cuff_state(cf, qh, dqh, qe, dqe, ph, pe, oh, oe)
        Qh += Jh.T @ Fc; Qe -= Je.T @ Fc
    return Qh, Qe


class MMMWalker(Walker):
    """Walker whose coupled continuous dynamics are solved by the modular methodology.
    Impacts, events and logs are those of Walker."""

    def __init__(self, *a, complement="closed", **kw):
        super().__init__(*a, **kw)
        self.complement = complement

    @classmethod
    def from_walker(cls, w: Walker, complement="closed"):
        m = cls(w.ph, w.ctrl_h, w.pe, w.ctrl_e, w.cuffs, ground_y=w.ground_y, complement=complement)
        m.fext = w.fext
        return m

    def evaluate(self, t, x, oh, oe):
        if not (self.has_exo and self.cuffs):
            return super().evaluate(t, x, oh, oe)
        qh, dqh, qe, dqe = self.split(x)
        # controllers need the measured interaction; evaluate it from the cuff law at the
        # current state (forces do not depend on accelerations)
        S0 = assemble(qh, dqh, qe, dqe, np.zeros(5), np.zeros(5), self.ph, self.pe, self.cuffs, oh, oe)
        Qh_m, Qe_m = measured_cuff_forces(qh, dqh, qe, dqe, self.ph, self.pe, self.cuffs, oh, oe, S0["F"])
        Qh_m = Qh_m + S0["Qtheta"].sum(0)            # anisotropic cuffs: moment of the cuff frame
        uh = self.ctrl_h(t, qh, dqh, Qh_m, self.ph)
        ue = self.ctrl_e(t, qe, dqe, Qe_m, self.pe) if self.ctrl_e else np.zeros(5)
        if self.fext is not None:
            uh_eff = uh + self.fext(t, qh, dqh)
        else:
            uh_eff = uh
        ddqh, ddqe, S = mmm_forward(qh, dqh, qe, dqe, uh_eff, ue, self.ph, self.pe, self.cuffs,
                                    oh, oe, self.complement)
        return np.r_[dqh, ddqh, dqe, ddqe], uh, ue, Qh_m, Qe_m, S["V"], S["P"]
