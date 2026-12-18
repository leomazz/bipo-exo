"""Human (BIPO) <-> exoskeleton coupling by massless visco-elastic cuffs.

Each cuff joins a point on human link i to a point on the *same* exo link i.
  Delta  = r_h - r_e                      (world frame, m)
  V      = 1/2 Delta^T K_w Delta,   K_w = R(th_h) diag(k_ax, k_n) R(th_h)^T
  F_h    = -K_w Delta - B_w dDelta      force on the human point, F_e = -F_h
  Q_h    = J_h^T F_h  (+ anisotropy torque),   Q_e = J_e^T F_e
J are the FULL-chain Jacobians from the stance foot (2x5), so a cuff force on the
thigh also loads q1..q3 (the hip is not fixed in BIPO). This is what the MMM assembly
[S^T M; A] reduces to when the coupling elements are massless (see mmm.py).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .model import Params, S
from .fast import point_kin_link

LINK_NAMES = ["stance shank", "stance thigh", "torso", "swing thigh", "swing shank"]


@dataclass
class Cuff:
    link: int                 # 0..4 (same link index on human and exo)
    s_h: float                # axial distance from link base, human  [m]
    s_e: float                # axial distance from link base, exo    [m]
    k_ax: float = 5e3         # stiffness along the human link axis    [N/m]
    k_n: float = 5e3          # stiffness normal to the link           [N/m]
    b_ax: float = 50.0        # damping                                [N s/m]
    b_n: float = 50.0
    n_h: float = 0.0          # normal offset of the attachment (strap thickness/misalignment)
    n_e: float = 0.0
    name: str = ""


def _rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def cuff_state(cf: Cuff, qh, dqh, qe, dqe, ph: Params, pe: Params, oh, oe):
    rh, Jh, ah = point_kin_link(qh, dqh, cf.link, cf.s_h, cf.n_h, ph.l, oh)
    re, Je, ae = point_kin_link(qe, dqe, cf.link, cf.s_e, cf.n_e, pe.l, oe)
    return rh, Jh, ah, re, Je, ae


def coupling_forces(qh, dqh, qe, dqe, ph: Params, pe: Params, cuffs, oh=(0, 0), oe=(0, 0),
                    detail=False):
    """Generalized coupling forces on human (Qh) and exo (Qe), elastic energy V and
    dissipated power P (>=0). With detail=True also returns per-cuff world forces."""
    Qh = np.zeros(5); Qe = np.zeros(5); V = 0.0; P = 0.0; info = []
    for cf in cuffs:
        rh, Jh, _, re, Je, _ = cuff_state(cf, qh, dqh, qe, dqe, ph, pe, oh, oe)
        d = rh - re
        dd = Jh @ dqh - Je @ dqe
        th = S[cf.link] @ qh
        R = _rot(th)
        Kl = np.diag([cf.k_ax, cf.k_n]); Bl = np.diag([cf.b_ax, cf.b_n])
        Kw = R @ Kl @ R.T; Bw = R @ Bl @ R.T
        F = -Kw @ d - Bw @ dd                     # on the human point
        Qh += Jh.T @ F
        Qe += -Je.T @ F
        if cf.k_ax != cf.k_n:                      # dV/dth of an orientation-dependent spring
            dR = np.array([[-np.sin(th), -np.cos(th)], [np.cos(th), -np.sin(th)]])
            dK = dR @ Kl @ R.T + R @ Kl @ dR.T
            Qh += -0.5 * (d @ dK @ d) * S[cf.link]
        V += 0.5 * d @ Kw @ d
        P += dd @ Bw @ dd
        if detail:
            info.append(dict(name=cf.name, r_h=rh, r_e=re, delta=d, F_h=F,
                             F_local=R.T @ F))      # [axial, normal] in human link frame
    if detail:
        return Qh, Qe, V, P, info
    return Qh, Qe, V, P


def default_cuffs(ph: Params, pe: Params, k=5e3, b=50.0, foot_k=5e4, foot_b=200.0,
                  torso=True):
    """Thigh + shank cuffs on both legs, pelvis/torso harness and a stiff 'shoe' at the
    swing foot. Stance foot is shared through the common ground pin (no cuff needed).
    Positions follow the user's ratios (0.25 l1, 0.75 l2, 0.2 l3, 0.75 l4, 0.25 l5)
    re-expressed from each link base."""
    lh, le = ph.l, pe.l
    cs = [
        Cuff(0, 0.75 * lh[0], 0.75 * le[0], k, k, b, b, name="stance shank"),   # base = foot
        Cuff(1, 0.25 * lh[1], 0.25 * le[1], k, k, b, b, name="stance thigh"),   # base = knee
        Cuff(3, 0.75 * lh[3], 0.75 * le[3], k, k, b, b, name="swing thigh"),    # base = hip
        Cuff(4, 0.25 * lh[4], 0.25 * le[4], k, k, b, b, name="swing shank"),    # base = knee
        Cuff(4, lh[4], le[4], foot_k, foot_k, foot_b, foot_b, name="swing foot (shoe)"),
    ]
    if torso:
        cs.insert(2, Cuff(2, 0.2 * lh[2], 0.2 * le[2], k, k, b, b, name="pelvis/torso"))
    return cs
