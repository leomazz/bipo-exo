"""Numeric MMM (Orsino / Matarazzo) assembly of the human + exo + massless cuffs.

Corrected version of coupling_equations_v3 / coupled_model.mlx:
  * redundant coordinates z = [qh(5), qe(5), p_h,1..n (2n), p_e,1..n (2n)]
    (cuff attachment points as massless 'bodies'); NO scalar distance d_i
    (d_i -> 0 makes the constraint Jacobian singular -- the 'rank 44' warning);
  * constraints  p_h,i - r_h,i(qh) = 0 ,  p_e,i - r_e,i(qe) = 0
    -> A zdd = b with A = [[-Jh, 0, I, 0], [0, -Je, 0, I]], b = [dJh dqh; dJe dqe];
  * the spring acts on the RELATIVE displacement p_h - p_e (not on absolute x, y);
  * S = null(A) evaluated numerically, [S^T M; A] zdd = [S^T f; b].
Used only to prove equivalence with coupling.py (penalty J^T F); it is ~3x slower.
"""
import numpy as np
from scipy.linalg import null_space
from .model import Params, dynamics_terms, joint_friction, S as SEL
from .coupling import cuff_state, _rot


def mmm_accelerations(qh, dqh, qe, dqe, uh, ue, ph: Params, pe: Params, cuffs,
                      oh=(0, 0), oe=(0, 0)):
    n = len(cuffs)
    nz = 10 + 4 * n
    Mh, Ch, Gh = dynamics_terms(qh, dqh, ph)
    Me, Ce, Ge = dynamics_terms(qe, dqe, pe)
    M = np.zeros((nz, nz)); M[:5, :5] = Mh; M[5:10, 5:10] = Me
    f = np.zeros(nz)
    f[:5] = uh - joint_friction(dqh, ph) - Ch - Gh
    f[5:10] = ue - joint_friction(dqe, pe) - Ce - Ge
    A = np.zeros((4 * n, nz)); b = np.zeros(4 * n)
    ih = 10; ie = 10 + 2 * n
    for i, cf in enumerate(cuffs):
        rh, Jh, ah, re, Je, ae = cuff_state(cf, qh, dqh, qe, dqe, ph, pe, oh, oe)
        r = slice(2 * i, 2 * i + 2); rr = slice(2 * n + 2 * i, 2 * n + 2 * i + 2)
        A[r, :5] = -Jh; A[r, ih + 2 * i: ih + 2 * i + 2] = np.eye(2); b[r] = ah
        A[rr, 5:10] = -Je; A[rr, ie + 2 * i: ie + 2 * i + 2] = np.eye(2); b[rr] = ae
        # visco-elastic element between the two massless points
        d = rh - re; dd = Jh @ dqh - Je @ dqe
        R = _rot(SEL[cf.link] @ qh)
        F = -R @ np.diag([cf.k_ax, cf.k_n]) @ R.T @ d - R @ np.diag([cf.b_ax, cf.b_n]) @ R.T @ dd
        f[ih + 2 * i: ih + 2 * i + 2] += F
        f[ie + 2 * i: ie + 2 * i + 2] -= F
    Sn = null_space(A)                     # nz x 10
    Mf = np.vstack([Sn.T @ M, A])
    ff = np.r_[Sn.T @ f, b]
    zdd = np.linalg.lstsq(Mf, ff, rcond=None)[0]
    return zdd[:5], zdd[5:10], Sn, A


def distance_constraint_rank(qh, qe, ph, pe, cuffs, oh=(0, 0), oe=(0, 0)):
    """Rank of the user's 'III' constraint block (d_i^2 = |p_h - p_e|^2) w.r.t. [p_h, p_e, d].
    Drops by one for every cuff with d_i = 0 -> explains the MATLAB 'rank deficient' warning."""
    n = len(cuffs)
    dq = np.zeros(5)
    A = np.zeros((n, 5 * n))
    for i, cf in enumerate(cuffs):
        rh, _, _, re, _, _ = cuff_state(cf, qh, dq, qe, dq, ph, pe, oh, oe)
        dlt = rh - re; d = np.linalg.norm(dlt)
        A[i, 2 * i:2 * i + 2] = -2 * dlt
        A[i, 2 * n + 2 * i:2 * n + 2 * i + 2] = 2 * dlt
        A[i, 4 * n + i] = 2 * d
    return np.linalg.matrix_rank(A, tol=1e-12), n
