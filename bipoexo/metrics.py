"""Gait metrics from Walker logs (last `n_last` steps = steady state)."""
import numpy as np
from .model import swing_foot
from .coupling import coupling_forces

JOINTS = ["knee_st", "hip_st", "hip_sw", "knee_sw"]      # q2..q5


def _work(t, u, dq):
    P = (u[:, 1:] * dq[:, 1:])                            # joint power, q2..q5
    pos = np.trapezoid(np.clip(P, 0, None), t, axis=0)
    neg = np.trapezoid(np.clip(P, None, 0), t, axis=0)
    return pos, neg


def summarize(logs, ph, pe=None, cuffs=(), n_last=3):
    L = logs[-n_last:]
    T = sum(lg.t[-1] for lg in L)
    dist = sum(swing_foot(lg.x[-1, :5], lg.x[-1, 5:10], ph)[0][0] for lg in L)
    out = dict(steps=len(logs), period=T / len(L), step_len=dist / len(L), speed=dist / T)
    uh = np.vstack([lg.uh for lg in L]); out["tau_h_peak"] = np.abs(uh).max(0)[1:]
    out["tau_h_rms"] = np.sqrt(np.mean(uh[:, 1:] ** 2, 0))
    pos = neg = 0
    pe_pos = 0
    Ed = 0.0
    for lg in L:
        p_, n_ = _work(lg.t, lg.uh, lg.x[:, 5:10]); pos = pos + p_; neg = neg + n_
        if pe is not None:
            pe_pos = pe_pos + _work(lg.t, lg.ue, lg.x[:, 15:20])[0]
            Ed += np.trapezoid(lg.Pc, lg.t)
    m_tot = ph.m.sum() + (pe.m.sum() if pe is not None else 0)
    out["W_h_pos_per_m"] = pos.sum() / dist
    out["CoT_h"] = pos.sum() / (ph.m.sum() * ph.g * dist)   # human positive work / (m_h g d)
    if pe is not None:
        out["tau_e_peak"] = np.abs(np.vstack([lg.ue for lg in L])).max(0)[1:]
        out["W_e_pos_per_m"] = pe_pos.sum() / dist
        out["E_cuff_diss_per_m"] = Ed / dist
        F = []
        for lg in L:
            for x in lg.x[::5]:
                info = coupling_forces(x[:5], x[5:10], x[10:15], x[15:20], ph, pe, cuffs,
                                       lg.oh, lg.oe, detail=True)[4]
                F.append([np.linalg.norm(c["F_h"]) for c in info])
        out["cuff_F_peak"] = dict(zip([c.name for c in cuffs], np.max(F, 0)))
    return out


def stitch(logs, ph, field="uh"):
    """Concatenate a logged quantity over steps with absolute time."""
    t0 = 0.0; ts = []; ys = []
    for lg in logs:
        ts.append(lg.t + t0); ys.append(getattr(lg, field)); t0 += lg.t[-1]
    return np.concatenate(ts), np.vstack(ys)
