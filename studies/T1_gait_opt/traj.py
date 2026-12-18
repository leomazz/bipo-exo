"""T0 -- steady-state step trajectory of an optimised gait, for the paper figures.

save_traj(z, cfg, path): walks n steps from z and saves the LAST step to an .npz with
  t, qh, dqh, uh, qe, dqe, ue                   (exo arrays are empty for A / R cases)
  cuff_names, F_cuff (n_t, n_cuff, 2)           world force of each cuff ON THE HUMAN [N]
  F_ground (n_t, 2)                             total Fx, Fy on the stance foot/feet [N]
  F_ground_h, F_ground_e (n_t, 2)               split per body (cuffs are internal forces)
  cfg, T, step_len
Run from the repo root:  python studies/T1_gait_opt/traj.py [A B C]   (T0)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gait as G
from bipoexo.coupling import coupling_forces
from bipoexo.fast import point_kin_link


def _body_force(p, q, dq, ddq):
    F = np.zeros(2)
    s_com = p.com_s()
    for i in range(5):
        _, J, a = point_kin_link(q, dq, i, s_com[i], 0.0, p.l)
        F += p.m[i] * (J @ ddq + a)
    F[1] += p.m.sum() * p.g
    return F


def step_traj(z, cfg, n=3):
    w, x0, oh, oe, geo = G.setup(z, cfg)
    logs = w.walk(x0, n, oh, oe if oe is not None else (0, 0), **G.SIM_KW)
    if len(logs) < n or logs[-1].ended_by != "touchdown":
        raise RuntimeError(f"{cfg}: walk failed at step {len(logs)}")
    lg = logs[-1]
    ex = w.has_exo
    Fc, Fh, Fe, ue = [], [], [], []
    for t, x in zip(lg.t, lg.x):
        xd, uh_, ue_ = w.evaluate(t, x, lg.oh, lg.oe)[:3]
        fh = _body_force(w.ph, x[:5], x[5:10], xd[5:10])
        if ex:
            det = coupling_forces(x[:5], x[5:10], x[10:15], x[15:20], w.ph, w.pe, w.cuffs, lg.oh, lg.oe,
                                  detail=True)[4]
            fc = np.array([c["F_h"] for c in det])
            fe = _body_force(w.pe, x[10:15], x[15:20], xd[15:20]) + fc.sum(0)
            fh = fh - fc.sum(0)
            Fc.append(fc); Fe.append(fe)
        Fh.append(fh)
    Fh = np.array(Fh)
    Fe = np.array(Fe) if ex else np.zeros((0, 2))
    out = dict(cfg=cfg, t=lg.t, qh=lg.x[:, :5], dqh=lg.x[:, 5:10], uh=lg.uh,
               qe=lg.x[:, 10:15] if ex else np.zeros((0, 5)), dqe=lg.x[:, 15:20] if ex else np.zeros((0, 5)),
               ue=lg.ue if ex else np.zeros((0, 5)),
               cuff_names=np.array([c.name for c in w.cuffs]) if ex else np.array([], dtype=str),
               F_cuff=np.array(Fc) if ex else np.zeros((0, 0, 2)),
               F_ground_h=Fh, F_ground_e=Fe, F_ground=Fh + (Fe if ex else 0.0),
               T=lg.t[-1], step_len=float(G.swing_y_on_manifold(geo, w.ph, 1.0)[0]))
    return out


def save_traj(z, cfg, path, n=3):
    d = step_traj(z, cfg, n)
    np.savez(path, **d)
    return d


if __name__ == "__main__":
    out = HERE / "out"
    for cfg in sys.argv[1:] or ["A", "B", "C"]:
        d = save_traj(np.load(out / f"z_{cfg}.npy"), cfg, out / f"traj_{cfg}.npz")
        print(f"{cfg}: T={d['T']:.4f} s  L={d['step_len']:.4f} m  n_t={len(d['t'])}  "
              f"Fy min={d['F_ground'][:, 1].min():.2f} N  max|F_cuff|="
              f"{np.abs(d['F_cuff']).max() if d['F_cuff'].size else 0:.2f} N", flush=True)
