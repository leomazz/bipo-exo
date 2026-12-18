"""Re-simulate optimized gaits with the modular-methodology dynamics (MMMWalker) and compare
with the force-element Walker used during optimization.
Usage: python studies/validate_mmm.py <zdir> case1 case2 ...   (case = gait.py case string)"""
import sys, json, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "studies" / "T1_gait_opt"))
import gait as G
from bipoexo.mmm_dynamics import MMMWalker
from bipoexo.metrics import summarize

N = int(dict(a.split("=") for a in sys.argv if a.startswith("n=")).get("n", 30)) if any(a.startswith("n=") for a in sys.argv) else 30


def run(w, x0, oh, oe, n):
    logs = w.walk(x0, n, oh, oe, **G.SIM_KW)
    T = np.array([lg.t[-1] for lg in logs])
    return logs, T


def main(zdir, cases):
    out = []
    for cfg in cases:
        z = np.load(Path(zdir) / f"z_{cfg}.npy")
        w, x0, oh, oe, geo = G.setup(z, cfg)
        t0 = time.time(); lf, Tf = run(w, x0, oh, oe, N); tf = time.time() - t0
        wm = MMMWalker.from_walker(w, complement="closed")
        t0 = time.time(); lm, Tm = run(wm, x0, oh, oe, N); tm = time.time() - t0
        sf = summarize(lf, w.ph, w.pe, w.cuffs); sm = summarize(lm, w.ph, w.pe, w.cuffs)
        xf, xm = lf[-1].x[-1], lm[-1].x[-1]
        r = dict(cfg=cfg, steps=(len(lf), len(lm)), all_touchdown=all(l.ended_by == "touchdown" for l in lm),
                 period_fe=float(Tf.mean()), period_mmm=float(Tm.mean()),
                 period_ptp_mmm=float(Tm.max() - Tm.min()),
                 max_dperiod=float(np.abs(Tf - Tm).max()),
                 W_fe=float(sf["W_h_pos_per_m"]), W_mmm=float(sm["W_h_pos_per_m"]),
                 tau_fe=np.round(sf["tau_h_peak"], 6).tolist(), tau_mmm=np.round(sm["tau_h_peak"], 6).tolist(),
                 max_dstate_final=float(np.abs(xf - xm).max()), wall_fe_s=tf, wall_mmm_s=tm)
        out.append(r); print(json.dumps(r), flush=True)
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("n=")]
    res = main(args[0], args[1:])
    Path(args[0], "validate_mmm.json").write_text(json.dumps(res, indent=1))
