"""Demo: torque/energy demand of BIPO walking alone vs. coupled to an exoskeleton.

NOTE: the virtual constraints are the same in all cases, so the added exo mass changes the
zero dynamics and the gait speed. Compare metrics per metre / at the printed speed; for an
equal-speed comparison re-optimise the gait per configuration (see CLAUDE_CODE_TASKS.md).
  A  BIPO alone
  B  BIPO + PASSIVE exo (u_e = 0); human controller measures & compensates cuff forces
  C  BIPO + ACTIVE exo: exo tracks the same virtual constraints with its OWN model
     (carries itself; does not compensate cuff forces); human as in B
Run:  python examples/demo_gait.py [n_steps]     (~3 s CPU per coupled step)
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parents[1]; sys.path.insert(0, str(ROOT))
from bipoexo.model import Params
from bipoexo.exo import exo_params_default
from bipoexo.coupling import default_cuffs
from bipoexo.controllers import zero_torque
from bipoexo.scenarios import reference_controller, initial_state, cadence_regulator
from bipoexo.sim import Walker
from bipoexo.metrics import summarize, stitch, JOINTS

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
REGULATE = False       # experimental torso-lean cadence loop (oscillates; see docs)
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
ph = Params(); pe = exo_params_default(); cuffs = default_cuffs(ph, pe)

cases = {
    "A_alone": Walker(ph, reference_controller(ph)),
    "B_passive_exo": Walker(ph, reference_controller(ph, comp_coupling=True), pe, zero_torque, cuffs),
    "C_active_exo": Walker(ph, reference_controller(ph, comp_coupling=True), pe,
                           reference_controller(pe), cuffs),
}
res, logs_all = {}, {}
for name, w in cases.items():
    x0, oh, oe = initial_state(with_exo=w.has_exo)
    logs = w.walk(x0, N, oh, oe, on_step=cadence_regulator(0.30) if REGULATE else None)
    logs_all[name] = logs
    s = summarize(logs, ph, pe if w.has_exo else None, cuffs if w.has_exo else ())
    s["ended_by"] = logs[-1].ended_by
    s["lean_final"] = w.ctrl_h.lean
    s["last_periods"] = np.array([lg.t[-1] for lg in logs[-5:]])
    res[name] = s
    print(f"\n== {name}: {s['steps']} steps, last={s['ended_by']}")
    for k, v in s.items():
        if k in ("steps", "ended_by"): continue
        if isinstance(v, dict):
            print(f"  {k}: " + ", ".join(f"{a}={b:.1f}" for a, b in v.items()))
        else:
            print(f"  {k}: {np.round(v, 4)}")

json.dump({k: {a: (b.tolist() if isinstance(b, np.ndarray) else b) for a, b in v.items()}
           for k, v in res.items()}, open(OUT / "summary.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
for name, logs in logs_all.items():
    lg = logs[-1]; s = lg.t / lg.t[-1]
    for j in range(4):
        ax.flat[j].plot(s, lg.uh[:, j + 1], label=name)
for j in range(4):
    ax.flat[j].set_title(f"human torque {JOINTS[j]} [N m]"); ax.flat[j].grid(alpha=.3)
ax.flat[2].set_xlabel("step phase [-]"); ax.flat[3].set_xlabel("step phase [-]")
ax.flat[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "human_torques_last_step.png", dpi=130)

fig, ax = plt.subplots(figsize=(8, 3.5))
from bipoexo.coupling import coupling_forces
for name in ("B_passive_exo", "C_active_exo"):
    lg = logs_all[name][-1]
    F = np.array([[np.linalg.norm(c["F_h"]) for c in
                   coupling_forces(x[:5], x[5:10], x[10:15], x[15:20], ph, pe, cuffs, lg.oh, lg.oe,
                                   detail=True)[4]] for x in lg.x])
    ax.plot(lg.t / lg.t[-1], F.sum(1), label=f"{name}: sum |F_cuff|")
ax.set_xlabel("step phase [-]"); ax.set_ylabel("N"); ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "cuff_forces_last_step.png", dpi=130)
print("\nsaved to", OUT)
