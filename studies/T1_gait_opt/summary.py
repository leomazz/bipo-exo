"""T1 -- A/B/C table (out/summary.csv) and torque/cuff-force figures from the optimised gaits.
Run after optimize.py:  python studies/T1_gait_opt/summary.py"""
import sys, csv, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gait as G
from bipoexo.metrics import JOINTS
from bipoexo.coupling import coupling_forces
from bipoexo.actuators import DCMotor, electrical_energy

OUT = HERE / "out"
CFG = {"A": "BIPO alone", "B": "BIPO + passive exo", "C": "BIPO + active exo (self-carrying)"}
for _p in sorted(OUT.glob("result_D*.json")):
    _c = _p.stem.split("_")[1]
    CFG[_c] = f"BIPO + assistive exo, cuff-force control, beta = {G.beta_of(_c):.2f}"


def make_row(cfg, description, s, z):
    """summary.csv row for result dict s (optimize.validate output) and solution z.
    Returns (row, (walker, one-step log))."""
    r = dict(cfg=cfg, description=description, limit_cycle_ok=s["limit_cycle_ok"],
             periodicity_err=s["periodicity_err"], period=s["period"], period_ptp_30steps=s["period_variation"],
             step_len=s["step_len"], speed=s["speed"])
    for j, n in enumerate(JOINTS):
        r[f"tau_h_peak_{n}"] = s["tau_h_peak"][j]
    for j, n in enumerate(JOINTS):
        r[f"tau_h_rms_{n}"] = s["tau_h_rms"][j]
    r.update(W_h_pos_per_m=s["W_h_pos_per_m"], CoT_h=s["CoT_h"],
             W_e_pos_per_m=s.get("W_e_pos_per_m", 0.0), E_cuff_diss_per_m=s.get("E_cuff_diss_per_m", 0.0))
    if "tau_e_peak" in s:
        for j, n in enumerate(JOINTS):
            r[f"tau_e_peak_{n}"] = s["tau_e_peak"][j]
    for name, v in s.get("cuff_F_peak", {}).items():
        r[f"F_cuff_peak[{name}]"] = v
    w, x0, oh, oe, geo = G.setup(z, cfg)
    lg = w.step(x0, oh, oe if oe is not None else (0, 0), **G.SIM_KW)
    # T5: electrical energy of the human joint motors (original DC motor, N = 1)
    for tag, eta in (("noregen", 0.0), ("regen", 1.0)):
        E, inf = electrical_energy(lg.t, lg.uh[:, 1:], lg.x[:, 6:10], DCMotor(), regen=eta)
        r[f"E_el_h_per_m_{tag}"] = E.sum() / s["step_len"]
    r["E_joule_h_per_m"] = inf["E_joule"].sum() / s["step_len"]
    r["i_h_peak"] = inf["i_peak"].max(); r["V_h_peak"] = inf["V_peak"].max()
    return r, (w, lg)


def write_csv(rows, path):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)


def main():
    rows, logs_all = [], {}
    for cfg in CFG:
        p = OUT / f"result_{cfg}.json"
        if not p.exists():
            continue
        r, logs_all[cfg] = make_row(cfg, CFG[cfg], json.loads(p.read_text()), np.load(OUT / f"z_{cfg}.npy"))
        rows.append(r)
    write_csv(rows, OUT / "summary.csv")
    print(open(OUT / "summary.csv").read())

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for cfg, (w, lg) in logs_all.items():
        for j in range(4):
            ax.flat[j].plot(lg.t / lg.t[-1], lg.uh[:, j + 1], label=f"{cfg}: {CFG[cfg]}")
    for j in range(4):
        ax.flat[j].set_title(f"human torque {JOINTS[j]} [N m]"); ax.flat[j].grid(alpha=.3)
    ax.flat[0].legend(fontsize=8)
    for a in ax[1]:
        a.set_xlabel("step phase [-]")
    fig.tight_layout(); fig.savefig(OUT / "human_torques.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for cfg, (w, lg) in logs_all.items():
        if not w.has_exo:
            continue
        F = np.array([[np.linalg.norm(c["F_h"]) for c in
                       coupling_forces(x[:5], x[5:10], x[10:15], x[15:20], w.ph, w.pe, w.cuffs, lg.oh, lg.oe,
                                       detail=True)[4]] for x in lg.x])
        for k, c in enumerate(w.cuffs):
            ax.plot(lg.t / lg.t[-1], F[:, k], ls={"B": "-", "C": "--"}.get(cfg, ":"), label=f"{cfg}: {c.name}")
    ax.set_xlabel("step phase [-]"); ax.set_ylabel("|F_cuff| [N]"); ax.grid(alpha=.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "cuff_forces.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
