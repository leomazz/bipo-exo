"""T6 check -- local minima of the R cases. The specified warm start (z_A) gave a non-monotone
W+/m(mu) (R_mu0.24 > R_mu0.36). Here each R case is re-optimised starting from the other R
solutions of the same family (the one with the lowest J at this case's mu), i.e. continuation
in mu. Results go to out/continuation/ and never overwrite the specified runs.
T9: the same for the frictionless passive exo (family B_cf0):  continuation.py B
Run from the repo root:  python studies/T6_mass/continuation.py [R | B]   (default R)
"""
import sys, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runner as RN
G, O = RN.G, RN.O

OUT = HERE / "out"
CO = OUT / "continuation"
FAMILIES = {"R": [["R_mu0.12", "R_mu0.24", "R_mu0.36"], ["R_mu0.12_cf0", "R_mu0.24_cf0", "R_mu0.36_cf0"]],
            "B": [["B_mu0.12_cf0", "B_mu0.24_cf0", "B_mu0.36_cf0"]]}


def main(which="R"):
    CO.mkdir(exist_ok=True)
    O.OUT = CO
    log = open(CO / "progress.log", "a")
    rows = []
    with ProcessPoolExecutor(O.N_WORKERS) as pool:
        for fam in FAMILIES[which]:
            sols = {c: np.load(OUT / f"z_{c}.npy") for c in fam if (OUT / f"z_{c}.npy").exists()}
            for cfg in fam:
                if (CO / f"result_{cfg}.json").exists():
                    rows.append(json.loads((CO / f"result_{cfg}.json").read_text())); continue
                if cfg not in sols:                         # specified run missing (failed)
                    continue
                J0 = G.evaluate_step(sols[cfg], cfg)["J"]
                starts = {}
                for src, z in sols.items():
                    if src == cfg:
                        continue
                    r = G.evaluate_step(z, cfg)
                    starts[src] = (r["J"] if r["ok"] else np.inf, z)
                src = min(starts, key=lambda k: starts[k][0])
                t0 = time.time()
                if (CO / f"z_{cfg}.npy").exists():         # optimised before, result not written
                    z = np.load(CO / f"z_{cfg}.npy")
                    z, err = RN.restore(cfg, z, float(np.abs(O.full_residual(z, cfg)[0]).max()), pool, log)
                else:
                    RN._say(log, f"[{cfg}] continuation from {src} (J there {starts[src][0]:.3f}; "
                                 f"specified run {J0:.3f})")
                    z, _ = O.solve_slsqp(cfg, starts[src][1], pool, log)
                    z, err = O.polish(cfg, z, log)
                    z, err = RN.restore(cfg, z, err, pool, log)
                s, _ = O.validate(cfg, z)
                v = RN.viol_of(z, cfg)
                r = G.evaluate_step(z, cfg)
                res = dict(cfg=cfg, start=src, J=r["J"], J_specified=J0, viol=v, periodicity_err=err,
                           period_ptp=s["period_variation"], ok=bool(s["limit_cycle_ok"] and v < RN.VIOL_MAX),
                           tau_h_peak=s["tau_h_peak"], wall_time_s=time.time() - t0)
                np.save(CO / f"z_{cfg}.npy", z)
                (CO / f"result_{cfg}.json").write_text(json.dumps(res, indent=1, default=lambda v: np.asarray(v).tolist()))
                RN._say(log, f"[{cfg}] continuation DONE ok={res['ok']}  J={r['J']:.3f} (specified {J0:.3f})")
                rows.append(res)
    rows = [json.loads(p.read_text()) for fams in FAMILIES.values() for fam in fams for c in fam
            if (p := CO / f"result_{c}.json").exists()]            # summary over all families
    lines = ["cfg,start,J_continuation,J_specified,ok,viol,wall_time_h"]
    lines += [f"{r['cfg']},{r['start']},{r['J']:.4f},{r['J_specified']:.4f},{r['ok']},{r['viol']:.1e},"
              f"{r['wall_time_s'] / 3600:.2f}" for r in rows]
    (CO / "summary.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
