"""Re-simulate the final (best multistart) gaits with the modular formulation (MMMWalker) and
compare with the reduced form used in the optimization (studies/validate_mmm.py, 30 steps).
Cases with an exoskeleton only (A and R have no coupling). Output: out/validate_mmm_best.{json,md}
  python studies/T13_grid/validate_best.py
"""
import sys, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import validate_mmm as V

CASES = [f"B_mu{m}_cf0" for m in ("0.12", "0.24", "0.36")] + ["C_mu0.24_cf0"] + \
        [f"B_k{k}_b50_p1_cf0" for k in (1000, 3000, 10000, 30000)] + \
        [f"D{b}_mu0.24_cf0" for b in (0, 10, 25, 50)] + [f"B_mu{m}" for m in ("0.12", "0.24", "0.36")] + ["C"]


def best_dir(cfg):
    best = (float("inf"), None)
    for d in (HERE / "out").glob(f"{cfg}_*"):
        if d.name.endswith("_test"):
            continue
        try:
            r = json.loads((d / f"result_{cfg}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if r.get("ok") and r["W_h_pos_per_m"] < best[0]:
            best = (r["W_h_pos_per_m"], d)
    if (HERE / "out" / cfg / f"result_{cfg}.json").exists() and best[1] is None:
        best = (0, HERE / "out" / cfg)
    return best[1]


res = []
for cfg in CASES:
    d = best_dir(cfg)
    if d is None:
        print(f"{cfg}: sem solução"); continue
    r = V.main(str(d), [cfg])[0]
    r["run"] = d.name
    res.append(r)
(HERE / "out" / "validate_mmm_best.json").write_text(json.dumps(res, indent=1))
rows = ["| caso | execução | ΔT máx [s] | ptp T (modular) [s] | W+ reduzido | W+ modular | ΔW+ [%] | Δ estado final máx | todos tocaram |",
        "|---|---|---|---|---|---|---|---|---|"]
for r in res:
    rows.append(f"| {r['cfg']} | {r['run']} | {r['max_dperiod']:.1e} | {r['period_ptp_mmm']:.1e} | {r['W_fe']:.3f} | {r['W_mmm']:.3f} | "
                f"{100 * (r['W_mmm'] - r['W_fe']) / r['W_fe']:+.4f} | {r['max_dstate_final']:.1e} | {r['all_touchdown']} |")
txt = "\n".join(rows) + "\n"
(HERE / "out" / "validate_mmm_best.md").write_text(txt, encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8", errors="replace"); print(txt)
