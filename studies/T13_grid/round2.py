"""T13 round 2: best-of table over every run so far + list of cross starts (condor/r2.txt).
For each case: (own) restart from its best z, with the new restore step; (C) human gait of the best
C (lowest human W+) + exo part of the case's own best z. A and R take only the human part.
  python studies/T13_grid/round2.py          -> prints the table, writes out/best_T13.md and condor/r2.txt
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                     # studies/
CASES = ["A", "R_mu0.12_cf0", "R_mu0.24_cf0", "R_mu0.36_cf0", "B_mu0.12_cf0", "B_mu0.24_cf0", "B_mu0.36_cf0",
         "C_mu0.24_cf0"] + [f"B_k{k}_b50_p1_cf0" for k in (1000, 3000, 10000, 30000)] + \
        [f"B_k5000_b50_p1_dn{a}_ds{b}_cf0" for a, b in ((5, 0), (10, 0), (0, 10), (0, 20))]


def runs(cfg):
    """(W+, |λ|, run dir name, z path relative to studies/) of every ok run of cfg."""
    dirs = [d for d in (HERE / "out").glob(f"{cfg}*") if d.is_dir() and (d.name == cfg or d.name[len(cfg)] == "_")]
    if cfg == "C_mu0.24_cf0":
        dirs.append(ROOT / "T12_smoothJ" / "out" / "C_grid")
    out = []
    for d in dirs:
        if d.name.endswith("_test"):
            continue
        try:
            s = json.loads((d / f"result_{cfg}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        z = d / f"z_{cfg}.npy"
        if s.get("ok") and z.exists():
            out.append((s["W_h_pos_per_m"], s.get("max_abs_lambda", float("nan")), d.name, z.relative_to(ROOT).as_posix()))
    return sorted(out)


rows = ["| caso | melhor W+/m | |λ| | execução | todas as execuções ok (W+/m) |", "|---|---|---|---|---|"]
best = {}
for c in CASES:
    r = runs(c)
    if not r:
        rows.append(f"| {c} | – | – | – | nenhuma ok |"); continue
    best[c] = r[0]
    rows.append(f"| {c} | {r[0][0]:.3f} | {r[0][1]:.3f} | {r[0][2]} | " + ", ".join(f"{w:.2f}" for w, *_ in r) + " |")
txt = "\n".join(rows) + "\n"
(HERE / "out" / "best_T13.md").write_text(txt, encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8", errors="replace"); print(txt)

zc = best["C_mu0.24_cf0"][3]
lines = []
for c in CASES:
    if c not in best:
        continue
    lines.append(f"{c}, _r2own, {best[c][3]}")
    if c != "C_mu0.24_cf0":
        lines.append(f"{c}, _r2C, {zc}" if c == "A" or c.startswith("R") else f"{c}, _r2C, {zc}+{best[c][3]}")
(HERE / "condor" / "r2.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
# split: A, R (fast) + part of the rest locally on the Zen (r2_local.txt); the rest on the pesquisador3 (r2_condor.txt)
fast = [l for l in lines if l.startswith(("A,", "R_"))]
rest = [l for l in lines if l not in fast]
n_condor = 16
(HERE / "condor" / "r2_condor.txt").write_text("\n".join(rest[:n_condor]) + "\n", encoding="utf-8")
(HERE / "condor" / "r2_local.txt").write_text("\n".join(fast + rest[n_condor:]) + "\n", encoding="utf-8")
print(f"condor/r2.txt: {len(lines)} execuções (partida C = {zc}); r2_condor.txt: {len(rest[:n_condor])}, "
      f"r2_local.txt: {len(fast) + len(rest[n_condor:])}")
