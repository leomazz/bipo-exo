"""T13 summary: exact W+/m before (original result) and after (grid re-optimisation) per case."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ORIG = {"A": ROOT / "T1_gait_opt" / "out" / "result_A.json"}
for d in ("T6_mass", "T7_stiffness", "T8_misalignment"):
    for p in (ROOT / d / "out").glob("result_*.json"):
        ORIG.setdefault(p.stem[7:], p)
rows = ["| caso | W+/m antes | W+/m grid | Δ [%] | ok | |λ| | viol | stopped_by_time | tempo [h] |", "|---|---|---|---|---|---|---|---|---|"]
for r in sorted((HERE / "out").glob("*/result_*.json")):
    try:
        s = json.loads(r.read_text(encoding="utf-8")); cfg = r.stem[7:]
    except (ValueError, OSError):                      # empty / partial file (job killed mid-write)
        rows.append(f"| {r.parent.name} | – | arquivo ilegível: {r.name} |"); continue
    if "error" in s:
        rows.append(f"| {r.parent.name} | – | FALHOU: {s['error']} |"); continue
    w0 = json.loads(ORIG[cfg].read_text()).get("W_h_pos_per_m") if cfg in ORIG else float("nan")
    w1 = s["W_h_pos_per_m"]
    rows.append(f"| {r.parent.name} | {w0:.2f} | {w1:.2f} | {100 * (w1 - w0) / w0:+.1f} | {s['ok']} | "
                f"{s['max_abs_lambda']:.3f} | {s['viol']:.1e} | {s.get('stopped_by_time')} | {s['wall_time_s'] / 3600:.2f} |")
txt = "\n".join(rows) + "\n"
(HERE / "out" / "summary_T13.md").write_text(txt, encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8", errors="replace"); print(txt)
