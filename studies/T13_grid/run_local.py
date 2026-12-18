"""Run the T13c cases (condor/ms2.txt) locally, P at a time, 1 worker + 1 BLAS thread each.
Each case resumes from its z_<case>_last.npy if present (bring them from J: first with
condor/sync_from_p3.ps1). Logs: logs_local/<case><tag>.log
  python studies/T13_grid/run_local.py [P=8] [max_hours=3] [filtro|-] [lista=ms2.txt]
filtro (opcional): só os casos cujo nome contém algum dos textos separados por vírgula (ex.: k3000,k10000);
"-" = todos. lista: arquivo em condor/ (ex.: r2.txt).
"""
import os, sys, json, time, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = int(sys.argv[1]) if len(sys.argv) > 1 else 8
H = sys.argv[2] if len(sys.argv) > 2 else "3"
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MKL_NUM_THREADS="1")
jobs = [[x.strip() for x in l.split(",")] for l in (HERE / "condor" / (sys.argv[4] if len(sys.argv) > 4 else "ms2.txt")).read_text().splitlines() if l.strip()]
if len(sys.argv) > 3 and sys.argv[3] != "-":
    keys = sys.argv[3].split(",")
    jobs = [j for j in jobs if any(k in j[0] + j[1] for k in keys)]
logs = HERE / "logs_local"; logs.mkdir(exist_ok=True)
running = []
while jobs or running:
    while jobs and len(running) < P:
        cfg, tag, start = jobs.pop(0)
        res = HERE / "out" / f"{cfg}{tag}" / f"result_{cfg}.json"
        try:                                            # skip only a successful result (empty/failed = killed job)
            if json.loads(res.read_text(encoding="utf-8")).get("ok") is True:
                print(f"{cfg}{tag}: já tem result, pulado"); continue
        except (OSError, ValueError):
            pass
        f = open(logs / f"{cfg}{tag}.log", "a")
        p = subprocess.Popen([sys.executable, str(HERE / "case_grid.py"), cfg, "grid", H, "1", tag, start],
                             stdout=f, stderr=subprocess.STDOUT, env=env)
        running.append((p, f, f"{cfg}{tag}", time.time()))
        print(f"[{time.strftime('%H:%M')}] início {cfg}{tag}", flush=True)
    for r in running[:]:
        if r[0].poll() is not None:
            r[1].close(); running.remove(r)
            print(f"[{time.strftime('%H:%M')}] fim {r[2]} (código {r[0].returncode}, {(time.time() - r[3]) / 3600:.2f} h)", flush=True)
    time.sleep(10)
print("todos terminados")
