# T14 — starting points for the upright-gait optimum

The gaits reported in the paper come from these starting points. A direct-collocation
solution (CasADi/IPOPT, independent implementation) found a lower-cost optimum, with a stance
knee of 18–28°, than the first runs of `optimize.py` (46–49°). Starting from it, `optimize.py`
(objective `grid`, same constraints) converges to the gaits used in the paper.

`z_*.npy`: optimization vectors used as starts (18 variables; B with 30).

Re-optimize all cases (list in `studies/T13_grid/condor/`):

    python studies/T13_grid/run_local.py 8 4 - r4_upright.txt   # A, R, B, C, stiffness, friction
    python studies/T13_grid/run_local.py 4 4 - r5_D.txt         # assistive cases D
    python studies/T13_grid/run_local.py 4 4 - r6_friction.txt  # joint-friction levels

`r5_D.txt` and `r6_friction.txt` start from outputs of the previous round
(`studies/T13_grid/out/...`), so run the lists in this order.
No optimum is guaranteed to be global.
