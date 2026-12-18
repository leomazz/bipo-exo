# bipo-exo

Planar five-link biped (BIPO, RABBIT-like) coupled to a five-link lower-limb exoskeleton through
spring–damper cuffs. Modular multibody model, hybrid zero dynamics (HZD) gait optimization and
analysis of exoskeleton mass, cuff stiffness, joint friction and assistance.

Code for the paper *Effects of exoskeleton mass, cuff stiffness, joint friction and assistance on
the optimized gait of an underactuated biped* (L. M. Mazzariol, P. Parik-Americano,
A. Forner-Cordero; submitted).

## Install and test

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                               # ~1 min
python examples/demo_gait.py 12
```

On first import, `bipoexo/fast.py` generates `bipoexo/_generated.py` with SymPy (about 1 s).

## Layout

```
bipoexo/            model (human, exoskeleton, cuffs), modular formulation (mmm), simulator,
                    controllers (HZD + partial feedback linearization), metrics
tests/              unit tests; tests/data holds reference matrices from the original Simulink model
examples/           demo_gait.py
studies/T1_gait_opt gait parametrization (Bézier, degree 5), constraints and SLSQP optimization
studies/T4_stability Poincaré-map eigenvalues
studies/T6_mass     case runner used by the grid
studies/T13_grid    case grid: case_grid.py (one case), run_local.py (parallel lists), condor/ (lists)
studies/T14_upright starting points of the gaits reported in the paper
studies/validate_mmm.py  re-simulation of an optimized gait with the full modular model
```

## Conventions

- `q1`: absolute angle of the stance shank (from +x); `q2..q5`: relative angles (stance knee,
  stance hip, swing hip relative to the torso, swing knee).
- Absolute angles: `th = S @ q` (`model.S`).
- Equations of motion: `M q̈ + C + G = U − Cφ[0, q̇2..q̇5] + Q_ext`, with `U[0] = 0` (underactuated).
- Cuff: `Cuff(link, s_h, s_e, k_ax, k_n, b_ax, b_n, n_h, n_e)`, `s` = axial distance from the
  base of the link, `n` = normal offset (misalignment).

## Case names

`A` biped alone; `R` exoskeleton mass rigidly attached; `B` passive exoskeleton on cuffs;
`C` self-carrying exoskeleton; `D<β>` assistive exoskeleton delivering β % of the human torque.
Tags: `mu` mass ratio, `k`/`b` cuff stiffness/damping, `dn`/`ds` misalignment,
`cf` factor on exoskeleton joint friction.

## License

MIT (see LICENSE).
