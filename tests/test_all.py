"""Verification suite for bipoexo.   Run:  pytest -q tests
Each test checks one claim of the review (see REVIEW.md)."""
import sys
from pathlib import Path
import numpy as np
import pytest
import scipy.io as sio
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).parents[1]))
from bipoexo.model import (Params, dynamics_terms, dynamics_terms_ref, impact_map, energy,
                           R_RELABEL, swing_foot, joints)
from bipoexo.coupling import Cuff, coupling_forces, default_cuffs
from bipoexo.mmm import mmm_accelerations, distance_constraint_rank
from bipoexo.exo import exo_params_default
from bipoexo.sim import Walker, total_energy
from bipoexo.controllers import zero_torque

DATA = Path(__file__).parent / "data"
RNG = np.random.default_rng(42)
PH = Params()
PE = exo_params_default()


def rand_state(scale=0.3):
    q = np.array([1.2, 0.75, 5.9, 3.55, -0.75]) + RNG.normal(0, scale, 5)
    return q, RNG.normal(0, 2.0, 5)


# --------------------------------------------------------------- 1. BIPO model vs MATLAB
def test_bipo_matches_matlab_export():
    from matlab_ref import load_matrix
    Mm, Cm, Gm = load_matrix("M"), load_matrix("C"), load_matrix("G")
    for _ in range(20):
        q, dq = rand_state(2.0)
        M, C, G = dynamics_terms(q, dq, PH)
        assert np.allclose(M, Mm(q, dq, PH), atol=1e-12)
        assert np.allclose(G, Gm(q, dq, PH).ravel(), atol=1e-12)
        assert np.allclose(C, Cm(q, dq, PH) @ dq, atol=1e-12)
        M2, C2, G2 = dynamics_terms_ref(q, dq, PH)          # closed-form == loop version
        assert np.allclose(M, M2) and np.allclose(C, C2) and np.allclose(G, G2)


# --------------------------------------------------------------- 2. impact map
def _recorded_impacts():
    d = sio.loadmat(DATA / "FL_Results.mat")
    T, Q, dQ, ti = d["T"].ravel(), d["Qt"], d["dQt"], d["ti"].ravel()
    for t in ti[:-1]:
        ii = np.where(np.isclose(T, t))[0]
        yield Q[ii[0]], dQ[ii[0]], Q[ii[-1]], dQ[ii[-1]]


def test_original_simulink_does_not_relabel_velocities():
    """calcImpact.m: q+ = R q- + p but dq+ is NOT multiplied by R (bug in the base model)."""
    for qm, dqm, qp_sim, dqp_sim in _recorded_impacts():
        qp, dqp_ok, _ = impact_map(qm, dqm, PH, relabel_velocity=True)
        _, dqp_bug, _ = impact_map(qm, dqm, PH, relabel_velocity=False)
        assert np.allclose(qp, qp_sim, atol=1e-6)
        assert np.abs(dqp_bug - dqp_sim).max() < 5e-3          # Simulink reproduces the bug
        assert np.abs(dqp_ok - dqp_sim).max() > 0.2            # ... and differs from physics


def test_impact_relabel_is_physical():
    """With dq+ = R dq_post the post-impact state is the same physical motion:
    hip velocity and kinetic energy agree with the floating-base impact solution."""
    from bipoexo.model import extended_terms, point_kin, chain
    for qm, dqm, _, _ in _recorded_impacts():
        qp, dqp, F = impact_map(qm, dqm, PH)
        De, E = extended_terms(qm, PH)
        K = np.block([[De, -E.T], [E, np.zeros((2, 2))]])
        z = np.linalg.solve(K, np.r_[De @ np.r_[dqm, 0, 0], 0, 0])[:7]   # [dq_post, v0]
        assert np.allclose(E @ z, 0, atol=1e-12)                          # new stance foot at rest
        hip_old = point_kin(qm, z[:5], chain(1, PH.l[1], 0, PH))[1] @ z[:5] + z[5:]
        hip_new = point_kin(qp, dqp, chain(1, PH.l[1], 0, PH))[1] @ dqp
        assert np.allclose(hip_old, hip_new, atol=1e-10)
        T_new, _ = energy(qp, dqp, PH)
        assert np.isclose(T_new, 0.5 * z @ De @ z)
        assert T_new <= energy(qm, dqm, PH)[0] + 1e-12                     # plastic impact
        assert F[1] > 0                                                   # ground pushes up
        _, dq_bug, _ = impact_map(qm, dqm, PH, relabel_velocity=False)
        assert not np.allclose(point_kin(qp, dq_bug, chain(1, PH.l[1], 0, PH))[1] @ dq_bug,
                               hip_old, atol=1e-2)                        # bug = wrong motion


# --------------------------------------------------------------- 3. coupling: MMM == J^T F
@pytest.mark.parametrize("n_trials", [10])
def test_mmm_equals_penalty(n_trials):
    cuffs = default_cuffs(PH, PE)
    for _ in range(n_trials):
        qh, dqh = rand_state()
        qe = qh + RNG.normal(0, 0.03, 5); dqe = dqh + RNG.normal(0, 0.3, 5)
        uh = np.r_[0, RNG.normal(0, 2, 4)]; ue = np.r_[0, RNG.normal(0, 2, 4)]
        oe = RNG.normal(0, 0.005, 2)
        # penalty
        Qh, Qe, _, _ = coupling_forces(qh, dqh, qe, dqe, PH, PE, cuffs, (0, 0), oe)
        from bipoexo.model import joint_friction
        Mh, Ch, Gh = dynamics_terms(qh, dqh, PH); Me, Ce, Ge = dynamics_terms(qe, dqe, PE)
        a_h = np.linalg.solve(Mh, uh - joint_friction(dqh, PH) - Ch - Gh + Qh)
        a_e = np.linalg.solve(Me, ue - joint_friction(dqe, PE) - Ce - Ge + Qe)
        # MMM with redundant massless coordinates and S = null(A)
        b_h, b_e, Sn, A = mmm_accelerations(qh, dqh, qe, dqe, uh, ue, PH, PE, cuffs, (0, 0), oe)
        assert Sn.shape[1] == 10                     # 10 independent DOF, as expected
        assert np.allclose(a_h, b_h, atol=1e-8) and np.allclose(a_e, b_e, atol=1e-8)


def test_distance_coordinate_is_singular_when_cuff_closes():
    """User's constraint III (d^2 = |dp|^2) loses rank when d -> 0 (MATLAB 'rank 44')."""
    q, _ = rand_state()
    cuffs = default_cuffs(PH, PH)
    r, n = distance_constraint_rank(q, q, PH, PH, cuffs)          # perfectly aligned: d = 0
    assert r == 0 < n
    r2, n2 = distance_constraint_rank(q, q + 0.02, PH, PH, cuffs)
    assert r2 == n2


# --------------------------------------------------------------- 4. energy bookkeeping
def _passive_rhs(ph, pe, cuffs, oe):
    def f(t, x):
        qh, dqh, qe, dqe = x[:5], x[5:10], x[10:15], x[15:20]
        Qh, Qe, _, _ = coupling_forces(qh, dqh, qe, dqe, ph, pe, cuffs, (0, 0), oe)
        Mh, Ch, Gh = dynamics_terms(qh, dqh, ph); Me, Ce, Ge = dynamics_terms(qe, dqe, pe)
        return np.r_[dqh, np.linalg.solve(Mh, -Ch - Gh + Qh), dqe, np.linalg.solve(Me, -Ce - Ge + Qe)]
    return f


@pytest.mark.parametrize("aniso", [False, True])
def test_energy_conserved_without_damping(aniso):
    ph = Params(cphi=0.0); pe = exo_params_default(); pe.cphi = 0.0
    cuffs = default_cuffs(ph, pe, b=0.0, foot_b=0.0)
    if aniso:
        for c in cuffs:
            c.k_ax *= 3.0                     # stiffer along the segment than across it
    q0 = np.array([1.3, 0.7, 5.95, 3.55, -0.7]); oe = np.array([0.003, 0.0])
    x0 = np.r_[q0, np.zeros(5), q0 + 0.02, np.zeros(5)]
    sol = solve_ivp(_passive_rhs(ph, pe, cuffs, oe), (0, 0.2), x0, method="DOP853",
                    rtol=1e-10, atol=1e-12)
    E = [total_energy(x, ph, pe, cuffs, (0, 0), oe) for x in sol.y.T]
    assert np.ptp(E) < 1e-6 * max(1.0, abs(E[0]))


def test_damping_dissipates_exactly():
    """dE/dt = -P_cuffs (joint friction off): integrate W = int P dt as an extra state."""
    ph = Params(cphi=0.0); pe = exo_params_default(); pe.cphi = 0.0
    cuffs = default_cuffs(ph, pe)
    q0 = np.array([1.3, 0.7, 5.95, 3.55, -0.7]); oe = np.zeros(2)
    f0 = _passive_rhs(ph, pe, cuffs, oe)
    def f(t, x):
        P = coupling_forces(x[:5], x[5:10], x[10:15], x[15:20], ph, pe, cuffs)[3]
        return np.r_[f0(t, x[:20]), P]
    x0 = np.r_[q0, np.zeros(5), q0 + 0.02, np.zeros(5), 0.0]
    sol = solve_ivp(f, (0, 0.2), x0, method="DOP853", rtol=1e-10, atol=1e-12)
    E = np.array([total_energy(x[:20], ph, pe, cuffs, (0, 0), oe) for x in sol.y.T])
    assert np.all(np.diff(E) <= 1e-9)
    assert np.allclose(E[0] - E, sol.y[20], atol=1e-7 * abs(E[0]))


# --------------------------------------------------------------- 5. rigid limit
def test_stiff_coupling_converges_to_rigid_sum():
    """K -> inf (critically damped cuffs, aligned attachment points): the coupled motion
    converges to the rigid human+exo system  (Mh+Me) qdd = F_h + F_e."""
    q0, dq0 = rand_state(0.1); dq0 = 0.3 * dq0
    u = np.r_[0, 1.0, -0.5, 0.3, 0.2]
    fr = lambda dq, p: p.cphi * np.r_[0, dq[1:]]

    def rigid(t, x):
        q, dq = x[:5], x[5:]
        Mh, Ch, Gh = dynamics_terms(q, dq, PH); Me, Ce, Ge = dynamics_terms(q, dq, PE)
        return np.r_[dq, np.linalg.solve(Mh + Me, u - Ch - Gh - Ce - Ge - fr(dq, PH) - fr(dq, PE))]
    Tend = 0.05
    xr = solve_ivp(rigid, (0, Tend), np.r_[q0, dq0], method="DOP853", rtol=1e-10, atol=1e-12).y[:5, -1]
    errs = []
    for k in [1e4, 1e5, 1e6]:
        b = 2 * np.sqrt(k * 0.3)
        cuffs = default_cuffs(PH, PE, k=k, b=b, foot_k=k, foot_b=b)

        def f(t, x):
            qh, dqh, qe, dqe = x[:5], x[5:10], x[10:15], x[15:20]
            Qh, Qe, _, _ = coupling_forces(qh, dqh, qe, dqe, PH, PE, cuffs)
            Mh, Ch, Gh = dynamics_terms(qh, dqh, PH); Me, Ce, Ge = dynamics_terms(qe, dqe, PE)
            return np.r_[dqh, np.linalg.solve(Mh, u - Ch - Gh - fr(dqh, PH) + Qh),
                         dqe, np.linalg.solve(Me, -Ce - Ge - fr(dqe, PE) + Qe)]
        sol = solve_ivp(f, (0, Tend), np.r_[q0, dq0, q0, dq0], method="Radau", rtol=1e-8, atol=1e-10)
        errs.append(np.abs(sol.y[:5, -1] - xr).max())
    print("rigid-limit errors [rad]:", errs)
    assert errs[2] < errs[1] < errs[0]
    assert errs[2] < 2e-3 and errs[0] / errs[2] > 5         # converges as K grows


# --------------------------------------------------------------- 6. Yan et al. 2023 check
def _tau_rh_matlab(a, beta, bs, bt, ks, kt, lht, lrt, rs, rt, shs, sht, srs, srt,
                   thp_hh, thp_hk, ths_hh, ths_hk, thp_rh, thp_rk, ths_rh, ths_rk):
    """Literal port of the MATLAB-generated tau_rh.m (Yan et al. 2023 model)."""
    c, s = np.cos, np.sin
    t2, t3 = c(beta), s(beta); t4, t5 = c(ths_hh), c(ths_rh); t6, t7 = s(ths_hh), s(ths_rh)
    t8 = thp_hh + thp_hk; t9 = ths_hh + ths_hk; t10 = thp_rh + thp_rk; t11 = ths_rh + ths_rk
    t12 = a * t2; t13 = a * t3; t14 = lht * t4; t15 = lrt * t5; t16 = sht * t4; t17 = srt * t5
    t18 = c(t9); t19 = c(t11); t20 = lht * t6; t21 = lrt * t7; t22 = sht * t6; t23 = srt * t7
    t24 = s(t9); t25 = s(t11); t26 = t14 * thp_hh; t27 = t15 * thp_rh; t28 = t16 * thp_hh
    t29 = t17 * thp_rh; t30 = t20 * thp_hh; t31 = t21 * thp_rh; t32 = t22 * thp_hh
    t33 = t23 * thp_rh; t34 = shs * t18; t35 = srs * t19; t36 = shs * t24; t37 = srs * t25
    t39 = -t16; t41 = -t23; t46 = -t34; t47 = -t37
    t48 = t8 * t34; t49 = t10 * t35; t50 = t8 * t36; t53 = t10 * t47
    t56 = t13 + t17 + t39; t57 = t12 + t22 + t41; t54 = t28 - t29; t55 = t32 - t33
    t60 = kt * t56; t61 = kt * t57; t62 = t13 + t15 + t35 - t14 + t46; t63 = t12 + t20 + t36 - t21 + t47
    t58 = bt * t54; t59 = bt * t55; t64 = ks * t62; t65 = ks * t63
    t66 = t26 - t27 + t48 - t49; t67 = t30 - t31 + t50 + t53
    t68 = t58 + t61; t69 = t59 + t60; t70 = bs * t67; t71 = bs * t66; t72 = t65 + t71; t73 = t64 + t70
    tau_r = np.array([rs * t72 * (t15 + t35) + rs * t73 * (t21 + t37) + rt * t17 * t68 + rt * t23 * t69,
                      rs * t35 * t72 + rs * t37 * t73])
    tau_h = np.array([-rs * t72 * (t14 + t34) - rs * t73 * (t20 + t36) - rt * t22 * t69 + rt * t39 * t68,
                      -rs * t36 * t73 + rs * t46 * t72])
    return tau_r, tau_h


def test_yan2023_is_a_special_case_of_JtF():
    """With the hip fixed, generic J^T F on a 2-link leg reproduces tau_rh.m exactly
    -> the MATLAB function is fine; its use in Interaction_Torque_Calc is not
    (relative BIPO angles fed as absolute, hip not fixed, q1 component discarded)."""
    pr = dict(a=0.01, beta=0.4, bs=3.0, bt=2.0, ks=800.0, kt=600.0, lht=0.15, lrt=0.15,
              rs=1.0, rt=1.0, shs=0.06, sht=0.08, srs=0.05, srt=0.09)
    for _ in range(10):
        th = RNG.normal(0, 0.5, 4); thp = RNG.normal(0, 2, 4)
        tr, th_ = _tau_rh_matlab(**pr, thp_hh=thp[0], thp_hk=thp[1], ths_hh=th[0], ths_hk=th[1],
                                 thp_rh=thp[2], thp_rk=thp[3], ths_rh=th[2], ths_rk=th[3])

        def leg(thh, thk, l, s_t, s_s, off):
            u = lambda a: np.array([np.sin(a), -np.cos(a)]); du = lambda a: np.array([np.cos(a), np.sin(a)])
            Pt = off + s_t * u(thh); Ps = off + l * u(thh) + s_s * u(thh + thk)
            Jt = np.c_[s_t * du(thh), np.zeros(2)]
            Js = np.c_[l * du(thh) + s_s * du(thh + thk), s_s * du(thh + thk)]
            return Pt, Ps, Jt, Js
        off = pr["a"] * np.array([np.cos(pr["beta"]), np.sin(pr["beta"])])
        Pht, Phs, Jht, Jhs = leg(th[0], th[1], pr["lht"], pr["sht"], pr["shs"], off)
        Prt, Prs, Jrt, Jrs = leg(th[2], th[3], pr["lrt"], pr["srt"], pr["srs"], 0 * off)
        Ft = -pr["rt"] * (pr["kt"] * (Pht - Prt) + pr["bt"] * (Jht @ thp[:2] - Jrt @ thp[2:]))
        Fs = -pr["rs"] * (pr["ks"] * (Phs - Prs) + pr["bs"] * (Jhs @ thp[:2] - Jrs @ thp[2:]))
        assert np.allclose(th_, Jht.T @ Ft + Jhs.T @ Fs, atol=1e-10)
        assert np.allclose(tr, -(Jrt.T @ Ft + Jrs.T @ Fs), atol=1e-10)


def test_interaction_force_loads_the_unactuated_q1():
    """A cuff force on the swing thigh produces a non-zero generalized force on q1 (and
    q2, q3): it must enter as Q_ext, not through U (whose first entry is forced to 0)."""
    q, dq = rand_state()
    cuffs = [Cuff(3, 0.1, 0.1, 5e3, 5e3, 0, 0)]
    qe = q.copy(); qe[3] += 0.05
    Qh, Qe, _, _ = coupling_forces(q, dq, qe, dq, PH, PE, cuffs)
    assert abs(Qh[0]) > 1e-3 and abs(Qh[1]) > 1e-3


# --------------------------------------------------------------- 7. closed loop smoke test
def test_coupled_walk_runs():
    from bipoexo.scenarios import reference_controller, initial_state
    vc_h = reference_controller(PH, comp_coupling=True)    # human compensates the exo
    w = Walker(PH, vc_h, PE, zero_torque, default_cuffs(PH, PE))
    x0, oh, oe = initial_state(with_exo=True)
    logs = w.walk(x0, 3, oh, oe)
    assert all(lg.ended_by == "touchdown" for lg in logs)
    gap = np.linalg.norm(logs[-1].impact["exo_foot_gap"])
    assert gap < 0.01                                         # shoe cuff keeps feet together
