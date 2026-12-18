"""The modular-methodology forward dynamics (bipoexo.mmm_dynamics) must reproduce the
reduced force-element equations used before, with closed-form and numerical complements."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1]))
from bipoexo.model import Params, dynamics_terms, joint_friction
from bipoexo.coupling import Cuff, coupling_forces, default_cuffs
from bipoexo.exo import exo_params_default
from bipoexo.mmm_dynamics import mmm_forward, assemble

RNG = np.random.default_rng(7)
PH, PE = Params(), exo_params_default(cphi=0.0)


def _state():
    q = np.array([1.2, 0.75, 5.9, 3.55, -0.75]) + RNG.normal(0, 0.3, 5)
    return q, RNG.normal(0, 2, 5)


def _cuffs(aniso=False, offset=False):
    cs = default_cuffs(PH, PE)
    for c in cs:
        if aniso: c.k_ax = 2 * c.k_n
        if offset and "thigh" in c.name: c.n_e = c.n_h - 0.01; c.s_e = c.s_h - 0.01
    return cs


def _force_element(qh, dqh, qe, dqe, uh, ue, cuffs, oe):
    Qh, Qe, _, _ = coupling_forces(qh, dqh, qe, dqe, PH, PE, cuffs, (0, 0), oe)
    Mh, Ch, Gh = dynamics_terms(qh, dqh, PH); Me, Ce, Ge = dynamics_terms(qe, dqe, PE)
    return (np.linalg.solve(Mh, uh - joint_friction(dqh, PH) - Ch - Gh + Qh),
            np.linalg.solve(Me, ue - joint_friction(dqe, PE) - Ce - Ge + Qe))


def test_complement_is_orthogonal_and_full_rank():
    qh, dqh = _state(); qe, dqe = qh + 0.02, dqh + 0.1
    S = assemble(qh, dqh, qe, dqe, np.zeros(5), np.zeros(5), PH, PE, _cuffs())
    assert np.abs(S["A"] @ S["C_closed"]).max() < 1e-12
    assert np.linalg.matrix_rank(S["C_closed"]) == 10


def test_mmm_forward_equals_force_element():
    for aniso, offset in [(False, False), (False, True), (True, False)]:
        cuffs = _cuffs(aniso, offset)
        for _ in range(20):
            qh, dqh = _state()
            qe = qh + RNG.normal(0, 0.03, 5); dqe = dqh + RNG.normal(0, 0.3, 5)
            uh = np.r_[0, RNG.normal(0, 2, 4)]; ue = np.r_[0, RNG.normal(0, 2, 4)]
            oe = RNG.normal(0, 0.005, 2)
            ah, ae = _force_element(qh, dqh, qe, dqe, uh, ue, cuffs, oe)
            for comp in ("closed", "numeric"):
                bh, be, S = mmm_forward(qh, dqh, qe, dqe, uh, ue, PH, PE, cuffs, (0, 0), oe, comp)
                assert S["constraint_residual"] < 1e-9
                assert np.allclose(ah, bh, atol=1e-9) and np.allclose(ae, be, atol=1e-9)
