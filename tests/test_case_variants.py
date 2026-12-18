"""Case variants of studies/T1_gait_opt/gait.py used by T6-T8 (no simulation)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "studies" / "T1_gait_opt"))
import gait as G
from bipoexo.model import Params
from bipoexo.exo import exo_params_default
from bipoexo.coupling import default_cuffs


def test_defaults_unchanged():
    ph, pe, cuffs = G.models("B")
    ref = default_cuffs(Params(), exo_params_default())
    assert np.allclose(pe.m, exo_params_default().m)
    assert [c.name for c in cuffs] == [c.name for c in ref]
    assert G.models("A")[1] is None and G.models("R_mu0.24")[1] is None
    assert np.allclose(G.models("B_mu0.24")[1].m, exo_params_default().m)


def test_combined_params():
    ph = Params()
    pc = G.combined_params(ph, G.exo_scaled(1e-12))
    assert np.allclose(pc.m, ph.m) and np.allclose(pc.c, ph.c) and np.allclose(pc.I, ph.I)
    pe = G.exo_scaled(0.36)
    pc = G.combined_params(ph, pe)
    assert np.allclose(pc.m, ph.m + pe.m)
    # first and second mass moments about each link base are conserved
    assert np.allclose(pc.m * pc.com_s(), ph.m * ph.com_s() + pe.m * pe.com_s())
    J = lambda p: p.I + p.m * p.com_s() ** 2
    assert np.allclose(J(pc), J(ph) + J(pe))
    assert pc.cphi == ph.cphi + pe.cphi


def test_cuff_variants():
    ph, pe, cuffs = G.models("B_k1000_b50_p2_dn5_ds10")
    legs = [c for c in cuffs if c.name.endswith((" a", " b"))]
    assert len(legs) == 8 and all(c.k_ax == 500 and c.b_ax == 25 for c in legs)
    thigh = [c for c in cuffs if "thigh" in c.name]
    assert all(np.isclose(c.n_h - c.n_e, 0.005) and np.isclose(c.s_h - c.s_e, 0.010) for c in thigh)
    shank = [c for c in cuffs if "shank" in c.name]
    assert all(c.n_h == c.n_e and c.s_h - c.s_e == 0 for c in shank)
    names = {c.name: c for c in cuffs}
    ref = {c.name: c for c in default_cuffs(ph, pe)}
    assert names["pelvis/torso"].k_ax == 1000                 # pelvis follows k (as in T2)
    assert names["swing foot (shoe)"].k_ax == ref["swing foot (shoe)"].k_ax   # shoe stays default
