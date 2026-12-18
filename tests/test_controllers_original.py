"""Port of the original FL controller (T3) against tests/data/FL_Results.mat."""
import sys
from pathlib import Path
import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).parents[1]))
from bipoexo.model import Params
from bipoexo.controllers_original import high_level, calc_u, walk

D = sio.loadmat(Path(__file__).parent / "data" / "FL_Results.mat")
PH = Params()


def _first_step():
    T = D["T"].ravel()
    cut = np.where(np.diff(T) == 0)[0][0] + 1
    return T[:cut], D["Qt"][:cut], D["dQt"][:cut]


def test_fl_port_reproduces_Ut_on_simulink_states():
    """calcU.m + Bezier high level evaluated on the recorded states give the recorded Ut."""
    T, Q, dQ = _first_step()
    Td, U = D["Tdisc"].ravel(), D["Ut"]
    q0, dq0 = Q[0], dQ[0]
    for k in range(0, 100, 7):
        i = np.where(np.isclose(T, Td[k]))[0][0]
        Yd, dYd, ddYd, _ = high_level(Q[i], dQ[i], Td[k], q0, dq0, PH)
        u, Y = calc_u(Q[i], dQ[i], Yd, dYd, ddYd, PH)
        assert np.allclose(u, U[k], atol=1e-9)
        assert np.allclose(Yd, D["Ydes"][k], atol=1e-12) and np.allclose(Y, D["Yout"][k], atol=1e-12)


def test_closed_loop_with_motors_matches_first_step():
    """FL_Results.mat was generated with the PI + DC motor block: closed loop reproduces it."""
    T, Q, _ = _first_step()
    st = walk(PH, np.r_[Q[0], np.zeros(5)], 1, actuators=True)[0]
    assert st.ended_by == "touchdown" and abs(st.t[-1] - D["ti"].ravel()[0]) < 1e-3
    qi = np.array([np.interp(np.clip(T, 0, st.t[-1]), st.t, st.x[:, j]) for j in range(5)]).T
    assert np.sqrt(np.mean((qi - Q) ** 2)) < 1e-3
