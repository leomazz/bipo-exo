"""Ready-made reference gait, controllers and initial states."""
from pathlib import Path
import numpy as np
from .model import Params
from .controllers import VirtualConstraints

_DATA = Path(__file__).parent / "data" / "ref_step.npz"


def _ref():
    return np.load(_DATA)


def reference_controller(model: Params, lean=0.02, kp=400.0, kd=40.0, **kw):
    """Virtual constraints fitted to the steady step recorded in the original Simulink FL
    run (step 8), torso leaned back by `lean` rad -> ~0.30 s / 8.9 cm limit cycle."""
    return VirtualConstraints.from_samples(_ref()["q_step"], model, torso_lean=lean,
                                           kp=kp, kd=kd, **kw)


def initial_state(with_exo=False):
    """Post-impact state on the BIPO-alone limit cycle (lean=0.02). Exo starts aligned."""
    x = _ref()["x_cycle"]
    oh = np.zeros(2); oe = np.zeros(2)
    if with_exo:
        return np.r_[x, x], oh, oe
    return x, oh, oe


def cadence_regulator(T_target, gain=0.1, lean_lim=(-0.05, 0.2)):
    """EXPERIMENTAL -- in tests it oscillates (period vs lean has multi-step lag) and does
    not settle with the exo. Kept as a starting point.
    Step-to-step torso-lean update so every scenario walks at the same step period:
    lean_{k+1} = lean_k + gain (T_target - T_k). Applied to the human controller and,
    if it is a VirtualConstraints, to the exo controller (same reference -> no fighting)."""
    def on_step(logs, w):
        lean = np.clip(w.ctrl_h.lean + gain * (T_target - logs[-1].t[-1]), *lean_lim)
        w.ctrl_h.set_lean(lean)
        if hasattr(w.ctrl_e, "set_lean"):
            w.ctrl_e.set_lean(lean)
    return on_step
