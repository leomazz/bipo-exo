"""DC motor + gearbox per joint and electrical energy (T5).

Joint side (gear ratio N, motor angle = N q):
  tau_joint = N (Kt i - Bm N dq - Jm N ddq)          -> i = (tau/N + N (Bm dq + Jm ddq)) / Kt
  V = Ra i + La di/dt + Kt N dq
  P_elec = V i ; with regeneration a fraction eta_regen of the negative power is recovered,
  without it negative power is lost (P clipped at 0).
Defaults = original Simulink (main_runTests_w_exo.m): no gearbox (N = 1), Satur = 11.3 N m.
`electrical_energy` is an inverse (post-processing) model: it gives the current/voltage
needed to produce a simulated joint torque. The in-loop PI + motor of the original FL
is in controllers_original.py.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class DCMotor:
    Ra: float = 1.0          # ohm
    La: float = 1e-3         # H
    Kt: float = 0.1          # N m / A (= Ke, V s/rad)
    Bm: float = 1e-4         # N m s/rad (motor side)
    Jm: float = 5e-3         # kg m^2 (motor side)
    N: float = 1.0           # gear ratio
    tau_max: float = 11.3    # joint torque saturation [N m]
    V_max: float = np.inf
    i_max: float = np.inf
    eta_regen: float = 0.0   # 0 = no regeneration


def motor_states(t, tau, dq, m: DCMotor, ddq=None):
    """Current, voltage and electrical power for joint torque tau(t) and velocity dq(t)
    (arrays (n,) or (n, k) for k joints)."""
    t = np.asarray(t); tau = np.asarray(tau, float); dq = np.asarray(dq, float)
    if ddq is None:
        ddq = np.gradient(dq, t, axis=0)
    i = (tau / m.N + m.N * (m.Bm * dq + m.Jm * ddq)) / m.Kt
    di = np.gradient(i, t, axis=0)
    V = m.Ra * i + m.La * di + m.Kt * m.N * dq
    return i, V, V * i


def electrical_energy(t, tau, dq, m: DCMotor = DCMotor(), ddq=None, regen=None):
    """Electrical energy [J] per joint and saturation flags. regen=None uses m.eta_regen."""
    eta = m.eta_regen if regen is None else regen
    i, V, P = motor_states(t, tau, dq, m, ddq)
    Pnet = np.where(P > 0, P, eta * P)
    E = np.trapezoid(Pnet, t, axis=0)
    sat = dict(tau=bool(np.any(np.abs(tau) > m.tau_max + 1e-9)),
               V=bool(np.any(np.abs(V) > m.V_max)), i=bool(np.any(np.abs(i) > m.i_max)))
    return E, dict(E_joule=np.trapezoid(m.Ra * i ** 2, t, axis=0), i_peak=np.abs(i).max(0),
                   V_peak=np.abs(V).max(0), saturated=sat)
