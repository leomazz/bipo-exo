"""Simple controllers for testing. q1 (point foot) is never actuated: u[0] = 0."""
from __future__ import annotations
import numpy as np
from scipy.interpolate import CubicSpline
from .model import Params, dynamics_terms, joint_friction

H = np.hstack([np.zeros((4, 1)), np.eye(4)])     # actuated joints q2..q5
B = H.T                                           # u = B tau


def zero_torque(t, q, dq, Qc, p):
    return np.zeros(5)


class JointReference:
    """Time-parameterised reference for the actuated joints, built from one sampled step."""
    def __init__(self, t, qa, T=None):
        t = np.asarray(t) - t[0]
        self.T = T or t[-1]
        self.sp = CubicSpline(t * self.T / t[-1], qa, axis=0)

    def __call__(self, t):
        tc = min(max(t, 0.0), self.T)
        qd = self.sp(tc); dqd = self.sp(tc, 1); ddqd = self.sp(tc, 2)
        if t > self.T:                       # hold final posture
            dqd = np.zeros_like(dqd); ddqd = np.zeros_like(ddqd)
        return qd, dqd, ddqd


class PFL:
    """Partial feedback linearisation of q2..q5 (computed torque with the model's own
    M, C, G). `comp_coupling` = the controller measures and cancels the interaction
    generalized force (ideal 'aware' human); otherwise it is a disturbance.
    `share` scales the produced torque (e.g. exo assistance fraction)."""
    def __init__(self, ref: JointReference, model: Params, kp=400.0, kd=40.0,
                 comp_coupling=False, tau_max=None, share=1.0):
        self.ref, self.model = ref, model
        self.kp, self.kd = kp, kd
        self.comp, self.tau_max, self.share = comp_coupling, tau_max, share

    def __call__(self, t, q, dq, Qc, p):
        M, C, G = dynamics_terms(q, dq, self.model)
        h = C + G + joint_friction(dq, self.model) - (Qc if self.comp else 0.0)
        qd, dqd, ddqd = self.ref(t)
        y = H @ q - qd; dy = H @ dq - dqd
        v = ddqd - self.kp * y - self.kd * dy
        Minv = np.linalg.inv(M)
        tau = np.linalg.solve(H @ Minv @ B, v + H @ Minv @ h)
        tau = self.share * tau
        if self.tau_max is not None:
            tau = np.clip(tau, -self.tau_max, self.tau_max)
        return B @ tau


class JointPD:
    """Exo low-level PD + gravity compensation tracking the same joint reference."""
    def __init__(self, ref: JointReference, model: Params, kp=50.0, kd=2.0, grav=True):
        self.ref, self.model, self.kp, self.kd, self.grav = ref, model, kp, kd, grav

    def __call__(self, t, q, dq, Qc, p):
        qd, dqd, _ = self.ref(t)
        tau = -self.kp * (H @ q - qd) - self.kd * (H @ dq - dqd)
        if self.grav:
            _, _, G = dynamics_terms(q, dq, self.model)
            tau = tau + H @ G
        return B @ tau


class VirtualConstraints:
    """HZD-style controller (Westervelt et al. 2007): y = q_a - h_d(s),
    s = (th_plus - q1)/(th_plus - th_minus), enforced by partial feedback linearisation.
    Time-invariant -> the step ends geometrically, robust to the impact map."""
    def __init__(self, s_knots, qa_knots, model: Params, kp=400.0, kd=40.0,
                 comp_coupling=False, share=1.0, tau_max=None, th_plus=None, th_minus=None):
        self.s_knots, self.qa_base, self.lean = np.asarray(s_knots), np.array(qa_knots), 0.0
        self.sp = CubicSpline(s_knots, qa_knots, axis=0, bc_type="natural")
        self.th_plus, self.th_minus = th_plus, th_minus
        self.model, self.kp, self.kd = model, kp, kd
        self.comp, self.share, self.tau_max = comp_coupling, share, tau_max

    @classmethod
    def from_samples(cls, q_samples, model, n_knots=12, torso_lean=0.0, **kw):
        """Fit h_d(s) to a sampled step (rows = configurations, q1 monotonic).
        torso_lean [rad] > 0 leans the torso backwards (slower gait); q4 is shifted by
        the opposite amount so the swing thigh absolute angle (and impact invariance of
        the positions) is unchanged."""
        th = q_samples[:, 0]
        thp, thm = th[0], th[-1]
        s = (thp - th) / (thp - thm)
        o = np.argsort(s); s, qa = s[o], q_samples[o, 1:]
        knots = np.linspace(0, 1, n_knots)
        qk = np.array([np.interp(knots, s, qa[:, j]) for j in range(4)]).T
        obj = cls(knots, qk, model, th_plus=thp, th_minus=thm, **kw)
        obj.set_lean(torso_lean)
        return obj

    def set_lean(self, lean):
        """Torso pitch offset [rad] (>0 = backwards, slower). q4 compensates so that the
        swing-thigh absolute angle and the impact invariance of positions are kept."""
        qk = self.qa_base.copy(); qk[:, 1] += lean; qk[:, 2] -= lean
        self.lean = lean
        self.sp = CubicSpline(self.s_knots, qk, axis=0, bc_type="natural")

    def phase(self, q):
        return (self.th_plus - q[0]) / (self.th_plus - self.th_minus)

    def __call__(self, t, q, dq, Qc, p):
        M, C, G = dynamics_terms(q, dq, self.model)
        h = C + G + joint_friction(dq, self.model) - (Qc if self.comp else 0.0)
        s = self.phase(q); ds_dq1 = -1.0 / (self.th_plus - self.th_minus)
        hd, hd1, hd2 = self.sp(s), self.sp(s, 1), self.sp(s, 2)
        Hc = H.copy(); Hc[:, 0] -= hd1 * ds_dq1
        y = H @ q - hd
        dy = Hc @ dq
        v = -self.kp * y - self.kd * dy
        Minv = np.linalg.inv(M)
        A = Hc @ Minv @ B
        tau = np.linalg.solve(A, v + Hc @ Minv @ h + hd2 * (ds_dq1 * dq[0]) ** 2)
        tau = self.share * tau
        if self.tau_max is not None:
            tau = np.clip(tau, -self.tau_max, self.tau_max)
        return B @ tau
