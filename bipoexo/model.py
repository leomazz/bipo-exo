"""BIPO (Rabbit-like 5-link planar biped) dynamics -- numeric, no symbolic step.

Conventions copied from the Simulink model (FeedbackLin.slx, block 'Rabbit'):
  q1        absolute angle of stance shank (link 1), measured from +x at the foot
  q2        stance knee (relative)        -> th2 = q1+q2            (stance thigh)
  q3        stance hip  (relative)        -> th3 = q1+q2+q3         (torso)
  q4        swing hip   (rel. to torso)   -> th4 = q1+q2+q3+q4      (swing thigh)
  q5        swing knee  (relative)        -> th5 = q1+...+q5        (swing shank)
Joints: O (stance foot) -> A (stance knee) -> B (hip) -> C (swing knee) -> swing foot.
Centres of mass (exactly as in calcFreact.m / calcLieDerivatives.m):
  P1 = O + (l1-c1) e(th1)   P2 = A + (l2-c2) e(th2)   P3 = B + c3 e(th3)
  P4 = B + c4 e(th4)        P5 = C + c5 e(th5)
Equation of motion (same as the Simulink 'model' block):
  M(q) ddq + C(q,dq) + G(q) = U - Cphi*[0,dq2..dq5] + Qext
M, C, G are built by the projected Newton-Euler / Kane form
  M = sum m_i Jc_i^T Jc_i + I_i S_i^T S_i ,  C = sum m_i Jc_i^T (dJc_i dq),  G = sum m_i g Jc_i^T ey
which is exactly the MMM projection (S^T M S) for an open chain.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

# selection matrix: absolute angle th_k = S[k] @ q
S = np.array([[1, 0, 0, 0, 0],
              [1, 1, 0, 0, 0],
              [1, 1, 1, 0, 0],
              [1, 1, 1, 1, 0],
              [1, 1, 1, 1, 1]], dtype=float)

# kinematic chain from the stance foot to the base of each link: list of (link whose
# direction is used, length key). Base of link1=O, link2=A, link3=B, link4=B, link5=C.
_BASE_CHAIN = {0: [], 1: [(0, 0)], 2: [(0, 0), (1, 1)], 3: [(0, 0), (1, 1)],
               4: [(0, 0), (1, 1), (3, 3)]}


@dataclass
class Params:
    """Link parameters (index 0..4 = links 1..5). Defaults = BIPO (main_runTests.m)."""
    m: np.ndarray = field(default_factory=lambda: np.array([0.254, 0.78, 3.861, 0.78, 0.254]))
    I: np.ndarray = field(default_factory=lambda: np.array([4.3362e-4, 8.7409e-4, 1.4148e-2, 8.7409e-4, 4.3362e-4]))
    l: np.ndarray = field(default_factory=lambda: np.array([0.15, 0.15, 0.2095, 0.15, 0.15]))
    c: np.ndarray = field(default_factory=lambda: np.array([0.059982, 0.065276, 0.071259, 0.065276, 0.059982]))
    g: float = 9.81
    cphi: float = 1.0          # viscous joint friction on q2..q5 (Simulink Cphi)

    def com_s(self) -> np.ndarray:
        """Distance of each COM from the link *base* (see module docstring)."""
        l, c = self.l, self.c
        return np.array([l[0] - c[0], l[1] - c[1], c[2], c[3], c[4]])

    def scaled(self, k_mass=1.0) -> "Params":
        return Params(self.m * k_mass, self.I * k_mass, self.l.copy(), self.c.copy(), self.g, self.cphi)


def _e(th):
    return np.array([np.cos(th), np.sin(th)])


def _de(th):
    return np.array([-np.sin(th), np.cos(th)])


def chain(link: int, s: float, n: float, p: Params):
    """Terms (link_k, length, phase) whose sum of length*e(th_k+phase) gives a point
    on `link` (0-based) at axial distance s from the link base and normal offset n."""
    terms = [(k, p.l[li], 0.0) for k, li in _BASE_CHAIN[link]]
    terms.append((link, s, 0.0))
    if n != 0.0:
        terms.append((link, n, np.pi / 2))
    return terms


def point_kin(q, dq, terms, origin=(0.0, 0.0)):
    """Position r, Jacobian J (2x5) and convective acceleration dJ@dq of a point."""
    th = S @ q
    w = S @ dq
    r = np.array(origin, dtype=float)
    J = np.zeros((2, 5))
    a = np.zeros(2)
    for k, L, ph in terms:
        r = r + L * _e(th[k] + ph)
        J += L * np.outer(_de(th[k] + ph), S[k])
        a += -L * _e(th[k] + ph) * w[k] ** 2
    return r, J, a


def joints(q, p: Params, origin=(0.0, 0.0)):
    """O, A, B(hip), torso tip, C(swing knee), swing foot."""
    th = S @ q
    O = np.array(origin, float)
    A = O + p.l[0] * _e(th[0])
    B = A + p.l[1] * _e(th[1])
    T = B + p.l[2] * _e(th[2])
    C = B + p.l[3] * _e(th[3])
    F = C + p.l[4] * _e(th[4])
    return np.array([O, A, B, T, C, F])


def dynamics_terms_ref(q, dq, p: Params):
    """Reference (loop) implementation. Return M (5x5), C (5,), G (5,), Simulink sign convention."""
    M = np.zeros((5, 5))
    C = np.zeros(5)
    G = np.zeros(5)
    s_com = p.com_s()
    for i in range(5):
        _, J, a = point_kin(q, dq, chain(i, s_com[i], 0.0, p))
        M += p.m[i] * J.T @ J + p.I[i] * np.outer(S[i], S[i])
        C += p.m[i] * J.T @ a
        G += p.m[i] * p.g * J[1]
    return M, C, G


def joint_friction(dq, p: Params):
    return p.cphi * np.r_[0.0, dq[1:]]


def energy(q, dq, p: Params, origin=(0.0, 0.0)):
    """Kinetic and potential energy."""
    M, _, _ = dynamics_terms(q, dq, p)
    T = 0.5 * dq @ M @ dq
    s_com = p.com_s()
    V = 0.0
    for i in range(5):
        r, _, _ = point_kin(q, dq, chain(i, s_com[i], 0.0, p), origin)
        V += p.m[i] * p.g * r[1]
    return T, V


def com(q, dq, p: Params):
    s_com = p.com_s()
    r = np.zeros(2); v = np.zeros(2)
    for i in range(5):
        ri, J, _ = point_kin(q, dq, chain(i, s_com[i], 0.0, p))
        r += p.m[i] * ri; v += p.m[i] * J @ dq
    return r / p.m.sum(), v / p.m.sum()


def swing_foot(q, dq, p: Params):
    from .fast import point_kin_link
    return point_kin_link(q, dq, 4, p.l[4], 0.0, p.l)


from .fast import dynamics_terms  # noqa: E402  closed-form, ~8x faster (validated in tests)


# ----------------------------------------------------------------------------- impact
R_RELABEL = np.array([[1, 1, 1, 1, 1],
                      [0, 0, 0, 0, -1],
                      [0, 0, 0, -1, 0],
                      [0, 0, -1, 0, 0],
                      [0, -1, 0, 0, 0]], dtype=float)
P_RELABEL = np.array([-3 * np.pi, 0.0, 3 * np.pi, 3 * np.pi, 0.0])


def extended_terms(q, p: Params):
    """Extended inertia De (7x7) for coordinates [q, x0, y0] (floating stance foot) and
    swing-foot Jacobian E (2x7)."""
    De = np.zeros((7, 7))
    s_com = p.com_s()
    dq0 = np.zeros(5)
    for i in range(5):
        _, J, _ = point_kin(q, dq0, chain(i, s_com[i], 0.0, p))
        Je = np.hstack([J, np.eye(2)])
        Se = np.r_[S[i], 0.0, 0.0]
        De += p.m[i] * Je.T @ Je + p.I[i] * np.outer(Se, Se)
    _, Jf, _ = swing_foot(q, dq0, p)
    E = np.hstack([Jf, np.eye(2)])
    return De, E


def impact_map(q, dq, p: Params, relabel_velocity=True):
    """Rigid plastic impact of the swing foot (Westervelt et al. 2007, ch.3).
    Returns q+, dq+ (relabelled) and the impulsive ground force on the new stance foot."""
    De, E = extended_terms(q, p)
    n = 7
    K = np.block([[De, -E.T], [E, np.zeros((2, 2))]])
    rhs = np.r_[De @ np.r_[dq, 0.0, 0.0], 0.0, 0.0]
    sol = np.linalg.solve(K, rhs)
    dq_post = sol[:5]
    F2 = sol[n:]
    qp = R_RELABEL @ q + P_RELABEL
    dqp = R_RELABEL @ dq_post if relabel_velocity else dq_post
    return qp, dqp, F2
