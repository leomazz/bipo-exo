"""Exoskeleton parameters (placeholder, scaled to BIPO). Replace by the real exo CAD data.

Same kinematic convention as BIPO. The exo 'torso' is the pelvis frame/backpack.
Link COMs at mid-link; inertia of a slender bar m l^2/12 (+ small offset)."""
import numpy as np
from .model import Params


def exo_params_default(mass_ratio_leg=0.4, pelvis_mass=0.6, cphi=0.5):
    h = Params()
    m = np.array([h.m[0], h.m[1], 0.0, h.m[3], h.m[4]]) * mass_ratio_leg
    m[2] = pelvis_mass
    l = h.l.copy()
    c = 0.5 * l
    I = m * l ** 2 / 12.0
    I[2] = pelvis_mass * 0.05 ** 2           # compact pelvis frame
    c[2] = 0.03
    return Params(m=m, I=I, l=l, c=c, g=h.g, cphi=cphi)


def exo_params_from_csv(path, cphi=0.5):
    """Real exo parameters from a table (see data/exo_params_template.csv): one row per
    segment in BIPO order (stance shank, stance thigh, pelvis, swing thigh, swing shank) with
    m [kg], I [kg m^2] about the COM, l [m] and d_com [m] = COM distance from the link BASE
    (foot for the stance shank, knee for the stance thigh, hip for the others)."""
    import csv
    rows = list(csv.DictReader(open(path, newline="")))
    assert len(rows) == 5, "need 5 segments"
    col = lambda k: np.array([float(r[k]) for r in rows])
    m, I, l, d = col("m"), col("I"), col("l"), col("d_com")
    # Params.c convention: links 1, 2 store c = l - d (COM measured from the distal end)
    c = d.copy(); c[0] = l[0] - d[0]; c[1] = l[1] - d[1]
    return Params(m=m, I=I, l=l, c=c, g=9.81, cphi=cphi)
