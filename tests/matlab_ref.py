"""Load the symbolic matrices exported from MATLAB (Vars/Matrixes/*.txt) as numeric functions."""
import re
from pathlib import Path
import numpy as np
import sympy as sp

DATA = Path(__file__).parent / "data"
_SYMS = {n: sp.Symbol(n) for n in
         [f"{b}{i}" for b in ("q", "dq", "m", "I", "l", "c") for i in range(1, 6)] + ["g"]}


def load_matrix(name):
    """Parse 'X(i, j) = expr;' lines into a lambdified function f(q, dq, params) -> array."""
    entries = {}
    for line in (DATA / f"matrix{name}.txt").read_text().splitlines():
        mt = re.match(r"\s*\w+\((\d+),\s*(\d+)\)\s*=\s*(.*);\s*$", line)
        if mt:
            i, j, ex = int(mt[1]) - 1, int(mt[2]) - 1, mt[3].replace("^", "**")
            entries[(i, j)] = sp.sympify(ex, locals=_SYMS)
    ni = max(k[0] for k in entries) + 1
    nj = max(k[1] for k in entries) + 1
    Mat = sp.zeros(ni, nj)
    for (i, j), e in entries.items():
        Mat[i, j] = e
    args = [_SYMS[n] for n in _SYMS]
    f = sp.lambdify(args, Mat, "numpy")

    def call(q, dq, p):
        vals = dict(zip([f"q{i}" for i in range(1, 6)], q))
        vals.update(zip([f"dq{i}" for i in range(1, 6)], dq))
        for key, arr in (("m", p.m), ("I", p.I), ("l", p.l), ("c", p.c)):
            vals.update({f"{key}{i+1}": arr[i] for i in range(5)})
        vals["g"] = p.g
        return np.array(f(*[vals[n] for n in _SYMS]), dtype=float)
    return call
