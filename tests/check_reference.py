#!/usr/bin/env python3
import csv
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def area(x0, x1, y0, y1):
    lo, hi = max(y0, -2.0), min(y1, 1.0)
    if lo >= hi:
        return 0.0
    cuts = {lo, hi}
    for x in (x0, x1):
        for value in (2-x, 2+x, x-2, -2-x, 0):
            if lo < value < hi:
                cuts.add(value)
    cuts = sorted(cuts)

    def width(y):
        return max(0.0, min(x1, 2-abs(y)) - max(x0, abs(y)-2))

    return sum((b-a)*(width(a)+width(b))/2 for a, b in zip(cuts, cuts[1:]))


def check(m, n):
    hx, hy = 5/m, 5/n
    epsilon = max(hx, hy)**2
    count = (m-1)*(n-1)
    matrix = np.zeros((count, count))
    rhs = np.zeros(count)
    total_area = 0.0
    for j in range(1, n):
        for i in range(1, m):
            x, y = -2.5+i*hx, -2.5+j*hy
            k = (j-1)*(m-1)+i-1
            cell_area = area(x-hx/2, x+hx/2, y-hy/2, y+hy/2)
            total_area += cell_area
            theta = cell_area/(hx*hy)
            q = (1-theta)/epsilon**2
            matrix[k, k] = 2/hx**2+2/hy**2+q
            rhs[k] = theta+q*math.sin(x+y)
            for di, dj, scale in ((-1,0,hx**-2),(1,0,hx**-2),(0,-1,hy**-2),(0,1,hy**-2)):
                ni, nj = i+di, j+dj
                if ni in (0,m) or nj in (0,n):
                    rhs[k] += scale*math.sin(-5+ni*hx+nj*hy)
                else:
                    matrix[k, (nj-1)*(m-1)+ni-1] = -scale
    assert abs(total_area-7) < 1e-12
    expected = np.linalg.solve(matrix, rhs)
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder)/"solution.csv"
        run = subprocess.run([str(ROOT/"build/poisson_seq"), "--m", str(m), "--n", str(n),
                              "--delta", "1e-12", "--output", str(output)],
                             universal_newlines=True, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, check=True, timeout=30)
        with output.open() as stream:
            actual = np.array([float(row["w"]) for row in csv.DictReader(stream)
                               if 0 < int(row["i"]) < m and 0 < int(row["j"]) < n])
        error = float(np.max(np.abs(actual-expected)))
        residual = float(np.linalg.norm(matrix.dot(actual)-rhs)/np.linalg.norm(rhs))
        assert error < 1e-10, (m,n,error)
        assert residual < 1e-11, (m,n,residual)
        print("{}x{}: max error {:.3e}, residual {:.3e}".format(m,n,error,residual))


for grid in ((12,15),(20,20),(17,23)):
    check(*grid)
