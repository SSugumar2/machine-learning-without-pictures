# Checks every number in 09-clustering-reduction-and-patterns/08-singular-value-decomposition.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
# four viewers rate three films
R = np.array([[5, 5, 1], [4, 5, 1], [1, 1, 5], [2, 1, 4]], float)
U, S, Vt = np.linalg.svd(R, full_matrices=False)
check("singular values", [r(s) for s in S],[10.471, 5.542, 0.797])
check("U times S times V transposed gives R back", [r(v, 6) for v in (U @ np.diag(S) @ Vt).ravel()],[5, 5, 1, 4, 5, 1, 1, 1, 5, 2, 1, 4])
check("columns of U are at right angles and length 1", [r(v, 6) for v in (U.T @ U).ravel()],[1, 0, 0, 0, 1, 0, 0, 0, 1])
check("film directions, rows of V transposed, first two (sign may flip)", [[r(abs(v)) for v in Vt[0]], [r(abs(v)) for v in Vt[1]]],[0.636, 0.661, 0.398, 0.205, 0.353, 0.913])
R1 = S[0] * np.outer(U[:, 0], Vt[0])
R2 = R1 + S[1] * np.outer(U[:, 1], Vt[1])
check("rank 1 copy", [r(v, 2) for v in R1.ravel()],[4.38, 4.55, 2.74, 3.97, 4.13, 2.49, 2.09, 2.17, 1.31, 2.24, 2.33, 1.4])
check("rank 2 copy", [r(v, 2) for v in R2.ravel()],[4.76, 5.21, 1.03, 4.32, 4.72, 0.96, 1.27, 0.76, 4.97, 1.65, 1.31, 4.04])
check("squared error of rank 1 and rank 2 copies", [r(((R - R1) ** 2).sum()), r(((R - R2) ** 2).sum())],[31.35, 0.635])
check("they equal the dropped singular values squared", [r(S[1] ** 2 + S[2] ** 2), r(S[2] ** 2)],[31.35, 0.635])
check("share kept: sum of squares", [r(S[0] ** 2 / (S ** 2).sum()), r((S[0] ** 2 + S[1] ** 2) / (S ** 2).sum())],[0.778, 0.995])
check("numbers stored: full, rank 2 (U 4x2, S 2, V 3x2)", [12, 4 * 2 + 2 + 3 * 2],[12, 16])
check("for 1000 by 500 and rank 20", [1000 * 500, 1000 * 20 + 20 + 500 * 20],[500000, 30020])
C = R - R.mean(0)
_u, s_c, _v = np.linalg.svd(C, full_matrices=False)
cov_vals = np.sort(np.linalg.eigvalsh(np.cov(C.T)))[::-1]
check("PCA link: s^2 / (n - 1) of centred data = eigenvalues of covariance", [[r(v) for v in s_c ** 2 / 3], [r(v) for v in cov_vals]],[12.65, 0.212, 0.055, 12.65, 0.212, 0.055])
check("check yourself", [r(3 ** 2 / (3 ** 2 + 1 ** 2)), 1 ** 2],[0.9, 1])

finish()
