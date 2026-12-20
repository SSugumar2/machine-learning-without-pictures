# Checks every number in 00-foundations/11-matrices.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

T = lambda A: [list(row) for row in zip(*A)]

def mul(A, B):
    return [[sum(a * b for a, b in zip(row, col)) for col in zip(*B)] for row in A]

det = lambda M: M[0][0] * M[1][1] - M[0][1] * M[1][0]
check("fares", mul([[1, 1], [2, 1], [3, 1], [4, 1]], [[15], [30]]), [45, 60, 75, 90])
A, B = [[1, 2], [3, 4]], [[5, 6], [7, 8]]
check("A times B", mul(A, B), [[19, 22], [43, 50]])
check("B times A", mul(B, A), [[23, 34], [31, 46]])
check("add", [[1 + 5, 2 + 6], [3 + 7, 4 + 8]], [6, 8, 10, 12])
check("transpose", T([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]])
I = [[1, 0], [0, 1]]
check("identity", mul(A, I), A)
M = [[2, 1], [1, 1]]
inv = [[1, -1], [-1, 2]]
check("inverse", [mul(M, inv), det(M)], [1, 0, 0, 1, 1])
check("solve", [mul(inv, [[5], [3]]), 2 * 2 + 1, 2 + 1], [2, 1, 5, 3])
check("inverse formula on A", [det(A), [[4 / -2, -2 / -2], [-3 / -2, 1 / -2]]], [-2, -2, 1, 1.5, -0.5])
check("that inverse works", mul(A, [[-2, 1], [1.5, -0.5]]), I)
check("no inverse", det([[1, 2], [2, 4]]), 0)
check("area", det([[3, 0], [0, 2]]), 6)
check("check yourself", mul([[2, 0], [1, 3]], [[1], [2]]), [2, 7])

finish()
