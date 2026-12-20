# Checks every number in 00-foundations/06-powers-e-and-logarithms.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import math

r = lambda v, n=3: round(v, n)
check("power rules", [2 ** 3 * 2 ** 2, 2 ** 5 / 2 ** 2, (2 ** 3) ** 2], [32, 8, 64])
check("zero, negative, half", [2 ** 0, 2 ** -3, 9 ** 0.5], [1, 0.125, 3])
check("towards e", [r((1 + 1 / n) ** n) for n in (1, 2, 10, 100, 1000)], [2, 2.25, 2.594, 2.705, 2.717])
check("e", r(math.e, 5), 2.71828)
check("e to the x", [r(math.exp(x), 2) for x in (-2, -1, 0, 1, 2, 3)], [0.14, 0.37, 1, 2.72, 7.39, 20.09])
check("logs", [math.log2(8), math.log10(1000), math.log(1)], [3, 3, 0])
check("natural log points", [r(math.log(x), 2) for x in (0.1, 0.5, 1, 2, 10)], [-2.3, -0.69, 0, 0.69, 2.3])
check("log rules, base 2", [math.log2(32), math.log2(4) + math.log2(8), math.log2(32 / 4), math.log2(8 ** 2)], [5, 5, 3, 6])
check("change of base", r(math.log(8) / math.log(2)), 3)
p = [0.9, 0.8, 0.5]
check("product of chances", r(math.prod(p)), 0.36)
check("logs of chances", [r(math.log(v)) for v in p] + [r(sum(math.log(v) for v in p))], [-0.105, -0.223, -0.693, -1.022])
check("back again", r(math.exp(sum(math.log(v) for v in p))), 0.36)
check("underflow: 0.01 multiplied 200 times", 0.01 ** 200, 0)
check("the log of it is fine", r(200 * math.log(0.01), 2), -921.03)
check("minus log p", [r(-math.log(v)) + 0.0 for v in (1, 0.9, 0.5, 0.1, 0.01)], [0, 0.105, 0.693, 2.303, 4.605])
check("check yourself", [3 ** 2 * 3 ** 2, math.log2(16), math.log2(16 * 2)], [81, 4, 5])

finish()
