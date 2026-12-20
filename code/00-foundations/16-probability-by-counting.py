# Checks every number in 00-foundations/16-probability-by-counting.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

from fractions import Fraction as F

r = lambda v, n=3: round(float(v), n)
spam, normal, spam_prize, normal_prize = 20, 80, 15, 4
check("simple chances", [spam / 100, (spam_prize + normal_prize) / 100], [0.2, 0.19])
check("the other boxes", [spam - spam_prize, normal - normal_prize, 5 + 76], [5, 76, 81])
check("joint", spam_prize / 100, 0.15)
check("either", (20 + 19 - 15) / 100, 0.24)
check("conditional", [15 / 20, 4 / 80, r(15 / 19)], [0.75, 0.05, 0.789])
check("multiplication rule", [r(0.2 * 0.75), r(0.8 * 0.05), r(0.15 + 0.04)], [0.15, 0.04, 0.19])
check("bayes", r(F(3, 4) * F(1, 5) / F(19, 100)), 0.789)
check("not independent", r(0.2 * 0.19), 0.038)
check("two coins", 0.5 * 0.5, 0.25)
check("no heads in 3, at least one", [0.5 ** 3, 1 - 0.5 ** 3], [0.125, 0.875])
check("die", sum(range(1, 7)) / 6, 3.5)
check("ticket", [0.01 * 500 + 0.99 * 0, 5 - 10], [5, -5])
check("variance of a die", r(sum((k - 3.5) ** 2 for k in range(1, 7)) / 6, 2), 2.92)
check("rare spam", [r(0.75 * 0.02), r(0.05 * 0.98), r(0.015 / (0.015 + 0.049))], [0.015, 0.049, 0.234])
check("check yourself", [r(12 / 18, 2), 12 / 40], [0.67, 0.3])
check("steps shown", r(0.015 + 0.049), 0.064)

finish()
