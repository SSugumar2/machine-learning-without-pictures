# Checks every number in 00-foundations/17-probability-distributions.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import math
from scipy import stats

r = lambda v, n=3: round(float(v), n)
check("bernoulli", [0.3, 0.3 * 0.7], [0.3, 0.21])
binom = [math.comb(4, k) * 0.5 ** 4 for k in range(5)]
check("binomial", [[math.comb(4, k) for k in range(5)], binom], [1, 4, 6, 4, 1, 0.0625, 0.25, 0.375, 0.25, 0.0625])
check("binomial mean and variance", [4 * 0.5, 4 * 0.5 * 0.5], [2, 1])
check("binomial with 0.3", [r(math.comb(4, 2) * 0.3 ** 2 * 0.7 ** 2)], [0.265])
po = lambda k, m: math.exp(-m) * m ** k / math.factorial(k)
check("poisson", [r(po(k, 2)) for k in range(6)], [0.135, 0.271, 0.271, 0.18, 0.09, 0.036])
check("poisson from binomial", [r(0.8 ** 10), r(0.98 ** 100), r(0.998 ** 1000)], [0.107, 0.133, 0.135])
check("uniform", [3 / 10, 10 / 2, r(100 / 12, 2)], [0.3, 5, 8.33])
pdf = lambda x, m, s: math.exp(-((x - m) / s) ** 2 / 2) / (s * math.sqrt(2 * math.pi))
check("normal heights", [r(pdf(x, 165, 10), 4) for x in (145, 155, 165, 175, 185)], [0.0054, 0.0242, 0.0399, 0.0242, 0.0054])
check("inside 1, 2, 3 spreads", [r(stats.norm.cdf(k) - stats.norm.cdf(-k)) for k in (1, 2, 3)], [0.683, 0.954, 0.997])
check("shorter than 175", [(175 - 165) / 10, r(stats.norm.cdf(1), 2)], [1, 0.84])
check("exponential", [r(1 - math.exp(-t / 5), 2) for t in (5, 10, 15)], [0.63, 0.86, 0.95])
check("t tails", [r(2 * stats.norm.sf(2)), r(2 * stats.t.sf(2, 3)), r(2 * stats.t.sf(2, 30))], [0.046, 0.139, 0.055])
check("chi-square", [stats.chi2.mean(3), r(stats.chi2.sf(7.815, 3), 2)], [3, 0.05])
check("f", r(stats.f.sf(1, 5, 5), 2), 0.5)
check("check yourself", [math.comb(3, 2) * 0.5 ** 3, (180 - 165) / 10], [0.375, 1.5])
check("steps shown", [r(0.3 ** 2 * 0.7 ** 2, 4), r(6 * 0.0441), [165 - 10, 165 + 10, 165 - 20, 165 + 20, 165 - 30, 165 + 30]], [0.0441, 0.265, 155, 175, 145, 185, 135, 195])

finish()
