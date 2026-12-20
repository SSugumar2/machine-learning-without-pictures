# Checks every number in 00-foundations/14-describing-data-with-numbers.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import itertools
import math

d = [3, 5, 5, 6, 8, 15]
n = len(d)
mean = sum(d) / n
dev = [x - mean for x in d]
var = sum(v * v for v in dev) / n
sd = math.sqrt(var)
r = lambda v, k=3: round(v, k)
def quantile(s, q):
    place = (len(s) - 1) * q
    i = int(place)
    return s[i] + (place - i) * (s[min(i + 1, len(s) - 1)] - s[i])
check("mean, median", [mean, quantile(d, 0.5)], [7, 5.5])
check("without the 15", [sum(d[:-1]) / 5, quantile(d[:-1], 0.5)], [5.4, 5])
check("differences", [dev, sum(dev)], [-4, -2, -2, -1, 1, 8, 0])
check("squares", [[v * v for v in dev], sum(v * v for v in dev)], [16, 4, 4, 1, 1, 64, 90])
check("variance and sd", [var, r(sd, 2), 90 / 5, r(math.sqrt(18), 2)], [15, 3.87, 18, 4.24])
check("range and quartiles", [15 - 3, quantile(d, 0.25), quantile(d, 0.75)], [12, 5, 7.5])
check("iqr and upper limit", [7.5 - 5, 7.5 + 1.5 * 2.5], [2.5, 11.25])
check("z scores", [r((15 - mean) / sd, 2), r((3 - mean) / sd, 2)], [2.07, -1.03])
check("skewness", [sum(v ** 3 for v in dev), r(sum(v ** 3 for v in dev) / n / sd ** 3, 2)], [432, 1.24])
check("kurtosis", [sum(v ** 4 for v in dev), r(sum(v ** 4 for v in dev) / n / sd ** 4, 2)], [4386, 3.25])
check("sum of squares around 6, 7, 8", [sum((x - a) ** 2 for x in d) for a in (6, 7, 8)], [96, 90, 96])
pop = [2, 4, 6]
pairs = list(itertools.product(pop, repeat=2))
def ss(p):
    m = sum(p) / 2
    return sum((x - m) ** 2 for x in p)
check("why n minus 1", [len(pairs), r(8 / 3), r(sum(ss(p) / 2 for p in pairs) / 9), r(sum(ss(p) / 1 for p in pairs) / 9)], [9, 2.667, 1.333, 2.667])
check("check yourself", [sum([1, 3, 5]) / 3, r((4 + 0 + 4) / 3, 2)], [3, 2.67])
check("steps shown", [sum(d), 1.5 * 2.5, [v ** 3 for v in dev], [v ** 4 for v in dev]], [42, 3.75, -64, -8, -8, -1, 1, 512, 256, 16, 16, 1, 1, 4096])

finish()
