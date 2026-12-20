# Checks every number in 12-time-series-and-survival/10-kaplan-meier-survival-curve.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


# months until a customer cancelled; event 1 = cancelled, 0 = still subscribed when we last looked
BASIC = [(2, 1), (3, 1), (3, 0), (5, 1), (6, 1), (8, 0)]
PREMIUM = [(4, 1), (6, 0), (7, 1), (9, 0), (10, 1), (12, 0)]



def km(data):
    times = sorted({t for t, e in data if e == 1})
    s, out = 1.0, []
    for t in times:
        at_risk = sum(1 for u, e in data if u >= t)
        died = sum(1 for u, e in data if u == t and e == 1)
        s *= 1 - died / at_risk
        out.append((t, at_risk, died, s))
    return out


check("basic: time, at risk, cancelled, survival", [[t, n, d, r(s, 3)] for t, n, d, s in km(BASIC)],[2, 6, 1, 0.833, 3, 5, 1, 0.667, 5, 3, 1, 0.444, 6, 2, 1, 0.222])
check("premium: time, at risk, cancelled, survival", [[t, n, d, r(s, 3)] for t, n, d, s in km(PREMIUM)],[4, 6, 1, 0.833, 7, 4, 1, 0.625, 10, 2, 1, 0.312])
check("wrong ways at month 3: dropping the censored, counting them as cancelled", [r(1 - 2 / 4, 3), r(1 - 3 / 6, 3)],[0.5, 0.5])


def median(curve):
    return next(t for t, n, d, s in curve if s <= 0.5)


check("median months: basic, premium", [median(km(BASIC)), median(km(PREMIUM))],[5, 10])
# log-rank test
both = [(t, e, 0) for t, e in BASIC] + [(t, e, 1) for t, e in PREMIUM]
O, E_, V = 0.0, 0.0, 0.0
rows = []
for t in sorted({t for t, e, g in both if e == 1}):
    n = sum(1 for u, e, g in both if u >= t)
    n0 = sum(1 for u, e, g in both if u >= t and g == 0)
    d = sum(1 for u, e, g in both if u == t and e == 1)
    d0 = sum(1 for u, e, g in both if u == t and e == 1 and g == 0)
    e0 = d * n0 / n
    O += d0
    E_ += e0
    V += n0 * (n - n0) * d * (n - d) / (n * n * (n - 1)) if n > 1 else 0
    rows.append([t, n, n0, d0, r(e0, 3)])
check("each cancellation time: time, at risk, basic at risk, basic cancelled, basic expected", rows,[2, 12, 6, 1, 0.5, 3, 11, 5, 1, 0.455, 4, 9, 3, 0, 0.333, 5, 8, 3, 1, 0.375, 6, 7, 2, 1, 0.286, 7, 5, 1, 0, 0.2, 10, 2, 0, 0, 0])
check("observed and expected basic cancellations, variance", [O, r(E_, 3), r(V, 3)],[4, 2.149, 1.319])
chi = (O - E_) ** 2 / V
from scipy.stats import chi2
check("log-rank statistic and p-value", [r(chi, 3), r(chi2.sf(chi, 1), 3)],[2.599, 0.107])
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
k = KaplanMeierFitter().fit([t for t, e in BASIC], [e for t, e in BASIC])
check("same as lifelines: basic curve", [r(v, 3) for v in k.survival_function_.iloc[:, 0].values],[1, 0.833, 0.667, 0.444, 0.222, 0.222])
lr = logrank_test([t for t, e in BASIC], [t for t, e in PREMIUM], [e for t, e in BASIC], [e for t, e in PREMIUM])
check("same as lifelines: log-rank", [r(lr.test_statistic, 3), r(lr.p_value, 3)],[2.599, 0.107])
check("check yourself", [r(1 * (1 - 1 / 10) * (1 - 2 / 8), 3)],0.675)

finish()
