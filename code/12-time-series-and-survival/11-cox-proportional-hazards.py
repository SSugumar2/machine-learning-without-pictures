# Checks every number in 12-time-series-and-survival/11-cox-proportional-hazards.md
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

ALL = [(t, e, 0) for t, e in BASIC] + [(t, e, 1) for t, e in PREMIUM]


def log_partial(beta):
    total = 0.0
    for t, e, x in ALL:
        if e == 1:
            risk = sum(math.exp(beta * xx) for u, ee, xx in ALL if u >= t)
            total += beta * x - math.log(risk)
    return total


def slope(beta):
    s = 0.0
    for t, e, x in ALL:
        if e == 1:
            rs = [(math.exp(beta * xx), xx) for u, ee, xx in ALL if u >= t]
            s += x - sum(w * xx for w, xx in rs) / sum(w for w, xx in rs)
    return s


def curve(beta):
    c = 0.0
    for t, e, x in ALL:
        if e == 1:
            rs = [(math.exp(beta * xx), xx) for u, ee, xx in ALL if u >= t]
            m = sum(w * xx for w, xx in rs) / sum(w for w, xx in rs)
            c -= sum(w * xx * xx for w, xx in rs) / sum(w for w, xx in rs) - m * m
    return c


check("log partial likelihood at beta 0", r(log_partial(0), 4),-13.408)
check("at beta 0, first cancellation (month 2): chance it is that basic customer", r(1 / 12, 4),0.0833)
b = 0.0
steps = []
for _ in range(6):
    b = b - slope(b) / curve(b)
    steps.append(r(b, 4))
check("newton steps for beta", steps,[-1.4041, -1.3404, -1.341, -1.341, -1.341, -1.341])
check("slope at the end", r(slope(b), 6),0)
check("beta, hazard ratio", [r(b, 3), r(math.exp(b), 3)],[-1.341, 0.262])
check("log partial likelihood at the best beta", r(log_partial(b), 4),-12.1739)
se = math.sqrt(-1 / curve(b))
check("standard error and 95 percent range of the hazard ratio", [r(se, 3), r(math.exp(b - 1.96 * se), 3), r(math.exp(b + 1.96 * se), 3)],[0.887, 0.046, 1.487])
check("slope by nudge at beta 0 matches", [r(nudge(log_partial, 0), 4), r(slope(0), 4)],[-1.8514, -1.8514])
import pandas as pd
from lifelines import CoxPHFitter
df = pd.DataFrame({"t": [t for t, e, x in ALL], "e": [e for t, e, x in ALL], "premium": [x for t, e, x in ALL]})
c = CoxPHFitter().fit(df, "t", "e")
check("same as lifelines: beta, hazard ratio", [r(c.params_["premium"], 3), r(math.exp(c.params_["premium"]), 3)],[-1.341, 0.262])
check("check yourself", [r(math.exp(-0.693), 2), r(math.exp(0.405), 2)],[0.5, 1.5])

finish()
