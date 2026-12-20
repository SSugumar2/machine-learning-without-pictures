# Checks every number in 03-loss-and-cost-functions/09-losses-between-distributions.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def kl(p, q):
    total = 0
    for a, b in zip(p, q):
        if a > 0:
            total += a * math.log(a / b) if b > 0 else math.inf
    return total


def js(p, q):
    middle = [(a + b) / 2 for a, b in zip(p, q)]
    return (kl(p, middle) + kl(q, middle)) / 2


def wasserstein(p, q):
    carried, work = 0, 0
    for a, b in zip(p, q):
        carried += a - b
        work += abs(carried)
    return work


def kl_to_standard_normal(mean, spread):
    return 0.5 * (spread ** 2 + mean ** 2 - 1 - math.log(spread ** 2))


P, Q = [0.1, 0.4, 0.5], [0.3, 0.4, 0.3]
check("kl both ways", [r(kl(P, Q)), r(kl(Q, P))],[0.146, 0.176])
check("kl parts", [r(a * math.log(a / b)) for a, b in zip(P, Q)],[-0.11, 0, 0.255])
check("js", [r(js(P, Q)), r(js(Q, P))],[0.039, 0.039])
check("wasserstein", [r(wasserstein(P, Q)), r(0.1 - 0.3), r(0.5 - 0.7)],[0.4, -0.2, -0.2])
def pile(place):
    return [1.0 if k == place else 0.0 for k in range(6)]
check("piles apart: js", [r(js(pile(0), pile(k))) for k in (5, 3, 1, 0)],[0.693, 0.693, 0.693, 0])
check("piles apart: wasserstein", [wasserstein(pile(0), pile(k)) for k in (5, 3, 1, 0)],[5, 3, 1, 0])
check("piles apart: kl is infinite", [kl(pile(0), pile(k)) == math.inf for k in (5, 3, 1)],[True, True, True])
check("normals", [r(kl_to_standard_normal(m, s)) for m, s in ((0, 1), (1, 1), (2, 1), (0, 0.5), (0, 2))],[0, 0.5, 2, 0.318, 0.807])
check("gradient for the mean", r(nudge(lambda m: kl_to_standard_normal(m, 1), 2)),2)
from scipy import integrate, stats
f = lambda x: stats.norm.pdf(x, 1, 0.5) * (stats.norm.logpdf(x, 1, 0.5) - stats.norm.logpdf(x))
check("formula against integration", [r(integrate.quad(f, -8, 10)[0]), r(kl_to_standard_normal(1, 0.5))],[0.818, 0.818])
check("log 2", r(math.log(2)),0.693)
check("check yourself", [wasserstein([1, 0, 0], [0, 0, 1]), kl_to_standard_normal(3, 1)],[2, 4.5])

finish()
