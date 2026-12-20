# Checks every number in 09-clustering-reduction-and-patterns/12-association-rules.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


BASKETS = [{"bread", "milk"}, {"bread", "butter", "milk"}, {"bread", "butter"}, {"milk", "tea"},
           {"bread", "butter", "milk", "tea"}, {"bread", "milk"}]
N = len(BASKETS)


def support(items):
    return sum(items <= b for b in BASKETS) / N


def rule(a, c):
    sa, sc, sac = support(a), support(c), support(a | c)
    conf = sac / sa
    lift = conf / sc
    lev = sac - sa * sc
    conv = (1 - sc) / (1 - conf) if conf < 1 else float("inf")
    return [r(sac), r(conf), r(lift), r(lev), r(conv) if conv != float("inf") else -1]


check("support of bread, milk, butter, tea", [r(support({i})) for i in ("bread", "milk", "butter", "tea")],[0.833, 0.833, 0.5, 0.333])
check("bread -> milk: support, confidence, lift, leverage, conviction", rule({"bread"}, {"milk"}),[0.667, 0.8, 0.96, -0.028, 0.833])
check("butter -> bread (conviction infinite shown as -1)", rule({"butter"}, {"bread"}),[0.5, 1, 1.2, 0.083, -1])
check("tea -> milk (conviction infinite shown as -1)", rule({"tea"}, {"milk"}),[0.333, 1, 1.2, 0.056, -1])
check("milk -> bread", rule({"milk"}, {"bread"}),[0.667, 0.8, 0.96, -0.028, 0.833])
MIN = 0.5
items = sorted({i for b in BASKETS for i in b})
one = [i for i in items if support({i}) >= MIN]
check("apriori level 1 kept", one,['bread', 'butter', 'milk'])
pairs = [(a, b) for i, a in enumerate(one) for b in one[i + 1:]]
check("level 2 supports", [[a, b, r(support({a, b}))] for a, b in pairs],['bread', 'butter', 0.5, 'bread', 'milk', 0.667, 'butter', 'milk', 0.333])
two = [p for p in pairs if support(set(p)) >= MIN]
check("level 2 kept", two,['bread', 'butter', 'bread', 'milk'])
check("bread, butter, milk: support anyway", r(support({"bread", "butter", "milk"})),0.333)
check("item sets to count without pruning, 4 items and 100 items", [2 ** 4 - 1, 2 ** 100 > 10 ** 30],[15, True])
# FP-growth: order items by count, insert each basket as a path
order = sorted(items, key=lambda i: (-sum(i in b for b in BASKETS), i))
check("item order by count", order,['bread', 'milk', 'butter', 'tea'])
tree = {}
for b in BASKETS:
    node = tree
    for i in [i for i in order if i in b]:
        node.setdefault(i, [0, {}])
        node[i][0] += 1
        node = node[i][1]


def paths(node, prefix=""):
    out = []
    for k, (c, kids) in node.items():
        out.append(f"{prefix}{k} {c}")
        out += paths(kids, prefix + k + " > ")
    return out


check("fp tree, every node with its count", paths(tree),['bread 5', 'bread > milk 4', 'bread > milk > butter 2', 'bread > milk > butter > tea 1', 'bread > butter 1', 'milk 1', 'milk > tea 1'])
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth
df = pd.DataFrame([{i: (i in b) for i in items} for b in BASKETS])
fa = apriori(df, min_support=MIN, use_colnames=True)
ff = fpgrowth(df, min_support=MIN, use_colnames=True)
check("mlxtend apriori and fp-growth find the same 5 sets", [len(fa), len(ff), sorted(sorted(s) for s in fa.itemsets) == sorted(sorted(s) for s in ff.itemsets)],[5, 5, True])
check("check yourself", [r(0.3 / 0.5), r(0.6 / 0.4)],[0.6, 1.5])

finish()
