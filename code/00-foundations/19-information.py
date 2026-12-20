# Checks every number in 00-foundations/19-information.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import math

lg = math.log2
r = lambda v, n=3: round(v, n)
H = lambda p: -sum(a * lg(a) for a in p if a)
CE = lambda p, q: -sum(a * lg(b) for a, b in zip(p, q) if a)
KL = lambda p, q: sum(a * lg(a / b) for a, b in zip(p, q) if a)
check("surprise", [-lg(v) + 0.0 for v in (1, 0.5, 0.25, 0.125)], [0, 1, 2, 3])
check("surprise of 0.9 and 0.1", [r(-lg(0.9)), r(-lg(0.1))], [0.152, 3.322])
check("entropy", [H([0.5, 0.5]), r(H([0.9, 0.1])), H([0.25] * 4), H([1])], [1, 0.469, 2, 0])
check("parts of it", [r(0.9 * 0.152), r(0.1 * 3.322)], [0.137, 0.332])
w = [0.5, 0.25, 0.25]
check("weather", H(w), 1.5)
p, q = [0.5, 0.5], [0.9, 0.1]
check("cross-entropy", [r(CE(p, q)), r(CE(p, p))], [1.737, 1])
check("kl both ways", [r(KL(p, q)), r(KL(q, p)), KL(p, p)], [0.737, 0.531, 0])
check("cross-entropy is entropy plus kl", r(H(p) + KL(p, q)), 1.737)
m = [0.7, 0.3]
js = (KL(p, m) + KL(q, m)) / 2
check("jensen-shannon", [r(KL(p, m)), r(KL(q, m)), r(js)], [0.126, 0.168, 0.147])
check("one-hot", [r(-math.log(0.7)), r(-math.log(0.2))], [0.357, 1.609])
joint = [[0.4, 0.1], [0.1, 0.4]]
mi = sum(j * lg(j / 0.25) for row in joint for j in row)
check("mutual information", [r(mi), r(H([0.5, 0.5]) + H([0.5, 0.5]) - H([0.4, 0.1, 0.1, 0.4]))], [0.278, 0.278])
check("bits to nats", r(math.log(2)), 0.693)
check("check yourself", [H([0.125] * 8), KL([1, 0], [0.5, 0.5])], [3, 1])

finish()
