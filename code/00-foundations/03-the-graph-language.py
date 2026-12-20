# Checks every number in 00-foundations/03-the-graph-language.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

rides = [12, 9, 15, 9, 18]
check("bar graph total", sum(rides), 63)
waits = [3, 8, 5, 3, 1]
check("histogram total", sum(waits), 20)


def quantile(values, q):
    s = sorted(values)
    place = (len(s) - 1) * q
    low = int(place)
    high = min(low + 1, len(s) - 1)
    return s[low] + (place - low) * (s[high] - s[low])


late = [2, 4, 4, 5, 6, 7, 8, 9, 20]
q1, q2, q3 = (quantile(late, q) for q in (0.25, 0.5, 0.75))
iqr = q3 - q1
check("box: quartiles", [q1, q2, q3, iqr], [4, 6, 8, 4])
check("box: limits", [q1 - 1.5 * iqr, q3 + 1.5 * iqr], [-2, 14])
inside = [v for v in late if q1 - 1.5 * iqr <= v <= q3 + 1.5 * iqr]
check("box: whiskers and outliers", [min(inside), max(inside), [v for v in late if v not in inside]], [2, 9, 20])
f = lambda x, y: x * x + y * y
check("surface grid", [[f(x, y) for x in (-1, 0, 1)] for y in (1, 0, -1)], [[2, 1, 2], [1, 0, 1], [2, 1, 2]])
check("contour rings cross the x axis", [f(1, 0), f(2, 0), f(3, 0)], [1, 4, 9])
check("log scale ratios", [1000 / 100, 100 / 10, 10 / 1], [10, 10, 10])

finish()
