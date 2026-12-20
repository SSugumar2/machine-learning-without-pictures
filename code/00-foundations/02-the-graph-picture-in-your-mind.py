# Checks every number in graph-picture-in-your-mind.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
# Run: python graph_picture_in_your_mind.py

import math
import sys

failures = 0


def check(name, actual, expected):
    global failures
    good = len(actual) == len(expected) and all(abs(a - b) < 1e-9 for a, b in zip(actual, expected))
    print(("PASS: " if good else "FAIL: ") + name)
    if not good:
        failures += 1
        print("   got", actual, "expected", expected)


def place(x, y):
    if x == 0 and y == 0:
        return 0                      # the origin
    if y == 0:
        return 10                     # on the x axis
    if x == 0:
        return 20                     # on the y axis
    if y > 0:
        return 1 if x > 0 else 2      # quadrants 1 and 2
    return 4 if x > 0 else 3          # quadrants 4 and 3


def two(values):
    return [round(v, 2) for v in values]


check("one point in each quadrant", [place(3, 2), place(-3, 2), place(-3, -2), place(3, -2)], [1, 2, 3, 4])
check("points on the axes", [place(4, 0), place(-4, 0), place(0, 5), place(0, -5), place(0, 0)], [10, 10, 20, 20, 0])

rising = [(x, 15 * x + 30) for x in (-3, -2, -1, 0, 1)]
check("rising line, y values", [y for _, y in rising], [-15, 0, 15, 30, 45])
check("rising line, places", [place(*p) for p in rising], [3, 10, 2, 20, 1])

falling = [(x, -5 * x + 30) for x in (-1, 0, 1, 6, 7)]
check("falling line, y values", [y for _, y in falling], [35, 30, 25, 0, -5])
check("falling line, places", [place(*p) for p in falling], [2, 20, 1, 10, 4])

check("valley", [x * x for x in (-2, -1, 0, 1, 2)], [4, 1, 0, 1, 4])
check("bell", two(math.exp(-x * x / 2) / math.sqrt(2 * math.pi) for x in (-2, -1, 0, 1, 2)), [0.05, 0.24, 0.40, 0.24, 0.05])
check("sigmoid", two(1 / (1 + math.exp(-x)) for x in (-4, -2, 0, 2, 4)), [0.02, 0.12, 0.5, 0.88, 0.98])
check("tanh", two(math.tanh(x) for x in (-2, -1, 0, 1, 2)), [-0.96, -0.76, 0, 0.76, 0.96])
check("relu", [max(0, x) for x in (-2, -1, 0, 1, 2)], [0, 0, 0, 1, 2])
check("decay", two(math.exp(-x) for x in (0, 1, 2, 3)), [1, 0.37, 0.14, 0.05])
check("growth", [2 ** x for x in (0, 1, 2, 3, 4)], [1, 2, 4, 8, 16])
check("check yourself, places", [place(-4, 6), place(5, -1), place(0, -3)], [2, 4, 20])
check("check yourself, y = 2x - 4", [2 * x - 4 for x in (0, 1, 2, 3)], [-4, -2, 0, 2])
check("auto fare at 2.5 km", [15 * 2.5 + 30], [67.5])
print("All checks passed." if failures == 0 else f"{failures} failed.")
sys.exit(failures)
