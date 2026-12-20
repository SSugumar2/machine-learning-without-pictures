# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
# Shared helpers: check(), nudge tests, and the final report.
import sys

failures = 0


def flat(value):
    """Turn numbers, lists and lists of lists into one flat list of numbers."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [x for item in value for x in flat(item)]
    return [value]


def check(name, actual, expected, tolerance=1e-9):
    global failures
    a, e = flat(actual), flat(expected)
    good = len(a) == len(e) and all(
        x == y if isinstance(y, (str, bool)) else abs(x - y) <= tolerance for x, y in zip(a, e))
    print(("PASS: " if good else "FAIL: ") + name)
    if not good:
        failures += 1
        print("   got     ", a)
        print("   expected", e)


def nudge(f, x, d=1e-5):
    """Slope of f at x, from a tiny change on both sides."""
    return (f(x + d) - f(x - d)) / (2 * d)


def solve(table, right):
    """Solve a set of equations by elimination, one unknown after the other."""
    rows = [list(map(float, row)) + [float(b)] for row, b in zip(table, right)]
    n = len(rows)
    for k in range(n):
        best = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[best] = rows[best], rows[k]
        rows[k] = [v / rows[k][k] for v in rows[k]]
        for i in range(n):
            if i != k:
                rows[i] = [a - rows[i][k] * b for a, b in zip(rows[i], rows[k])]
    return [row[n] for row in rows]


def finish():
    print("All checks passed." if failures == 0 else f"{failures} failed.")
    sys.exit(1 if failures else 0)
