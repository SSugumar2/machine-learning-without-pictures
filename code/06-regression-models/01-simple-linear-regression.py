# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
# Simple linear regression, from scratch, with plain Python loops.
# Walkthrough: simple-linear-regression.md
# Run:  python simple_linear_regression.py          (checks only)
#       python simple_linear_regression.py --trace  (prints every number in the walkthrough)

import sys

KM = [1, 2, 3, 4]          # x: distance of each ride
FARE = [40, 70, 70, 90]    # y: what the passenger really paid


def predict(x, m, c):
    return m * x + c


def mse(xs, ys, m, c):
    total = 0
    for x, y in zip(xs, ys):
        error = predict(x, m, c) - y    # positive: the line is too high
        total += error * error
    return total / len(xs)


def gradient(xs, ys, m, c):
    sum_error_x = 0
    sum_error = 0
    for x, y in zip(xs, ys):
        error = predict(x, m, c) - y
        sum_error_x += error * x
        sum_error += error
    n = len(xs)
    return 2 * sum_error_x / n, 2 * sum_error / n    # (slope for m, slope for c)


def fit_gradient_descent(xs, ys, rate=0.05, steps=1000):
    m, c = 0.0, 0.0
    for _ in range(steps):
        grad_m, grad_c = gradient(xs, ys, m, c)
        m = m - rate * grad_m           # move against the slope
        c = c - rate * grad_c
    return m, c


def fit_formula(xs, ys):
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    top = 0
    bottom = 0
    for x, y in zip(xs, ys):
        top += (x - mean_x) * (y - mean_y)
        bottom += (x - mean_x) ** 2
    if bottom == 0:
        raise ValueError("every x is the same, so no slope can be found")
    m = top / bottom
    c = mean_y - m * mean_x
    return m, c


def r_squared(xs, ys, m, c):
    mean_y = sum(ys) / len(ys)
    left_over = sum((y - predict(x, m, c)) ** 2 for x, y in zip(xs, ys))
    total = sum((y - mean_y) ** 2 for y in ys)
    return 1 - left_over / total


# ---------------------------------------------------------------- checks
failures = 0


def check(name, actual, expected, tolerance=1e-6):
    global failures
    if not isinstance(actual, (list, tuple)):
        actual, expected = [actual], [expected]
    good = len(actual) == len(expected) and all(
        abs(a - b) <= tolerance for a, b in zip(actual, expected))
    print(("PASS: " if good else "FAIL: ") + name)
    if not good:
        failures += 1
        print("   got", actual, "expected", expected)


def run_checks():
    check("line 15x + 30 at km 0 to 4", [predict(x, 15, 30) for x in range(5)], [30, 45, 60, 75, 90])
    check("line 20x + 30 at km 0 to 4", [predict(x, 20, 30) for x in range(5)], [30, 50, 70, 90, 110])
    check("line 15x + 40 at km 0 to 4", [predict(x, 15, 40) for x in range(5)], [40, 55, 70, 85, 100])
    check("cost of the best line", mse(KM, FARE, 15, 30), 37.5)
    check("formula gives m 15, c 30", fit_formula(KM, FARE), [15, 30])
    check("gradient descent gives m 15, c 30", fit_gradient_descent(KM, FARE), [15, 30], 1e-3)
    check("gradient is zero at the best line", gradient(KM, FARE, 15, 30), [0, 0])
    # nudge test: the gradient formula against a tiny real change in the cost
    d = 1e-6
    for m, c in [(0, 0), (10, 30), (20, 10)]:
        nudge_m = (mse(KM, FARE, m + d, c) - mse(KM, FARE, m - d, c)) / (2 * d)
        nudge_c = (mse(KM, FARE, m, c + d) - mse(KM, FARE, m, c - d)) / (2 * d)
        check(f"nudge test at m {m}, c {c}", gradient(KM, FARE, m, c), [nudge_m, nudge_c], 1e-3)
    check("r squared", r_squared(KM, FARE, 15, 30), 1 - 150 / 1275)
    # extra cases
    check("points exactly on a line", fit_formula([0, 1, 2], [5, 8, 11]), [3, 5])
    check("a falling line", fit_formula([0, 1, 2], [9, 7, 5]), [-2, 9])
    check("a flat line", fit_formula([1, 2, 3], [4, 4, 4]), [0, 4])
    check("two points only", fit_formula([1, 3], [10, 20]), [5, 5])
    try:
        fit_formula([2, 2, 2], [1, 2, 3])
        check("same x everywhere is refused", 0, 1)
    except ValueError:
        check("same x everywhere is refused", 1, 1)
    try:
        from sklearn.linear_model import LinearRegression
        model = LinearRegression().fit([[x] for x in KM], FARE)
        check("same answer as scikit-learn", [model.coef_[0], model.intercept_], [15, 30])
    except ImportError:
        print("SKIP: scikit-learn is not installed")


def trace():
    print("walks")
    for m, c in [(15, 30), (20, 30), (15, 40), (0, 30), (-5, 30)]:
        print("  m", m, "c", c, [(x, predict(x, m, c)) for x in range(5)])
    print("  x minus 1 and minus 2:", predict(-1, 15, 30), predict(-2, 15, 30))
    print("errors on the best line")
    for x, y in zip(KM, FARE):
        p = predict(x, 15, 30)
        print("  km", x, "paid", y, "line", p, "error", p - y, "squared", (p - y) ** 2)
    print("cost valley, c fixed at 30")
    for m in [5, 10, 15, 20, 25]:
        print("  m", m, "cost", mse(KM, FARE, m, 30), "steps up", mse(KM, FARE, m, 30) / 37.5, "gradient", gradient(KM, FARE, m, 30))
    print("nudge m from 10 to 10.01:", mse(KM, FARE, 10, 30), mse(KM, FARE, 10.01, 30))
    for x, y in zip(KM, FARE):
        e = predict(x, 10, 30) - y
        print("  m 10: km", x, "line", predict(x, 10, 30), "error", e, "error times km", e * x)
    for rate in (0.05, 0.15):
        m = c = 0.0
        print("gradient descent, rate", rate)
        for step in range(1001):
            gm, gc = gradient(KM, FARE, m, c)
            if step <= 5 or step in (10, 50, 100, 200, 300, 500, 1000):
                print(f"  step {step} m {m:.4g} c {c:.4g} cost {mse(KM, FARE, m, c):.6g} grad_m {gm:.4g} grad_c {gc:.4g}")
            if step < 2 and rate == 0.05:
                for x, y in zip(KM, FARE):
                    e = predict(x, m, c) - y
                    print("     km", x, "line", predict(x, m, c), "paid", y, "error", e, "times km", e * x)
            if rate == 0.15 and step == 5:
                break
            m, c = m - rate * gm, c - rate * gc
    mx, my = sum(KM) / 4, sum(FARE) / 4
    print("formula: mean km", mx, "mean fare", my)
    for x, y in zip(KM, FARE):
        print("  ", x - mx, y - my, (x - mx) * (y - my), (x - mx) ** 2, (y - my) ** 2)
    print("r squared", r_squared(KM, FARE, 15, 30), "rmse", 37.5 ** 0.5)
    out = [40, 70, 70, 190]
    print("outlier fit", fit_formula(KM, out), [predict(x, *fit_formula(KM, out)) for x in KM])
    print("ride of 40 km", predict(40, 15, 30))
    q = ([1, 2, 3], [30, 40, 60])
    print("check yourself", [predict(x, 10, 20) for x in range(4)], mse(*q, 10, 20), gradient(*q, 10, 20), [predict(x, 10, 20) - y for x, y in zip(*q)])


if __name__ == "__main__":
    if "--trace" in sys.argv:
        trace()
    else:
        run_checks()
        print("All checks passed." if failures == 0 else f"{failures} failed.")
        sys.exit(failures)
