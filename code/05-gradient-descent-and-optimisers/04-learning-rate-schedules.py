# Checks every number in 05-gradient-descent-and-optimisers/04-learning-rate-schedules.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


START, EPOCHS = 0.1, 100


def step_decay(epoch):
    return START * 0.1 ** (epoch // 30)


def exponential_decay(epoch):
    return START * 0.95 ** epoch


def inverse_decay(epoch):
    return START / (1 + 0.1 * epoch)


def cosine_decay(epoch):
    return 0.5 * START * (1 + math.cos(math.pi * epoch / EPOCHS))


def warm_up(epoch, warm=5):
    if epoch < warm:
        return START * (epoch + 1) / warm
    return START


def triangle(epoch, low=0.01, high=0.1, half=10):
    place = epoch % (2 * half)
    share = place / half if place <= half else 2 - place / half
    return low + (high - low) * share


E5 = (0, 25, 50, 75, 100)
check("step", [r(step_decay(e), 4) for e in (0, 29, 30, 59, 60, 90)],[0.1, 0.1, 0.01, 0.01, 0.001, 0.0001])
check("exponential", [r(exponential_decay(e), 4) for e in E5],[0.1, 0.0277, 0.0077, 0.0021, 0.0006])
check("inverse", [r(inverse_decay(e), 4) for e in E5],[0.1, 0.0286, 0.0167, 0.0118, 0.0091])
check("cosine", [r(cosine_decay(e), 4) for e in E5],[0.1, 0.0854, 0.05, 0.0146, 0])
check("warm-up", [r(warm_up(e), 3) for e in range(7)],[0.02, 0.04, 0.06, 0.08, 0.1, 0.1, 0.1])
check("triangle", [r(triangle(e), 4) for e in (0, 5, 10, 15, 20, 25)],[0.01, 0.055, 0.1, 0.055, 0.01, 0.055])


def plateau(costs, rate=0.1, patience=2, factor=0.5):
    best, waited, rates = float("inf"), 0, []
    for value in costs:
        if value < best:
            best, waited = value, 0
        else:
            waited += 1
        if waited == patience:
            rate, waited = rate * factor, 0
        rates.append(rate)
    return rates


check("plateau", [r(v, 3) for v in plateau([0.9, 0.7, 0.6, 0.61, 0.6, 0.5, 0.52])],[0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05])
X, Y = [1, 2, 3, 4], [3, 3, 7, 7]
def train(rate_of, epochs):
    w, late = 0.0, []
    for e in range(epochs):
        for x, y in zip(X, Y):
            w -= rate_of(e) * 2 * (w * x - y) * x
            late.append(w)
    return [r(min(late[-4:])), r(max(late[-4:]))]
check("constant rate", train(lambda e: 0.02, 100),[1.827, 2.009])
check("falling rate", train(lambda e: 0.02 / (1 + 0.1 * e), 100),[1.925, 1.938])
check("falling rate, longer", train(lambda e: 0.02 / (1 + 0.1 * e), 1000),[1.932, 1.934])
check("check yourself", [r(0.1 * 0.1 ** (65 // 30), 4), r(0.05 * 0.01, 4) * 0 + r(cosine_decay(50), 3)],[0.001, 0.05])

finish()
