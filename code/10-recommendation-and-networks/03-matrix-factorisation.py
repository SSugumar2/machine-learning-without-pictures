# Checks every number in 10-recommendation-and-networks/03-matrix-factorisation.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import random
R = [[5, 4, 1, None], [4, 5, 2, 1], [1, 2, 5, 4], [2, None, 4, 5], [5, 5, None, 2]]
KNOWN = [(u, i, R[u][i]) for u in range(5) for i in range(4) if R[u][i] is not None]
MU = sum(y for u, i, y in KNOWN) / len(KNOWN)
RATE = 0.02


def guess(P, Q, u, i):
    return MU + sum(a * b for a, b in zip(P[u], Q[i]))


def sgd_step(P, Q, u, i, y, lam):
    err = y - guess(P, Q, u, i)
    pu, qi = P[u][:], Q[i][:]
    P[u] = [p + RATE * (err * q - lam * p) for p, q in zip(pu, qi)]
    Q[i] = [q + RATE * (err * p - lam * q) for p, q in zip(pu, qi)]
    return err


def rmse(P, Q):
    return math.sqrt(sum((y - guess(P, Q, u, i)) ** 2 for u, i, y in KNOWN) / len(KNOWN))


def train(k, lam, rounds=3000, report=()):
    rng = random.Random(0)
    P = [[rng.gauss(0, 0.5) for _ in range(k)] for _ in range(5)]
    Q = [[rng.gauss(0, 0.5) for _ in range(k)] for _ in range(4)]
    errs = [rmse(P, Q)]
    for epoch in range(rounds):
        order = KNOWN[:]
        rng.shuffle(order)
        for u, i, y in order:
            sgd_step(P, Q, u, i, y, lam)
        if epoch + 1 in report:
            errs.append(rmse(P, Q))
    return P, Q, errs


check("known ratings and their mean", [len(KNOWN), r(MU)],[17, 3.353])
# one step by hand, one factor, everything starting at 0.5
P, Q = [[0.5] for _ in range(5)], [[0.5] for _ in range(4)]
e = sgd_step(P, Q, 0, 0, 5, 0.02)
check("first step: guess, error", [r(MU + 0.25), r(e)],[3.603, 1.397])
check("first step: asha's factor and film A's factor", [r(P[0][0], 4), r(Q[0][0], 4)],[0.5138, 0.5138])
P, Q, errs = train(1, 0.02, report=(1, 10, 100, 3000))
check("rmse: start, after 1, 10, 100, 3000 rounds", [r(v) for v in errs],[1.633, 1.617, 1.53, 0.532, 0.532])
check("user factors", [r(p[0], 2) for p in P],[1.33, 1.21, -1.23, -0.94, 1.29])
check("film factors", [r(q[0], 2) for q in Q],[1.25, 1.02, -1.3, -1.23])
check("missing: asha D, dev B, esha C", [r(guess(P, Q, 0, 3), 2), r(guess(P, Q, 3, 1), 2), r(guess(P, Q, 4, 2), 2)],[1.72, 2.39, 1.68])
check("asha D by hand: mean + asha's factor times D's factor", r(MU + P[0][0] * Q[3][0], 2),1.72)
P2, Q2, e2 = train(2, 0.0, report=(3000,))
check("two factors, no penalty: rmse and asha D", [r(e2[-1]), r(guess(P2, Q2, 0, 3), 2)],[0.239, 4.98])
P3, Q3, e3 = train(2, 0.1, report=(3000,))
check("two factors, penalty 0.1: rmse and asha D", [r(e3[-1]), r(guess(P3, Q3, 0, 3), 2)],[0.288, 3.26])
check("numbers to learn: 5 users and 4 films, 1 factor", 5 + 4,9)
check("a million users, 100000 films, 50 factors, against the full table", [1_000_000 * 50 + 100_000 * 50, 1_000_000 * 100_000],[55000000, 100000000000])
check("check yourself", [3 + 1 * 2 * -0.5, 3 + 2 * 0.5],[2, 4])

finish()
