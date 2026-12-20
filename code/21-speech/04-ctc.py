# Checks every number in 21-speech/04-ctc.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import itertools
import numpy as np
SYM = ["-", "c", "a", "t"]                 # - is the blank
P = np.array([[0.1, 0.7, 0.1, 0.1],
              [0.5, 0.3, 0.1, 0.1],
              [0.1, 0.1, 0.7, 0.1],
              [0.2, 0.1, 0.1, 0.6]])       # 4 frames, chances of each symbol


def collapse(path):
    out, prev = [], None
    for s in path:
        if s != prev and s != "-":
            out.append(s)
        prev = s
    return "".join(out)


greedy = [SYM[i] for i in P.argmax(1)]
check("greedy: best symbol in each frame", greedy,['c', '-', 'a', 't'])
check("greedy, collapsed", collapse(greedy),'cat')
check("collapsing examples", [collapse(list("cc-aat")), collapse(list("-ca-at")), collapse(list("aa-a"))],['cat', 'caat', 'aa'])
paths = [p for p in itertools.product(range(4), repeat=4) if collapse([SYM[i] for i in p]) == "cat"]
check("number of 4-frame paths that collapse to cat", len(paths),7)
check("those paths", ["".join(SYM[i] for i in p) for p in paths],['-cat', 'c-at', 'ccat', 'ca-t', 'caat', 'cat-', 'catt'])
prob = sum(math.prod(P[t, i] for t, i in enumerate(p)) for p in paths)
check("chance of cat: sum over paths", r(prob, 5),0.287)


def forward(P, label):
    ext = ["-"]
    for ch in label:
        ext += [ch, "-"]
    idx = [SYM.index(s) for s in ext]
    S, T = len(ext), len(P)
    a = np.zeros((T, S))
    a[0, 0], a[0, 1] = P[0, idx[0]], P[0, idx[1]]
    for t in range(1, T):
        for s in range(S):
            v = a[t - 1, s] + (a[t - 1, s - 1] if s >= 1 else 0)
            if s >= 2 and ext[s] != "-" and ext[s] != ext[s - 2]:
                v += a[t - 1, s - 2]
            a[t, s] = v * P[t, idx[s]]
    return a[T - 1, S - 1] + a[T - 1, S - 2], a


fp, a = forward(P, "cat")
check("same by the forward table", r(fp, 5),0.287)
check("CTC loss: minus ln of it", r(-math.log(fp), 4),1.2483)
check("chance of the greedy path alone", r(float(P[0, 1] * P[1, 0] * P[2, 2] * P[3, 3]), 4),0.147)
check("check yourself", [collapse(list("hhe-ll-lo")), collapse(list("-a-a-"))],['hello', 'aa'])

finish()
