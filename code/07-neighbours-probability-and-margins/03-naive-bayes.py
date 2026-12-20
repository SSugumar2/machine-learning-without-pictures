# Checks every number in 07-neighbours-probability-and-margins/03-naive-bayes.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


SPAM = ["win money now", "win win prize", "money prize now"]
HAM = ["meeting now", "lunch money", "meeting lunch now"]
VOCAB = ["win", "money", "now", "prize", "meeting", "lunch"]
NEW = "win money meeting"


def counts(docs):
    c = {w: 0 for w in VOCAB}
    for d in docs:
        for w in d.split():
            c[w] += 1
    return c


def multinomial(docs, message, alpha=1):
    c = counts(docs)
    total = sum(c.values())
    p = 0.5
    for w in message.split():
        p *= (c[w] + alpha) / (total + alpha * len(VOCAB))
    return p


def bernoulli(docs, message, alpha=1):
    words = set(message.split())
    p = 0.5
    for w in VOCAB:
        has = sum(w in d.split() for d in docs)
        q = (has + alpha) / (len(docs) + 2 * alpha)
        p *= q if w in words else 1 - q
    return p


def gaussian(x, values):
    m = sum(values) / len(values)
    var = sum((v - m) ** 2 for v in values) / len(values)
    return math.exp(-(x - m) ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var)


check("word counts spam", list(counts(SPAM).values()),[3, 2, 2, 2, 0, 0])
check("word counts ham", list(counts(HAM).values()),[0, 1, 2, 0, 2, 2])
s, h = multinomial(SPAM, NEW), multinomial(HAM, NEW)
check("smoothed word chances, spam then ham", [r(4 / 15), r(3 / 15), r(1 / 15), r(1 / 13), r(2 / 13), r(3 / 13)],[0.267, 0.2, 0.067, 0.077, 0.154, 0.231])
check("multinomial scores", [r(s, 6), r(h, 6)],[0.001778, 0.001365])
check("posterior spam", r(s / (s + h)),0.566)
check("without smoothing", [multinomial(SPAM, NEW, 0), multinomial(HAM, NEW, 0)],[0, 0])
check("in logs", [r(math.log(s)), r(math.log(h))],[-6.332, -6.596])
check("200 chances of 0.01: product, then sum of logs", [0.01 ** 200, r(200 * math.log(0.01), 2)],[0, -921.03])
bs, bh = bernoulli(SPAM, NEW), bernoulli(HAM, NEW)
check("bernoulli scores and posterior", [r(bs, 6), r(bh, 6), r(bs / (bs + bh))],[0.004608, 0.003072, 0.6])
# complement: each class is judged by how badly the OTHER class explains the message
cs = -sum(math.log((counts(HAM)[w] + 1) / (sum(counts(HAM).values()) + 6)) for w in NEW.split())
ch = -sum(math.log((counts(SPAM)[w] + 1) / (sum(counts(SPAM).values()) + 6)) for w in NEW.split())
check("complement scores, spam then ham", [r(cs), r(ch)],[5.903, 5.639])
LEN_SPAM, LEN_HAM = [20, 30, 40], [50, 60, 70]
gs, gh = gaussian(42, LEN_SPAM), gaussian(42, LEN_HAM)
check("gaussian: means, variances", [r(sum(LEN_SPAM) / 3), r(sum((v - 30) ** 2 for v in LEN_SPAM) / 3), r(sum(LEN_HAM) / 3)],[30, 66.667, 60])
check("gaussian heights at 42", [r(gs, 4), r(gh, 4)],[0.0166, 0.0043])
check("gaussian posterior spam", r(gs / (gs + gh)),0.794)
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
cv = CountVectorizer(vocabulary=VOCAB)
X = cv.transform(SPAM + HAM)
y = [1, 1, 1, 0, 0, 0]
x = cv.transform([NEW])
check("same as scikit-learn", [r(MultinomialNB(alpha=1).fit(X, y).predict_proba(x)[0][1]), r(BernoulliNB(alpha=1).fit(X, y).predict_proba(x)[0][1]),
      r(GaussianNB(var_smoothing=0).fit([[v] for v in LEN_SPAM + LEN_HAM], y).predict_proba([[42]])[0][1])], [0.566, 0.6, 0.794])
check("complement nb picks", int(ComplementNB(alpha=1).fit(X, y).predict(x)[0]),1)
check("check yourself", [r((0 + 1) / (10 + 5), 3), 0.003 / (0.003 + 0.001)],[0.067, 0.75])

finish()
