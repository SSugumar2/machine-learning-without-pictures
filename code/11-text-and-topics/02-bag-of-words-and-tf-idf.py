# Checks every number in 11-text-and-topics/02-bag-of-words-and-tf-idf.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


DOCS = ["the cat sat on the mat", "the dog sat on the log", "cats and dogs"]
VOCAB = sorted({w for d in DOCS for w in d.split()})


def counts(d):
    return [d.split().count(w) for w in VOCAB]


def idf(w, smooth=True):
    df = sum(w in d.split() for d in DOCS)
    n = len(DOCS)
    return math.log((1 + n) / (1 + df)) + 1 if smooth else math.log(n / df)


def tfidf(d):
    v = [c * idf(w) for c, w in zip(counts(d), VOCAB)]
    length = math.sqrt(sum(x * x for x in v))
    return [x / length for x in v]


def cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


check("vocabulary", VOCAB,['and', 'cat', 'cats', 'dog', 'dogs', 'log', 'mat', 'on', 'sat', 'the'])
check("count vector of document 1", counts(DOCS[0]),[0, 1, 0, 0, 0, 0, 1, 1, 1, 2])
check("count vector of document 2", counts(DOCS[1]),[0, 0, 0, 1, 0, 1, 0, 1, 1, 2])
check("idf of the, sat, cat (smooth)", [r(idf("the")), r(idf("sat")), r(idf("cat"))],[1.288, 1.288, 1.693])
check("plain idf of the, sat, cat", [r(idf("the", False)), r(idf("sat", False)), r(idf("cat", False))],[0.405, 0.405, 1.099])
check("count cosine 1-2, 1-3", [r(cos(counts(DOCS[0]), counts(DOCS[1]))), r(cos(counts(DOCS[0]), counts(DOCS[2])))],[0.75, 0])
check("tf-idf cosine 1-2, 1-3", [r(cos(tfidf(DOCS[0]), tfidf(DOCS[1]))), r(cos(tfidf(DOCS[0]), tfidf(DOCS[2])))],[0.634, 0])
check("tf-idf of document 1, nonzero words", [[w, r(x)] for w, x in zip(VOCAB, tfidf(DOCS[0])) if x],['cat', 0.428, 'mat', 0.428, 'on', 0.325, 'sat', 0.325, 'the', 0.65])
check("sublinear tf of counts 1, 2, 10", [1 + math.log(c) for c in (1,)] + [r(1 + math.log(c)) for c in (2, 10)],[1, 1.693, 3.303])
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
t = TfidfVectorizer().fit_transform(DOCS)
check("same as scikit-learn", [r(cosine_similarity(t)[0][1]), r(cosine_similarity(t)[0][2])],[0.634, 0])
bi = CountVectorizer(ngram_range=(1, 2)).fit(DOCS)
check("columns with words and pairs", len(bi.get_feature_names_out()),20)
check("hashing: columns stay fixed at 2^20", 2 ** 20,1048576)
check("check yourself", [r(math.log(4 / 2) + 1), r(math.log(4 / 4) + 1)],[1.693, 1])

finish()
