# Checks every number in 04-measuring-a-model/07-text-and-speech-metrics.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


from collections import Counter


def perplexity(chances):
    return math.exp(-sum(math.log(p) for p in chances) / len(chances))


def ngrams(words, n):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def clipped_precision(candidate, reference, n):
    c, ref = Counter(ngrams(candidate, n)), Counter(ngrams(reference, n))
    return sum(min(k, ref[g]) for g, k in c.items()) / max(1, sum(c.values()))


def bleu(candidate, reference, max_n=2):
    precisions = [clipped_precision(candidate, reference, n) for n in range(1, max_n + 1)]
    mean = math.exp(sum(math.log(p) for p in precisions) / max_n)
    short = len(candidate) < len(reference)
    penalty = math.exp(1 - len(reference) / len(candidate)) if short else 1.0
    return penalty * mean


def lcs(a, b):
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            table[i + 1][j + 1] = table[i][j] + 1 if a[i] == b[j] else max(table[i][j + 1], table[i + 1][j])
    return table[-1][-1]


def word_error_rate(heard, said):
    d = list(range(len(said) + 1))
    for i, h in enumerate(heard, 1):
        prev, d[0] = d[0], i
        for j, s in enumerate(said, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (h != s))
    return d[-1] / len(said)


check("perplexity", [r(perplexity([0.25] * 4), 2), r(perplexity([0.5, 0.25, 0.1, 0.5]), 2)],[4, 3.56])
check("perplexity of a fair choice among 1000", r(perplexity([0.001] * 3), 1),1000)
REF = "the cat sat on the mat".split()
CAN = "the cat on the mat".split()
check("unigram, bigram precision", [r(clipped_precision(CAN, REF, 1), 3), r(clipped_precision(CAN, REF, 2), 3)],[1, 0.75])
check("brevity penalty and bleu-2", [r(math.exp(1 - 6 / 5), 3), r(bleu(CAN, REF), 3)],[0.819, 0.709])
check("the the the", r(clipped_precision("the the the".split(), REF, 1), 3),0.667)
check("rouge-1 recall", r(sum(min(k, Counter(CAN)[w]) for w, k in Counter(REF).items()) / len(REF), 3),0.833)
check("rouge-l: lcs, recall, precision", [lcs(CAN, REF), r(5 / 6, 3), 5 / 5],[5, 0.833, 1])
SAID = "please call me at six".split()
HEARD = "please fall me at six thirty".split()
check("word error rate", r(word_error_rate(HEARD, SAID), 2),0.4)
check("check yourself", [r(perplexity([0.5, 0.5]), 1), r(word_error_rate("a b".split(), "a b c d".split()), 2)],[2, 0.5])

finish()
