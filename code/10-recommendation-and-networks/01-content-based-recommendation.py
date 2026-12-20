# Checks every number in 10-recommendation-and-networks/01-content-based-recommendation.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


FILMS = {
    "Monsoon Chase": "car chase rain city",
    "Desert Race": "car race desert",
    "Rain Song": "rain song love city",
    "Love in Spring": "love song spring",
}
NAMES = list(FILMS)
WORDS = sorted({w for d in FILMS.values() for w in d.split()})
N = len(FILMS)


def idf(word):
    df = sum(word in d.split() for d in FILMS.values())
    return math.log((1 + N) / (1 + df)) + 1


def vector(text):
    counts = [text.split().count(w) for w in WORDS]
    v = [c * idf(w) for c, w in zip(counts, WORDS)]
    length = math.sqrt(sum(x * x for x in v))
    return [x / length for x in v]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


V = {n: vector(FILMS[n]) for n in NAMES}
check("vocabulary", WORDS,['car', 'chase', 'city', 'desert', 'love', 'race', 'rain', 'song', 'spring'])
check("idf of car, city, desert, love", [r(idf(w)) for w in ("car", "city", "desert", "love")],[1.511, 1.511, 1.916, 1.511])
check("vector of Desert Race (only its words)", [[w, r(x)] for w, x in zip(WORDS, V["Desert Race"]) if x],['car', 0.487, 'desert', 0.618, 'race', 0.618])
check("similarity of Monsoon Chase to the others", [r(cosine(V["Monsoon Chase"], V[n])) for n in NAMES[1:]],[0.227, 0.466, 0])
check("similarity of Rain Song to Love in Spring", r(cosine(V["Rain Song"], V["Love in Spring"])),0.526)
# Neha liked Monsoon Chase and Desert Race: her profile is their average
profile = [(a + b) / 2 for a, b in zip(V["Monsoon Chase"], V["Desert Race"])]
check("neha's scores for the two films she has not seen", [r(cosine(profile, V["Rain Song"])), r(cosine(profile, V["Love in Spring"]))],[0.297, 0])
# a new film nobody has rated
new = vector("rain love song")
check("new film 'rain love song' against each film", [r(cosine(new, V[n])) for n in NAMES],[0.269, 0, 0.866, 0.608])
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
t = TfidfVectorizer().fit_transform(FILMS.values())
check("same as scikit-learn", [r(v) for v in cosine_similarity(t)[0][1:]],[0.227, 0.466, 0])
check("check yourself", [r(math.log((1 + 4) / (1 + 4)) + 1), r(math.log(5 / 2) + 1)],[1, 1.916])

finish()
