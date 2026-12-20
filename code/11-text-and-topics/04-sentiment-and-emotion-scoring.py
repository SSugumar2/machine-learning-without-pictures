# Checks every number in 11-text-and-topics/04-sentiment-and-emotion-scoring.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


LEX = {"good": 2, "great": 3, "bad": -2, "terrible": -3, "slow": -1, "friendly": 2}


def word_list_score(text):
    return sum(LEX.get(w, 0) for w in text.lower().replace(",", "").replace(".", "").split())


check("word list: 'great food, slow service'", word_list_score("great food, slow service"),2)
check("word list: 'the food was not good'", word_list_score("the food was not good"),2)


def normalise(x, alpha=15):
    return x / math.sqrt(x * x + alpha)


check("compound from a raw sum of 1.9, 3.8, -1.9", [r(normalise(v), 4) for v in (1.9, 3.8, -1.9)],[0.4404, 0.7003, -0.4404])
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
v = SentimentIntensityAnalyzer()
check("lexicon values of good, great, bad, horrible", [v.lexicon[w] for w in ("good", "great", "bad", "horrible")],[1.9, 3.1, -2.5, -2.5])
SENTS = ["The food was good.", "The food was very good.", "The food was GOOD.", "The food was good!!!",
         "The food was not good.", "The food was good, but the service was slow."]
check("vader compound scores", [r(v.polarity_scores(s)["compound"], 4) for s in SENTS],[0.4404, 0.4927, 0.5622, 0.5826, -0.3412, 0.2382])
check("by hand: good alone", r(normalise(1.9), 4),0.4404)
check("by hand: very good (good + 0.293)", r(normalise(1.9 + 0.293), 4),0.4927)
check("by hand: not good (good times -0.74)", r(normalise(1.9 * -0.74), 4),-0.3412)
check("by hand: GOOD in capitals (+0.733)", r(normalise(1.9 + 0.733), 4),0.5622)
check("by hand: three exclamation marks (+3 * 0.292)", r(normalise(1.9 + 3 * 0.292), 4),0.5826)
check("is slow in the lexicon; but: before times 0.5, after times 1.5", ["slow" in v.lexicon, r(normalise(1.9 * 0.5), 4)],[False, 0.2382])
# emotions: counting words from emotion lists
EMO = {"joy": {"happy", "glad", "delighted"}, "anger": {"angry", "furious", "annoyed"}, "fear": {"afraid", "scared"}}
text = "i was happy and glad at first but then annoyed and a little scared"
check("emotion word counts: joy, anger, fear", [len([w for w in text.split() if w in EMO[e]]) for e in ("joy", "anger", "fear")],[2, 1, 1])
check("check yourself", [word_list_score("good but slow"), r(normalise(2), 3)],[1, 0.459])

finish()
