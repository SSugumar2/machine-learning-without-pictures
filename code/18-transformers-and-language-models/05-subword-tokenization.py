# Checks every number in 18-transformers-and-language-models/05-subword-tokenization.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


VOCAB = {"un", "##aff", "##able", "play", "##ing", "##ed", "a", "##b", "##l", "##e", "f", "##f", "u", "##n"}


def wordpiece(word):
    out, start = [], 0
    while start < len(word):
        end = len(word)
        piece = None
        while end > start:
            cand = word[start:end] if start == 0 else "##" + word[start:end]
            if cand in VOCAB:
                piece = cand
                break
            end -= 1
        if piece is None:
            return ["[UNK]"]
        out.append(piece)
        start = end
    return out


check("unaffable", wordpiece("unaffable"),['un', '##aff', '##able'])
check("playing", wordpiece("playing"),['play', '##ing'])
check("played", wordpiece("played"),['play', '##ed'])
check("xyz is unknown", wordpiece("xyz"),'[UNK]')
check("sentencepiece marks spaces with _: 'I like tea'", ["_" + w for w in "I like tea".split()],['_I', '_like', '_tea'])
# unigram model: choose the split with the highest product of piece chances
P = {"_play": 0.05, "ing": 0.04, "_pl": 0.01, "ay": 0.02, "_playing": 0.001}
splits = {"_play ing": P["_play"] * P["ing"], "_pl ay ing": P["_pl"] * P["ay"] * P["ing"], "_playing": P["_playing"]}
check("unigram scores of three splits", [r(v, 7) for v in splits.values()],[0.002, 8e-06, 0.001])
check("best split", max(splits, key=splits.get),'_play ing')
check("check yourself", wordpiece("unable"),['un', '##able'])

finish()
