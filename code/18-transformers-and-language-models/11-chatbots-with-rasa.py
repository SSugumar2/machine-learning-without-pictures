# Checks every number in 18-transformers-and-language-models/11-chatbots-with-rasa.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
EXAMPLES = [("hello", "greet"), ("hi there", "greet"), ("good morning", "greet"),
            ("book a table for two", "book_table"), ("i want a table for four people", "book_table"), ("reserve a table", "book_table"),
            ("bye", "goodbye"), ("see you later", "goodbye"), ("goodbye then", "goodbye")]
vec = TfidfVectorizer().fit([t for t, _ in EXAMPLES])
clf = LogisticRegression(C=10, max_iter=1000).fit(vec.transform([t for t, _ in EXAMPLES]), [i for _, i in EXAMPLES])
msgs = ["hi", "can i book a table for three", "ok bye"]
check("intents of three new messages", list(clf.predict(vec.transform(msgs))),['greet', 'book_table', 'goodbye'])
check("confidence of the booking intent for message 2", r(float(clf.predict_proba(vec.transform([msgs[1]]))[0][list(clf.classes_).index("book_table")]), 2),0.86)
NUM = {"one": 1, "two": 2, "three": 3, "four": 4}


def entities(text):
    out = {}
    for w in text.split():
        if w in NUM:
            out["people"] = NUM[w]
    m = re.search(r"at (\d{1,2})", text)
    if m:
        out["time"] = int(m.group(1))
    return out


check("entities in 'book a table for three at 7'", list(entities("book a table for three at 7").items()),['people', 3, 'time', 7])
RULES = {"greet": "utter_greet", "goodbye": "utter_goodbye"}


def policy(intent, slots):
    if intent in RULES:
        return RULES[intent]
    if intent == "book_table":
        return "ask_time" if "time" not in slots else "confirm_booking"
    return "utter_default"


slots = {}
dialogue = []
for msg in ["hi", "book a table for three", "at 7", "bye"]:
    intent = clf.predict(vec.transform([msg]))[0] if not msg.startswith("at ") else "book_table"
    slots.update(entities(msg))
    dialogue.append([intent, policy(intent, slots)])
check("dialogue: intent and chosen action per turn", dialogue,['greet', 'utter_greet', 'book_table', 'ask_time', 'book_table', 'confirm_booking', 'goodbye', 'utter_goodbye'])
check("slots at the end", list(slots.items()),['people', 3, 'time', 7])
check("check yourself", policy("book_table", {"people": 2}),'ask_time')

finish()
