# Checks every number in 18-transformers-and-language-models/04-the-full-transformer.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
rng = np.random.default_rng(0)
D, FF = 4, 8
X = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 2.0], [1.0, 1.0, 1.0, 1.0]])


def softmax(m):
    e = np.exp(m - m.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def layer_norm(x, eps=1e-5):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps)


Wq, Wk, Wv, Wo = (rng.normal(0, 0.5, (D, D)) for _ in range(4))
W1, W2 = rng.normal(0, 0.5, (D, FF)), rng.normal(0, 0.5, (FF, D))
A = softmax((X @ Wq) @ (X @ Wk).T / math.sqrt(D))
att = A @ (X @ Wv) @ Wo
h1 = layer_norm(X + att)
ff = np.maximum(h1 @ W1, 0) @ W2
out = layer_norm(h1 + ff)
check("shapes through the block: input, attention, after norm 1, feed-forward hidden, output", [list(X.shape), list(att.shape), list(h1.shape), [3, FF], list(out.shape)],[3, 4, 3, 4, 3, 4, 3, 8, 3, 4])
check("each row after layer norm has mean 0 and spread 1", [r(float(out.mean(1)[0]), 6), r(float(out.std(1)[0]), 3)],[0, 1])
check("output row 1", [r(v, 3) for v in out[0]],[0.402, -0.989, 1.453, -0.866])


def layer_params(d, ff):
    attention = 4 * (d * d + d)
    feed = d * ff + ff + ff * d + d
    norms = 2 * 2 * d
    return attention, feed, norms, attention + feed + norms


check("BERT-base layer (768, 3072): attention, feed-forward, norms, total", list(layer_params(768, 3072)),[2362368, 4722432, 3072, 7087872])
emb = 30522 * 768 + 512 * 768 + 2 * 768 + 2 * 768
pooler = 768 * 768 + 768
check("BERT-base: embeddings, 12 layers, pooler, total", [emb, 12 * layer_params(768, 3072)[3], pooler, emb + 12 * layer_params(768, 3072)[3] + pooler],[23837184, 85054464, 590592, 109482240])
gpt2 = 50257 * 768 + 1024 * 768 + 12 * layer_params(768, 3072)[3] + 2 * 768
check("GPT-2 small total (output layer shares the word table)", gpt2,124439808)
check("check yourself", [4 * 512, 2 * (512 * 2048) + 2048 + 512],[2048, 2099712])

finish()
