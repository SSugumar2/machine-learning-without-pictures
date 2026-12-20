# Checks every number in 18-transformers-and-language-models/12-vision-transformer.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
IMG = np.arange(16, dtype=float).reshape(4, 4)
patches = [IMG[i:i + 2, j:j + 2].ravel() for i in (0, 2) for j in (0, 2)]
check("4 by 4 image into four 2 by 2 patches, each flattened", [p.tolist() for p in patches],[0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15])
W = np.array([[0.25, 0.0], [0.25, 0.0], [0.25, 1.0], [0.25, -1.0]])
emb = np.array(patches) @ W
check("each patch projected to 2 numbers", emb.ravel().tolist(),[2.5, -1, 4.5, -1, 10.5, -1, 12.5, -1])
cls = np.array([[0.0, 0.0]])
pos = np.array([[0.0, 0.1], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0], [0.4, 0.0]])
seq = np.concatenate([cls, emb]) + pos
check("sequence with [CLS] and positions: length and first two rows", [seq.shape[0]] + seq[:2].ravel().tolist(),[5, 0, 0.1, 2.6, -1])
check("ViT-Base: patches of 16 on 224, numbers per patch", [(224 // 16) ** 2, 16 * 16 * 3],[196, 768])
check("patch projection parameters 768 to 768", 768 * 768 + 768,590592)
check("sequence length with [CLS]", (224 // 16) ** 2 + 1,197)
check("attention scores per head: 197 by 197", 197 * 197,38809)
check("check yourself", [(32 // 4) ** 2, 4 * 4 * 3],[64, 48])

finish()
