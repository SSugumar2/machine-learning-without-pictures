# Checks every number in 21-speech/03-mel-scale-and-mfcc.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
import librosa
from scipy.fft import dct


def mel(f):
    return 2595 * math.log10(1 + f / 700)


def hz(m):
    return 700 * (10 ** (m / 2595) - 1)


check("mel of 100, 1000, 4000, 8000 Hz", [r(mel(v), 1) for v in (100, 1000, 4000, 8000)],[150.5, 1000, 2146.1, 2840])
check("same from librosa (HTK formula)", [r(float(librosa.hz_to_mel(v, htk=True)), 1) for v in (100, 1000, 4000, 8000)],[150.5, 1000, 2146.1, 2840])
check("mel gap: 100 to 200 Hz, and 4000 to 4100 Hz", [r(mel(200) - mel(100), 1), r(mel(4100) - mel(4000), 1)],[132.7, 23.7])
check("back from 1000 mel", r(hz(1000), 1),1000)
edges = [hz(m) for m in np.linspace(0, mel(4000), 8)]
check("6 triangle filters from 0 to 4000 Hz: edges and centres in Hz", [r(v, 0) for v in edges],[0, 219, 506, 883, 1378, 2028, 2881, 4000])
check("same from librosa", [r(float(v), 0) for v in librosa.mel_frequencies(8, fmin=0, fmax=4000, htk=True)],[0, 219, 506, 883, 1378, 2028, 2881, 4000])
check("filter widths in Hz", [r(edges[i + 2] - edges[i], 0) for i in range(6)],[506, 664, 872, 1145, 1502, 1972])


def tri(fq, i):
    a, c, b = edges[i], edges[i + 1], edges[i + 2]
    return max(0.0, min((fq - a) / (c - a), (b - fq) / (b - c)))


check("filter 1 at 100, 200 and 400 Hz", [r(tri(v, 0), 3) for v in (100, 200, 400)],[0.457, 0.914, 0.369])
energies = np.array([4.0, 9.0, 3.0, 1.0, 0.5, 0.2])
logs = np.log(energies)
check("log energies", [r(v, 4) for v in logs],[1.3863, 2.1972, 1.0986, 0, -0.6931, -1.6094])
c = dct(logs, type=2, norm="ortho")
check("MFCC: DCT of the log energies", [r(v, 4) for v in c],[0.9714, 3.0148, -0.6609, -0.4055, -0.6157, -0.1197])
c0 = sum(logs) / math.sqrt(6)
c1 = math.sqrt(2 / 6) * sum(logs[k] * math.cos(math.pi * 1 * (2 * k + 1) / 12) for k in range(6))
check("first two by hand", [r(c0, 4), r(c1, 4)],[0.9714, 3.0148])
check("typical sizes: 25 ms frame at 16000 Hz, 10 ms step, 13 MFCC plus deltas", [int(0.025 * 16000), int(0.01 * 16000), 13 * 3],[400, 160, 39])
check("delta: (next - previous) / 2 for values 2, 5, 9", (9 - 2) / 2,3.5)
check("check yourself", [r(mel(700), 1), r(hz(mel(2000)), 1)],[781.2, 2000])

finish()
