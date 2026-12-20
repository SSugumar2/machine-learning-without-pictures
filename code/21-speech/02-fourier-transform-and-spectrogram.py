# Checks every number in 21-speech/02-fourier-transform-and-spectrogram.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from scipy.signal import stft
N = 16
n = np.arange(N)
x = np.sin(2 * np.pi * 3 * n / N) + 0.5 * np.sin(2 * np.pi * 5 * n / N)


def dft(x):
    N = len(x)
    return [sum(x[m] * complex(math.cos(2 * math.pi * k * m / N), -math.sin(2 * math.pi * k * m / N)) for m in range(N)) for k in range(N)]


X = dft(x)
mags = [r(abs(v), 4) for v in X[:N // 2 + 1]]
check("sizes for bins 0 to 8", mags,[0, 0, 0, 8, 0, 4, 0, 0, 0])
check("same from numpy's FFT", [r(abs(v), 4) for v in np.fft.rfft(x)],[0, 0, 0, 8, 0, 4, 0, 0, 0])
check("heights recovered: size * 2 / N at bins 3 and 5", [r(abs(X[3]) * 2 / N, 4), r(abs(X[5]) * 2 / N, 4)],[1, 0.5])
check("bin 3 by hand: sum of x times cos, and of x times -sin", [r(sum(x[m] * math.cos(2 * math.pi * 3 * m / N) for m in range(N)), 4), r(sum(-x[m] * math.sin(2 * math.pi * 3 * m / N) for m in range(N)), 4)],[0, -8])
SR = 8000
t = np.arange(SR) / SR
sig = np.where(t < 0.5, np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 880 * t))
check("frame of 256 samples: width of one bin in Hz", SR / 256,31.25)
f, tt, Z = stft(sig, fs=SR, window="hann", nperseg=256, noverlap=128)
check("spectrogram shape: pitch rows, time columns", list(Z.shape),[129, 64])
check("frame step in seconds", 128 / SR,0.016)
peak = [float(f[int(np.argmax(np.abs(Z[:, j])))]) for j in (5, 25, 40, 55)]
check("loudest pitch at times 0.08, 0.4, 0.64, 0.88 seconds", peak,[437.5, 437.5, 875, 875])
check("those times", [float(tt[j]) for j in (5, 25, 40, 55)],[0.08, 0.4, 0.64, 0.88])
hann = np.hanning(5)
check("a Hann window of 5", hann.tolist(),[0, 0.5, 1, 0.5, 0])
check("check yourself", [r(16000 / 512, 2), 4 * 16 / 2],[31.25, 32])

finish()
