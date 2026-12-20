# Checks every number in 21-speech/01-sound-as-numbers.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from scipy.signal import resample_poly
SR = 8000
t = np.arange(80) / SR                      # 0.01 seconds
x = 0.5 * np.sin(2 * np.pi * 440 * t)
check("samples in 0.01 seconds at 8000 per second", len(x),80)
check("first five samples", [r(v, 4) for v in x[:5]],[0, 0.1694, 0.3187, 0.4304, 0.4911])
check("samples per wave of 440 Hz", r(SR / 440, 2),18.18)
check("highest pitch that can be stored (Nyquist)", SR / 2,4000)
t1 = np.arange(SR) / SR
alias = np.sin(2 * np.pi * 5000 * t1)
check("a 5000 Hz tone sampled at 8000 looks like (peak of the spectrum)", int(np.argmax(np.abs(np.fft.rfft(alias)))),3000)
check("first samples of 5000 Hz and of 3000 Hz (sign flipped)", [[r(v, 4) for v in alias[1:4]], [r(-v, 4) for v in np.sin(2 * np.pi * 3000 * t1[1:4])]],[-0.7071, 1, -0.7071, -0.7071, 1, -0.7071])
x16 = 0.5 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
x8 = resample_poly(x16, 1, 2)
check("resampling 1 second from 16000 to 8000: length", len(x8),8000)
check("largest difference from a directly made 8000 Hz tone, away from the ends", r(float(np.abs(x8[100:-100] - 0.5 * np.sin(2 * np.pi * 440 * np.arange(8000) / 8000)[100:-100]).max()), 4),0.0005)
rms = float(np.sqrt((x16 ** 2).mean()))
check("loudness: RMS of a sine with height 0.5, and 0.5 / sqrt 2", [r(rms, 4), r(0.5 / math.sqrt(2), 4)],[0.3536, 0.3536])
check("in decibels below full scale", r(20 * math.log10(rms), 2),-9.03)
check("doubling the height adds, in dB", r(20 * math.log10(2), 2),6.02)
check("16-bit sound: levels, and seconds of 16000 Hz mono in 1 MB", [2 ** 16, r(1_000_000 / (16000 * 2), 2)],[65536, 31.25])
check("check yourself", [16000 / 2, r(20 * math.log10(0.1), 1)],[8000, -20])

finish()
