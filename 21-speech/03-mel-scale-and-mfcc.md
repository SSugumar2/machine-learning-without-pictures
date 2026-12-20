# Mel scale and MFCC

- **Category**: Speech
- **Graphs used**: a curve as points (Hz, mel); triangle filters given by their corners.
- **Prerequisites**: [Fourier transform and spectrogram](02-fourier-transform-and-spectrogram.md), [Powers, e and logarithms](../00-foundations/06-powers-e-and-logarithms.md)
- **Code file**: [03-mel-scale-and-mfcc.py](../code/21-speech/03-mel-scale-and-mfcc.py)

## The idea in plain words

Ears hear small pitch changes clearly at low pitches but poorly at high ones: 100 to 200 Hz sounds like a big jump, 4000 to 4100 Hz hardly changes. The **mel scale** spaces pitches the way ears hear them.

A **mel filterbank** is a set of overlapping triangle filters, evenly spaced in mels, so narrow at low pitches and wide at high ones. Each filter adds up the spectrum's energy under it. Taking the log gives a **log-mel spectrogram**, the usual input to modern speech models.

**MFCCs**, mel-frequency cepstral coefficients, go one step further: a **DCT** of the log filter energies, keeping the first 13 or so numbers. They describe the overall shape of the spectrum compactly. **Deltas** add how each number is changing over time.

## The example we will use

A mel filterbank of **6** triangles between 0 and 4000 Hz. Then, for one frame, the 6 filter energies **4, 9, 3, 1, 0.5 and 0.2**.

## The equation, piece by piece

```
mel = 2595 * log10(1 + Hz / 700)
Hz = 700 * (10^(mel / 2595) - 1)
log energies L_k = ln(filter energy k)
MFCC c_j = DCT of L: sqrt(2/K) * sum over k of L_k * cos(pi * j * (2k + 1) / (2K)),   c_0 uses sqrt(1/K)
delta = (next frame's value - previous frame's value) / 2
```

## The graph, step by step

### The mel curve

Hz along the x axis, mel up the y axis.

- (0, 0)
- (100, 150.5)
- (1000, 1000)
- (4000, 2146.1)
- (8000, 2840)

The whole shape: a curve rising steeply at first, then bending over and rising slowly, like a logarithm.

### The filters

Each triangle is given by three corners: it starts at 0, peaks at 1, and falls back to 0. Corners in Hz, from the 8 points evenly spaced in mel: **0, 219, 506, 883, 1378, 2028, 2881, 4000**.

- Filter 1: from 0, peak at 219, down at 506.
- Filter 2: from 219, peak at 506, down at 883.
- And so on, each starting at the previous one's peak.

Widths in Hz: **506, 664, 872, 1145, 1502, 1972**. Each wider than the last.

## The derivation

Why take the log: loudness is heard on a log scale too, and the log turns multiplying effects, such as the voice source times the shape of the mouth, into adding effects, which the DCT can then separate. The low DCT numbers describe the smooth overall shape (the mouth), the high ones the fine ripples (the voice's pitch), so keeping only the first few keeps what words depend on.

## Walkthrough with numbers

### Mels

- The gap from 100 to 200 Hz: **132.7** mels. From 4000 to 4100 Hz: **23.7** mels.
- 1000 Hz is **1000** mels, and back again.
- librosa, with the same formula, agrees on every value and every corner.

### A filter's response

Filter 1 at 100 Hz: **0.457**; at 200 Hz: **0.914**; at 400 Hz, on its falling side: **0.369**.

### MFCC for one frame

- Log energies: **1.3863, 2.1972, 1.0986, 0, -0.6931, -1.6094**.
- DCT: **0.9714, 3.0148, -0.6609, -0.4055, -0.6157, -0.1197**.
- By hand: c0 = sum of the logs / sqrt 6 = **0.9714**; c1 = **3.0148**, large because energy falls from low to high pitches.

### Usual sizes

A 25 ms frame at 16000 Hz: **400** samples; a 10 ms step: **160**. 13 MFCCs plus deltas plus delta-deltas: **39** numbers per frame.

A delta for values 2, 5, 9: (9 - 2) / 2 = **3.5**.

## The code

```python
import math


def mel(f):
    return 2595 * math.log10(1 + f / 700)


def hz(m):
    return 700 * (10 ** (m / 2595) - 1)


def tri(fq, i):
    a, c, b = edges[i], edges[i + 1], edges[i + 2]
    return max(0.0, min((fq - a) / (c - a), (b - fq) / (b - c)))
```

With librosa: `librosa.feature.melspectrogram(y=y, sr=16000, n_mels=80)` and `librosa.feature.mfcc(y=y, sr=16000, n_mfcc=13)`.

## What the sighted picture shows

A mel spectrogram: like a spectrogram, but the low pitches take up more of the picture, so the voice's bands are spread out. An MFCC picture: a short table of 13 rows by time, looking like coloured noise.

## When it goes wrong

- **Too few filters** blur speech sounds together.
- **Log of 0** is minus infinity: add a tiny number first.
- **MFCCs throw away pitch**, which matters for tone languages and emotion.

## The most important line

```python
return 2595 * math.log10(1 + f / 700)
```

Pitches spaced the way ears space them.

## Mental model to keep

### As a picture

A piano whose low keys are wide and high keys narrow, so each key covers a step that sounds equally big to the ear.

### As a rule, without a picture

Mel = 2595 log10(1 + Hz / 700). Triangles evenly spaced in mel. Log of each filter's energy. MFCC = DCT, keep about 13. Add deltas.

## If you get confused, explore it by touch

Hum a low note and slide up by a small step: easy to notice. Whistle a high note and slide up by the same number of Hz: hard to notice.

## Check yourself

1. What is 700 Hz in mels?
2. Convert 2000 Hz to mel and back. What do you get?
3. Why are high filters wider?

### Answers

1. 2595 log10(2) = 781.2.
2. 2000 Hz.
3. They are evenly spaced in mel, and high pitches are squeezed together in mel, so each covers more Hz.

## Try next

- [CTC](04-ctc.md)
