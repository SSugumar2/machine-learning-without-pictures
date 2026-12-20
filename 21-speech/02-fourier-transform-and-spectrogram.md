# Fourier transform and spectrogram

- **Category**: Speech
- **Graphs used**: a spectrum as points (pitch, size); a spectrogram as a table of time by pitch.
- **Prerequisites**: [Sound as numbers](01-sound-as-numbers.md)
- **Code file**: [02-fourier-transform-and-spectrogram.py](../code/21-speech/02-fourier-transform-and-spectrogram.py)

## The idea in plain words

Any sound can be built by adding pure tones of different pitches. The **Fourier transform** finds which pitches are present and how strongly. Its output is a **spectrum**: one size for each pitch.

The **FFT** is a fast way to compute it.

Speech changes all the time, so we cut it into short overlapping **frames**, about 25 milliseconds each, and take the spectrum of each. Lining up these spectra in time gives a **spectrogram**: for each moment, which pitches are loud. Each frame is first shaped by a **window**, such as the Hann window, which fades the frame in and out to avoid false pitches at its edges.

## The example we will use

### A spectrum by hand

16 samples taken over one second: a tone of **3** waves per second with height 1, plus a tone of **5** waves per second with height 0.5.

### A spectrogram

One second at 8000 samples a second: **440 Hz** for the first half second, then **880 Hz**. Frames of **256** samples, moving on by 128 each time.

## The equation, piece by piece

```
X_k = sum over n of x_n * ( cos(2 pi k n / N) - i sin(2 pi k n / N) )
size of bin k = |X_k|
pitch of bin k = k * rate / N
height of a tone found in bin k = size * 2 / N
```

- **k**: the bin number, one per pitch.
- **N**: samples in the frame.
- The **i** part means each bin has two numbers, a cos part and a sin part; the size combines them.

## The graph, step by step

### The spectrum

Pitch along the x axis, in bins 0 to 8; size up the y axis.

- (3, 8): a tall spike at bin 3.
- (5, 4): a spike half as tall at bin 5.
- Every other bin: size 0.

The whole shape: flat at 0 with two spikes, one for each tone in the sound.

### The spectrogram

A table with time across, 64 columns, and pitch down, 129 rows. Each cell holds how loud that pitch is at that moment. In the first half, the loudest row is near 440 Hz; in the second half, near 880 Hz. Read along time, the loud row steps up halfway.

## The derivation

Why a matching tone gives N / 2 and others give 0:

1. Multiply the signal by cos at bin k's pitch and add up the products.
2. If the signal's tone has the same pitch, the products are sin times sin or cos times cos of the same angle: always on the same side, averaging to 1/2 times the height. Over N samples, the sum is height times N / 2.
3. If the pitch differs, the products swing positive and negative equally over a whole number of waves, and cancel to 0.

So each bin picks out exactly its own pitch.

## Walkthrough with numbers

### The spectrum

Sizes for bins 0 to 8: **0, 0, 0, 8, 0, 4, 0, 0, 0**. numpy's FFT gives the same.

Heights recovered: 8 times 2 / 16 = **1**, and 4 times 2 / 16 = **0.5**. Exactly the two tones.

Bin 3 by hand: the sum of x times cos is **0**, and the sum of x times minus sin is **-8**. The tone is a sine, so it shows up entirely in the sin part.

### The spectrogram

- Width of one bin: 8000 / 256 = **31.25** Hz.
- Shape: **129** pitch rows by **64** time columns.
- Each column is **0.016** seconds after the last.
- Loudest pitch at 0.08 and 0.4 seconds: **437.5** Hz, the bin nearest 440.
- At 0.64 and 0.88 seconds: **875** Hz, the bin nearest 880.

### A Hann window of 5

**0, 0.5, 1, 0.5, 0**: silent at the edges, full in the middle.

## The code

```python
import math


def dft(x):
    N = len(x)
    return [sum(x[m] * complex(math.cos(2 * math.pi * k * m / N), -math.sin(2 * math.pi * k * m / N)) for m in range(N)) for k in range(N)]
```

With scipy: `f, t, Z = stft(sig, fs=8000, window="hann", nperseg=256, noverlap=128)`.

## What the sighted picture shows

A spectrogram image: time left to right, pitch bottom to top, brightness for loudness. Speech appears as bright horizontal bands that rise and fall with the voice, broken by gaps and vertical smears for consonants.

## When it goes wrong

- **Frames too short:** coarse pitch steps. Too long: changes in time are blurred.
- **No window:** false pitches leak around each true one.
- **Pitch between bins** spreads over neighbours.

## The most important line

```python
sum(x[m] * complex(math.cos(2 * math.pi * k * m / N), -math.sin(2 * math.pi * k * m / N)) for m in range(N))
```

Each bin asks: how much does the sound match a tone of my pitch?

## Mental model to keep

### As a picture

A row of tuning forks, one per pitch. Play a sound and each fork hums in proportion to how much of its pitch is present. The spectrogram is a diary of the forks, written every 16 milliseconds.

### As a rule, without a picture

Bin k = sum of x times a tone at k waves per frame. Pitch = k times rate / N. Height = size times 2 / N. Spectrogram = spectra of windowed, overlapping frames.

## If you get confused, explore it by touch

Press keys on a keyboard one after another and listen to a chord built from them. Trying to name the notes of the chord is what the Fourier transform does.

## Check yourself

1. Rate 16000, frame 512. What is the width of one bin?
2. N 16, a tone of height 4 in bin 2. What size does bin 2 show?
3. Why use overlapping frames?

### Answers

1. 31.25 Hz.
2. 4 times 16 / 2 = 32.
3. Speech changes over time, and overlap avoids missing changes at frame edges.

## Try next

- [Mel scale and MFCC](03-mel-scale-and-mfcc.md)
