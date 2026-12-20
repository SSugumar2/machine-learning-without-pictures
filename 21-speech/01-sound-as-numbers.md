# Sound as numbers

- **Category**: Speech
- **Graphs used**: a wave, given as points (time, height).
- **Prerequisites**: [Functions and their shapes](../00-foundations/05-functions-and-their-shapes.md), [Powers, e and logarithms](../00-foundations/06-powers-e-and-logarithms.md)
- **Code file**: [01-sound-as-numbers.py](../code/21-speech/01-sound-as-numbers.py)

## The idea in plain words

Sound is air pressure going up and down. A microphone turns it into a list of numbers: the **height** of the wave, measured many times a second. Each measurement is a **sample**.

- **Sampling rate:** samples per second. Speech models usually use 16000; phone calls 8000; music 44100.
- **Pitch**, or frequency: how many times a second the wave repeats, in hertz, Hz.
- **Nyquist limit:** a sampling rate can only store pitches up to half of itself. A higher pitch pretends to be a lower one: **aliasing**.
- **Resampling:** changing the rate, for example from 16000 to 8000, with a filter that first removes pitches above the new limit.
- **Loudness:** measured by the **RMS**, the square root of the average squared height, and often given in **decibels**.

Because a sound file is just these numbers, you can **listen** to exactly the data that a sighted reader sees as a wavy line.

## The example we will use

The note A, a pure tone at **440 Hz**, with height **0.5**, sampled at **8000** times a second. We take the first 0.01 seconds.

## The equation, piece by piece

```
sample n = height * sin(2 * pi * pitch * n / rate)
RMS = sqrt( average of sample^2 )
decibels = 20 * log10(RMS)          0 dB is the loudest a file can hold
```

## The graph, step by step

Time goes along the x axis in seconds; the height goes up the y axis, between -1 and 1.

- The first sample is at (0, 0).
- The next ones climb: (0.000125, 0.1694), (0.00025, 0.3187), (0.000375, 0.4304), (0.0005, 0.4911).
- The wave peaks at 0.5, comes back down through 0, reaches -0.5, and returns to 0 after about **18.18** samples, one full wave.

The whole shape: a smooth up-and-down wave between 0.5 and -0.5, repeating 440 times a second.

## The derivation

### Why half the rate is the limit

A wave needs at least one sample near its top and one near its bottom to be told apart from a flat line. That is two samples per wave, so the highest pitch is rate / 2.

### Why the RMS of a sine is height / sqrt 2

sin squared averages to 1/2 over a whole wave, because sin^2 + cos^2 = 1 and the two take turns. So the average of (h sin)^2 is h^2 / 2, and its square root is h / sqrt 2.

### Why doubling adds 6 dB

20 log10(2 h) = 20 log10(2) + 20 log10(h), and 20 log10(2) is about 6.02.

## Walkthrough with numbers

### Samples

0.01 seconds at 8000 a second: **80** samples. The first five: **0, 0.1694, 0.3187, 0.4304, 0.4911**.

### The limit

At 8000 a second, the highest pitch is **4000** Hz. A 5000 Hz tone, sampled at 8000, gives exactly the same samples as a 3000 Hz tone turned upside down: -0.7071, 1, -0.7071. Its spectrum peaks at **3000** Hz. The 5000 Hz tone has been lost.

### Resampling

One second at 16000 a second, resampled to 8000: **8000** samples. Away from the ends, they differ from a tone made directly at 8000 by at most **0.0005**.

### Loudness

- RMS of the tone: **0.3536**, which is 0.5 / sqrt 2.
- In decibels: **-9.03** dB.
- Doubling the height adds **6.02** dB.

### Storage

16-bit sound has **65536** levels. One megabyte holds **31.25** seconds of 16000 Hz single-channel sound.

## The code

```python
t = np.arange(80) / SR
x = 0.5 * np.sin(2 * np.pi * 440 * t)
x8 = resample_poly(x16, 1, 2)
```

In practice, `librosa.load("file.wav", sr=16000)` reads a file and resamples it in one step.

## What the sighted picture shows

A waveform: a wavy line across the screen, tall where the sound is loud and flat in silences. Zoomed in, the smooth wave of a single tone; zoomed out, speech looks like bursts of dense scribble separated by gaps.

## When it goes wrong

- **Aliasing:** sampling too slowly turns high pitches into false low ones.
- **Clipping:** heights beyond 1 are cut flat, which sounds harsh.
- **Mismatched rates:** a model trained at 16000 given 8000 sound hears everything at the wrong pitch.

## The most important line

```python
x = 0.5 * np.sin(2 * np.pi * 440 * t)
```

A sound is just its height, measured again and again.

## Mental model to keep

### As a picture

A cork bobbing on water, with someone writing down its height 8000 times a second.

### As a rule, without a picture

Samples = heights at a fixed rate. Highest pitch = rate / 2. RMS = loudness; dB = 20 log10(RMS); x2 height = +6 dB.

## If you get confused, explore it by touch

Rest a fingertip lightly on a speaker playing a low hum. The fingertip feels the push and pull; the samples are how far it moves, written down at fixed moments.

## Check yourself

1. What is the highest pitch stored at 16000 samples a second?
2. A sound has RMS 0.1. How many decibels is it?
3. Why can a 5000 Hz tone not be stored at 8000 samples a second?

### Answers

1. 8000 Hz.
2. -20 dB.
3. It is above the limit of 4000 Hz, so it shows up as a false 3000 Hz tone.

## Try next

- [Fourier transform and spectrogram](02-fourier-transform-and-spectrogram.md)
