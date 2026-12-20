# wav2vec 2.0

- **Category**: Speech
- **Graphs used**: none.
- **Prerequisites**: [CTC](04-ctc.md), [BERT](../18-transformers-and-language-models/06-bert.md), [Transfer learning and fine-tuning](../15-training-deep-networks-well/07-transfer-learning-and-fine-tuning.md)
- **Code file**: [05-wav2vec-2-0.py](../code/21-speech/05-wav2vec-2-0.py)

## The idea in plain words

Transcribed speech is expensive; raw audio is plentiful. **wav2vec 2.0** first learns from raw audio alone, with no transcripts (**self-supervised**), then is **fine-tuned** with CTC on a small amount of transcribed speech.

1. **Feature encoder:** 7 convolution layers turn raw samples into one vector every 20 ms.
2. **Masking:** hide some of those vectors, like hiding words in BERT.
3. **Transformer:** reads the vectors around the hidden ones and produces a **context vector** for each.
4. **Quantiser:** turns each original vector into one of a fixed set of entries from **codebooks**: the "answer" to guess.
5. **Contrastive loss:** at each hidden position, the context vector must be most similar to the true quantised answer, among several **distractors** from elsewhere in the same clip.

## The example we will use

Audio at **16000** samples a second. For the loss, a context vector **(0.6, 0.8)**, the true answer **(0.6, 0.8)**, and three distractors **(1, 0), (0, 1) and (-0.6, 0.8)**. Temperature **0.1**.

## The equation, piece by piece

```
similarity = cosine(context, candidate)
loss = - ln( e^(sim(true) / temp) / sum over all candidates of e^(sim / temp) )
```

- **temp**: the temperature; small values make the softmax sharper.

## The derivation

Why the encoder's step is 320 samples: each stride multiplies how far apart outputs are. Strides 5, 2, 2, 2, 2, 2, 2 give 5 times 2^6 = 320.

Why its view is 400 samples: each layer with kernel k adds (k - 1) times the current step to the view. Kernels 10, 3, 3, 3, 3, 2, 2: 1 + 9 + 2 times 5 + 2 times 10 + 2 times 20 + 2 times 40 + 1 times 80 + 1 times 160 = 400.

Why about half is masked: each frame starts a 10-frame masked span with chance 0.065. A frame is unmasked only if none of the 10 frames that could cover it started a span: (1 - 0.065)^10. So the masked share is 1 minus that.

## Walkthrough with numbers

### The feature encoder

- Step **320** samples, view **400** samples: **20** ms and **25** ms, just like the usual speech frames.
- **50** vectors per second; a 10-second clip gives **499**.

### Masking

Share masked: 1 - 0.935^10 = **0.489**. A simulation gives **0.49**.

### The quantiser

2 codebooks of 320 entries: **102400** possible answers.

### The contrastive loss

- Similarities: true **1**, distractors **0.6, 0.8 and 0.28**.
- Chance given to the true answer: **0.8663**.
- Loss: **0.1436**.

### Fine-tuning

A linear layer on top outputs **32** symbols per frame (letters, an apostrophe, a word separator, the blank and a few special tokens), trained with CTC. The base model has about **95** million parameters.

## The code

```python
sims = [cos(c, q_true)] + [cos(c, d) for d in distract]
e = np.exp(np.array(sims) / k)
loss = -math.log(e[0] / e.sum())
```

With Hugging Face: `Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")` with its processor turns 16000 Hz audio into text. Not run here.

## What the sighted picture shows

A diagram: a raw waveform at the bottom, a row of convolution boxes making a row of vectors, some greyed out as masked, a transformer above them, and, at the side, the quantiser producing target vectors joined to the masked positions by arrows.

## When it goes wrong

- **Different audio** from training (noise, accents, phone quality) lowers accuracy.
- **Wrong sampling rate:** it expects 16000.
- **Codebook collapse:** only a few entries used, fixed by a diversity loss.

## The most important line

```python
loss = -math.log(e[0] / e.sum())
```

Pick the true hidden sound out of a line-up.

## Mental model to keep

### As a picture

Listening to a recording with short bits muted, and guessing which of several snippets fits each gap. After hours of this, you understand the sounds of speech; then a few lessons with transcripts teach you to spell what you hear.

### As a rule, without a picture

Conv encoder: 320-sample steps, 50 per second. Mask about half. Transformer gives context. Contrastive loss against quantised targets and distractors. Fine-tune with CTC.

## If you get confused, explore it by touch

Cover random words in a printed sentence with your fingers and guess them from the rest, choosing from a few word cards laid beside the page.

## Check yourself

1. Strides 5 and then six layers of 2. What is the total step?
2. Each frame starts a 5-frame span with chance 0.1. What share is masked?
3. What does fine-tuning add?

### Answers

1. 320.
2. 1 - 0.9^5 = 0.41.
3. A layer that outputs letters, trained with CTC on transcribed speech.

## Try next

- [Feature importance](../22-explaining-models-automl-and-graph-networks/01-feature-importance.md)
