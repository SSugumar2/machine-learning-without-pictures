# CTC

- **Category**: Speech
- **Graphs used**: a table of frames by symbols.
- **Prerequisites**: [Mel scale and MFCC](03-mel-scale-and-mfcc.md), [Output activations](../13-neural-network-basics/05-output-activations.md)
- **Code file**: [04-ctc.py](../code/21-speech/04-ctc.py)

## The idea in plain words

A speech model gives one output per frame, many per letter, but the transcript is much shorter, and nobody marks which frames belong to which letter. **CTC**, connectionist temporal classification, solves this.

The model outputs, for each frame, chances for every letter plus a special **blank**. A **path** is one symbol per frame. To turn a path into text:

1. Merge repeated symbols next to each other.
2. Remove blanks.

A blank between two identical letters keeps them both, as in the two l's of "hello".

The chance of a transcript is the **sum** over all paths that collapse to it. The CTC loss is minus the log of that chance. A **forward table** adds up the paths quickly.

**Greedy decoding:** take the best symbol in each frame, then collapse.

## The example we will use

Symbols: blank (written -), c, a, t. Four frames. The model's chances:

| Frame | blank | c | a | t |
|---|---|---|---|---|
| 1 | 0.1 | 0.7 | 0.1 | 0.1 |
| 2 | 0.5 | 0.3 | 0.1 | 0.1 |
| 3 | 0.1 | 0.1 | 0.7 | 0.1 |
| 4 | 0.2 | 0.1 | 0.1 | 0.6 |

How to read this table: each row is one frame; the four numbers are the chances of each symbol in that frame, adding to 1.

## The equation, piece by piece

```
chance of a path = product over frames of chance(symbol in that frame)
chance of a text = sum over paths that collapse to it
CTC loss = - ln( chance of the right text )
```

The forward table uses the text with blanks around every letter: - c - a - t -. Each cell holds the chance of all paths that reach that position by that frame. A cell is reached from the same position, the one before, or two before when skipping a blank between different letters.

## The derivation

Why the forward table gives the same as adding all paths: every path to a position at frame t came from one of the allowed positions at frame t - 1. So the sum over those paths is the sum of the earlier cells times this frame's chance of the symbol. Working frame by frame adds up all paths without listing them, which matters because their number grows very fast with more frames.

## Walkthrough with numbers

### Collapsing

- cc-aat becomes **cat**.
- -ca-at becomes **caat**: the blank keeps the two a's apart.
- aa-a becomes **aa**.

### Greedy decoding

Best symbol per frame: **c, -, a, t**. Collapsed: **cat**. The chance of that one path: 0.7 times 0.5 times 0.7 times 0.6 = **0.147**.

### All paths to "cat"

With 4 frames, **7** paths collapse to "cat": -cat, c-at, ccat, ca-t, caat, cat-, catt.

Their total chance: **0.287**. The forward table gives the same, **0.287**.

The CTC loss: -ln 0.287 = **1.2483**. Training lowers this by raising the chances of all 7 paths.

## The code

```python
def collapse(path):
    out, prev = [], None
    for s in path:
        if s != prev and s != "-":
            out.append(s)
        prev = s
    return "".join(out)


def forward(P, label):
    ext = ["-"]
    for ch in label:
        ext += [ch, "-"]
    idx = [SYM.index(s) for s in ext]
    S, T = len(ext), len(P)
    a = np.zeros((T, S))
    a[0, 0], a[0, 1] = P[0, idx[0]], P[0, idx[1]]
    for t in range(1, T):
        for s in range(S):
            v = a[t - 1, s] + (a[t - 1, s - 1] if s >= 1 else 0)
            if s >= 2 and ext[s] != "-" and ext[s] != ext[s - 2]:
                v += a[t - 1, s - 2]
            a[t, s] = v * P[t, idx[s]]
    return a[T - 1, S - 1] + a[T - 1, S - 2], a
```

In PyTorch: `torch.nn.CTCLoss(blank=0)` takes the log chances of every frame and the target text. Not run here.

## What the sighted picture shows

A grid with time across and the extended text - c - a - t - down, with arrows from each cell to the cells it can move to. All the paths through the grid together form a band from top-left to bottom-right.

## When it goes wrong

- **Fewer frames than letters** (plus blanks between repeats): no path exists.
- **Greedy decoding** can miss the best text, since it follows only one path. Beam search keeps several.
- CTC assumes frames are independent given the audio, so it knows no spelling. A language model is often added.

## The most important line

```python
if s != prev and s != "-":
```

Merge repeats, drop blanks.

## Mental model to keep

### As a picture

Someone saying "caaaat" slowly while you tap one key per beat. The many a's merge into one; a pause between two letters keeps them apart.

### As a rule, without a picture

Path = one symbol per frame. Collapse: merge repeats, remove blanks. Chance of text = sum over its paths, by a forward table. Loss = -ln of it.

## If you get confused, explore it by touch

Lay out four cards per frame in four rows. Pick one card per frame to form a path, then collapse it. Count how many choices give "cat".

## Check yourself

1. Collapse hhe-ll-lo.
2. Collapse -a-a-.
3. Why is the blank needed?

### Answers

1. hello.
2. aa.
3. To keep two identical letters apart, and to fill frames between letters.

## Try next

- [wav2vec 2.0](05-wav2vec-2-0.md)
