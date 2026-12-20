# Bidirectional and stacked RNNs

- **Category**: Recurrent networks and sequences
- **Graphs used**: none. A sequence is given step by step.
- **Prerequisites**: [Simple RNN](02-simple-rnn.md)
- **Code file**: [05-bidirectional-and-stacked-rnns.py](../code/17-recurrent-networks-and-sequences/05-bidirectional-and-stacked-rnns.py)

## The idea in plain words

- **Bidirectional:** run one RNN from the start to the end, and another from the end to the start. At each word, join their two memories. Each word's result then knows the words before **and** after it. Useful when the whole sentence is available, as in tagging; not for predicting the next word.
- **Stacked:** feed the outputs of one RNN layer, at every step, into a second RNN layer. Deeper layers can learn more abstract patterns.
- **1D convolution on sequences:** slide a small kernel along the sequence, like a convolution on a line of pixels. Fast, and good at short local patterns.

## The example we will use

The sequence **1, 0.5 and -1**, and two tiny RNNs with one memory number:

- Forward: input weight **0.8**, memory weight **0.5**
- Backward: input weight **0.6**, memory weight **0.4**

## The equation, piece by piece

```
forward:  h_f(t) = tanh(w x(t) + u h_f(t - 1))
backward: h_b(t) = tanh(w' x(t) + u' h_b(t + 1))
output at t: [h_f(t), h_b(t)]
```

## The derivation

Why bidirectional doubles the parameters and the output size: it is simply two separate RNNs, each with its own weights, and their outputs are placed side by side.

## Walkthrough with numbers

### Forward

**0.664, 0.6243 and -0.4525**

### Backward, read from the end and put back in order

**0.5608, 0.085 and -0.537**

### Joined at step 2

**0.6243** from the forward reading, which has seen "1, 0.5", and **0.085** from the backward reading, which has seen "-1, 0.5".

### Stacked

A second layer, input weight 1 and memory weight 0.3, reading the forward outputs: **0.581, 0.6633 and -0.2482**.

### 1D convolution

The sequence 1, 2, 0, -1, 3 with the kernel 0.5, 1, -0.5: **2.5, 1.5 and -2.5**.

### Sizes

- A bidirectional LSTM with 10 inputs and 32 units each way: **11008** parameters, outputs of 64 numbers per step.
- A 1D convolution with 10 channels in, 32 filters and kernel 3: **992**.

## The code

```python
import math


def rnn(xs, w, u):
    h, out = 0.0, []
    for x in xs:
        h = math.tanh(w * x + u * h)
        out.append(h)
    return out
```

In Keras: `layers.Bidirectional(layers.LSTM(32, return_sequences=True))`, stacking two layers with `return_sequences=True` on the first, and `layers.Conv1D(32, 3)`. In PyTorch: `nn.LSTM(10, 32, num_layers=2, bidirectional=True)` and `nn.Conv1d(10, 32, 3)`.

## What the sighted picture shows

Two rows of boxes over the same words, arrows going right in the upper row and left in the lower row, with each word's two boxes joined by a bracket into one output. For stacking, a second full row sits above the first.

## When it goes wrong

- **Bidirectional for generation.** The backward reading would see the future.
- **Deep stacks** are slow and need dropout between layers.
- **1D convolutions** see only nearby words unless stacked or dilated.

## The most important line

```python
bwd = rnn(XS[::-1], 0.6, 0.4)[::-1]
```

Read the sentence backwards, then put the results back in the original order.

## Mental model to keep

### As a picture

Two people read the same sentence, one from the left, one from the right, each keeping a notebook. At every word, they compare notes. Stacking is a second pair of readers who read the first pair's notes instead of the words.

### As a rule, without a picture

Bidirectional: two RNNs, opposite directions, outputs joined. Stacked: layer 2 reads layer 1's outputs. 1D convolution: a kernel sliding along the sequence.

## If you get confused, explore it by touch

Lay three cards in a row. Walk your left hand from the left and your right hand from the right, each stopping on the middle card: one hand has passed the first card, the other the last.

## Check yourself

1. A bidirectional layer with 16 units each way gives how many numbers per step?
2. Parameters of a 1D convolution with 4 channels in, kernel 5, 8 filters?
3. Why is a bidirectional RNN not used to predict the next word?

### Answers

1. 32.
2. (20 + 1) times 8 = 168.
3. Its backward reading would already have seen the word it is supposed to predict.

## Try next

- [Encoder-decoder](06-encoder-decoder.md)
