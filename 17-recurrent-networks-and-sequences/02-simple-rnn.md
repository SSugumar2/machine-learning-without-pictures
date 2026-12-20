# Simple RNN

- **Category**: Recurrent networks and sequences
- **Graphs used**: none. A sequence is given step by step.
- **Prerequisites**: [Through time](../14-backpropagation/07-through-time.md), [Embedding layers](01-embedding-layers.md)
- **Code file**: [02-simple-rnn.py](../code/17-recurrent-networks-and-sequences/02-simple-rnn.py)

## The idea in plain words

A **recurrent neural network**, RNN, reads a sequence one item at a time and keeps a **hidden state**: its memory of what it has read so far.

Picture a **notebook passed along a line of people**. Each person reads one word, looks at the notebook from the person before, writes a new page, and passes it on. The same rules are used by every person.

RNNs are used in several shapes:

- **Many-to-one:** read a whole sentence, give one answer, such as its sentiment.
- **Many-to-many:** give an answer at every step, such as a tag for every word.
- **One-to-many:** start from one input and produce a sequence, such as a caption from an image.

## The example we will use

One input number per step, and a memory of 2 numbers.

- Input weights: **0.5 and -0.3**
- Memory weights, row by row: **0.4, 0.1** and **-0.2, 0.3**
- Bias: **0 and 0.1**
- Output weights: **1 and -1**
- Inputs: **1, 0.5 and -1**, starting with memory 0, 0.

## The equation, piece by piece

```
h(t) = tanh( x(t) * Wx + h(t - 1) Wh + b )
y(t) = h(t) Wy
```

Parameters: inputs times hidden, plus hidden times hidden, plus hidden.

## The derivation

Why the same weights at every step: the rule for updating the notebook should not depend on where in the sentence we are. Sharing the weights keeps the parameter count fixed for any length, and lets the network handle sequences of any length. Training unrolls the steps and adds the gradients from every step, as in [Through time](../14-backpropagation/07-through-time.md).

## Walkthrough with numbers

### The memory, step by step

- h1 = tanh(1 times (0.5, -0.3) + (0, 0.1)) = **0.4621, -0.1974**
- h2 = **0.4417, -0.0629**
- h3 = **-0.3011, 0.4014**

### Outputs

- **Many-to-one:** from h3 only: -0.3011 - 0.4014 = **-0.7025**
- **Many-to-many:** at every step: **0.6595, 0.5046 and -0.7025**
- **One-to-many:** start with the input 1, then feed each output back as the next input: **0.6595, 0.614 and 0.5526**

### Size

This network has **8** parameters. A simple RNN with 10 inputs and 32 memory numbers has 10 times 32 + 32 times 32 + 32 = **1376**.

## The code

```python
def step(x, h):
    return np.tanh(x * Wx[0] + h @ Wh + b)
```

In Keras: `layers.SimpleRNN(32, return_sequences=False)` for many-to-one, `True` for many-to-many. In PyTorch: `nn.RNN(input_size=10, hidden_size=32, batch_first=True)`.

## What the sighted picture shows

A box with a loop arrow from its output back to its input. Unrolled: a row of identical boxes, one per word, each with an arrow up from its word, an arrow right to the next box, and, in many-to-many, an arrow up to an output.

## When it goes wrong

- **Short memory.** Gradients fade through many steps, so plain RNNs forget the start of long sentences. See [LSTM](03-lstm.md).
- **Exploding gradients.** Clip them.
- **Slow.** Each step waits for the previous one, so steps cannot run in parallel.

## The most important line

```python
return np.tanh(x * Wx[0] + h @ Wh + b)
```

New memory = squash(this input, plus old memory, through the same weights every time).

## Mental model to keep

### As a picture

A notebook passed along a line of people. Each reads one word, glances at the notebook, and writes a short new summary page combining the two, then passes it on. The last page summarises the whole sentence.

### As a rule, without a picture

h(t) = tanh(x(t) Wx + h(t - 1) Wh + b). Same weights each step. Output from the last h, or from every h. Parameters: in times hidden + hidden squared + hidden.

## If you get confused, explore it by touch

Pass a small notepad around a table. Each person adds one number to what is written and halves the total before passing it on. Feel how the first person's number shrinks with every pass.

## Check yourself

1. One hidden number, input weight 0.5, memory weight 0.5, input 2, old memory 0. What is the new memory?
2. Parameters of a simple RNN with 3 inputs and 4 memory numbers?
3. Why can a simple RNN read sentences of any length?

### Answers

1. tanh(1) = 0.762.
2. 12 + 16 + 4 = 32.
3. It uses the same weights at every step.

## Try next

- [LSTM](03-lstm.md)
