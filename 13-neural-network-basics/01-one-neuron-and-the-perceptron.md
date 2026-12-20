# One neuron and the perceptron

- **Category**: Neural network basics
- **Graphs used**: none. Inputs and weights are given as lists.
- **Prerequisites**: [Vectors](../00-foundations/10-vectors.md), [Logistic regression](../06-regression-models/10-logistic-regression.md)
- **Code file**: [01-one-neuron-and-the-perceptron.py](../code/13-neural-network-basics/01-one-neuron-and-the-perceptron.py)

## The idea in plain words

A **neuron** is the smallest part of a neural network. It does three things:

1. Multiply each input by a **weight**.
2. Add them up, plus a **bias**.
3. Pass the sum through an **activation**, which decides the output.

The **perceptron**, from 1958, is a neuron whose activation is a step: output 1 if the sum is above 0, otherwise 0. It learns with a simple rule: when it is wrong, nudge the weights towards the right answer.

Throughout these walkthroughs, think of a layer of neurons as a **room of people**, and each connection as a **wire** with a name, such as "wire from x1 to the neuron", and a weight.

## The example we will use

Two inputs, x1 and x2, each 0 or 1.

- **AND:** the answer is 1 only for (1, 1).
- **XOR:** the answer is 1 for (0, 1) and (1, 0), and 0 for (0, 0) and (1, 1).

## The equation, piece by piece

```
sum    = w1 * x1 + w2 * x2 + b
output = 1 if sum > 0, else 0
```

The learning rule, for each example:

```
error = target - output
w1 = w1 + rate * error * x1
w2 = w2 + rate * error * x2
b  = b  + rate * error
```

- If the output is right, the error is 0 and nothing changes.
- If it said 0 but should say 1, the weights on the active inputs grow.

## The derivation

Why one neuron cannot learn XOR:

1. The neuron says 1 exactly when w1 x1 + w2 x2 + b > 0. The border, w1 x1 + w2 x2 + b = 0, is a straight line.
2. For XOR, we need: (0, 0) gives 0, so **b is 0 or less**. (0, 1) gives 1, so **w2 + b > 0**. (1, 0) gives 1, so **w1 + b > 0**. (1, 1) gives 0, so **w1 + w2 + b is 0 or less**.
3. Add the two middle conditions: w1 + w2 + 2b > 0, so w1 + w2 + b > -b.
4. Since b is 0 or less, -b is 0 or more. So w1 + w2 + b > 0, which breaks the last condition.
5. No weights work. The two "1" corners sit diagonally, and no straight line separates them from the other two.

## Walkthrough with numbers

### One neuron

Inputs (1, 0), weights (0.6, 0.4), bias -0.5: the sum is 0.6 - 0.5 = **0.1**, above 0, so the output is **1**.

### Learning AND, rate 1, starting from zero weights

The first updates, as (round, input, error, then the new w1, w2 and b):

1. Round 1, input (0, 0): error 0. Weights stay 0, 0, 0.
2. Input (0, 1): error 0.
3. Input (1, 0): error 0.
4. Input (1, 1): should be 1, said 0: error **1**. New weights **1, 1** and bias **1**.
5. Round 2, input (0, 0): the sum is now 1, so it says 1, but should say 0: error **-1**. Weights 1, 1, bias **0**.
6. Input (0, 1): sum 1, error **-1**. Weights **1, 0**, bias **-1**.

After **6** rounds, no mistakes: w1 = **2**, w2 = **1**, b = **-2**. Check: only (1, 1) gives a sum above 0, namely 2 + 1 - 2 = 1. Outputs 0, 0, 0, 1.

### Trying XOR

After 100 rounds the perceptron still makes mistakes: it gets only **2** of the 4 right, and the weights keep changing forever.

Trying every w1, w2 and b from -3 to 3 in steps of 0.25, **15625** settings: **364** of them solve AND, and **0** solve XOR.

## The code

```python
def fire(w, b, x):
    return 1 if w[0] * x[0] + w[1] * x[1] + b > 0 else 0


def train(data, rounds, rate=1.0):
    w, b = [0.0, 0.0], 0.0
    log = []
    for epoch in range(rounds):
        mistakes = 0
        for x, y in data:
            err = y - fire(w, b, x)
            if err:
                mistakes += 1
                w = [w[0] + rate * err * x[0], w[1] + rate * err * x[1]]
                b += rate * err
            log.append((epoch + 1, x, err, w[:], b))
        if mistakes == 0:
            return w, b, epoch + 1, log
    return w, b, None, log
```

With scikit-learn: `Perceptron()` in `sklearn.linear_model`.

## What the sighted picture shows

A square with the four input corners as dots, coloured by the answer. For AND, one straight line cuts off the top-right corner. For XOR, the two coloured dots sit on opposite corners, and no single line can separate them.

## When it goes wrong

- **Not separable by a line.** The perceptron never stops changing.
- **No sense of confidence.** The step gives only 0 or 1. Smooth activations, such as the sigmoid, give a chance and a slope to learn from.
- **Which line?** For separable data it finds some line, not the best one. The SVM finds the widest street.

## The most important line

```python
w = [w[0] + rate * err * x[0], w[1] + rate * err * x[1]]
```

When wrong, move the weights towards the right answer.

## Mental model to keep

### As a picture

A doorman with a scoring rule: points for each thing he sees about a guest, minus a threshold. Above zero, the guest gets in. Each time he lets in the wrong person, or turns away the right one, he adjusts the points a little.

### As a rule, without a picture

Sum = weights times inputs + bias. Step: 1 if the sum is above 0. When wrong, add rate times error times input to each weight. One neuron draws one straight line, so it cannot do XOR.

## If you get confused, explore it by touch

Place four coins on the corners of a square: two heads up on opposite corners and two tails up on the others. Try to lay a single ruler so that both heads are on one side and both tails on the other. It cannot be done.

## Check yourself

1. Weights (0.5, 0.5), bias -0.7, inputs (1, 1). What are the sum and the output?
2. The target was 1 and the output 0, with input (1, 0) and rate 1. How does w1 change?
3. Why can one neuron not compute XOR?

### Answers

1. Sum 0.3, output 1.
2. It grows by 1.
3. Its border is one straight line, and XOR's answers cannot be split by one line.

## Try next

- [Multi-layer network: the forward pass](02-multi-layer-network-the-forward-pass.md)
