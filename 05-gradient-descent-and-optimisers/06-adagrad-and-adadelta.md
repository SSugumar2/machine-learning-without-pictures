# AdaGrad and AdaDelta

- **Category**: Gradient descent and optimisers
- **Graphs used**: none. The steps are given as lists.
- **Prerequisites**: [The learning rate](03-the-learning-rate.md)
- **Code file**: [06-adagrad-and-adadelta.py](../code/05-gradient-descent-and-optimisers/06-adagrad-and-adadelta.py)

## The idea in plain words

So far all weights shared one learning rate. But weights differ. In a text model, the weight for the word "the" gets a slope in nearly every step, and the weight for "zebra" hardly ever. When "zebra" finally appears, we want to learn a lot from it.

**AdaGrad** gives every weight its own step size. A weight that has already received many large slopes gets smaller steps. A weight that has received few gets larger ones.

Its weakness is that the steps only ever shrink. **AdaDelta** repairs this by forgetting the distant past. It does not even need a learning rate.

## The example we will use

Two weights with very different slopes:

- Weight 1: the slope is always 10
- Weight 2: the slope is always 0.1

And later two words: a common one that appears in every step, and a rare one that appears in every fourth step.

## The equation, piece by piece

### AdaGrad

```
total = total + slope^2
w     = w - rate * slope / (square root of total + tiny)
```

**Read aloud:** "add the square of the slope to the total. Then move w by the rate times the slope, divided by the square root of the total."

- **total** is kept separately for each weight. It starts at 0 and can only grow.
- **tiny**, about 0.00000001, prevents a division by 0. In books it is the Greek letter epsilon.

### AdaDelta

```
slopes = memory * slopes + (1 - memory) * slope^2
move   = square root of (moves + tiny) / square root of (slopes + tiny) * slope
moves  = memory * moves + (1 - memory) * move^2
w      = w - move
```

It keeps two fading averages for each weight: one of its squared slopes, and one of its own squared moves. The second one takes the place of the learning rate.

## The derivation

### Why the size of the slope disappears

Let the slope always be g.

1. After t steps the total is `t * g^2`.
2. Its square root is `sqrt(t) * |g|`.
3. The step is `rate * g / (sqrt(t) * |g|)`.
4. g divided by its own size leaves only the sign: **`rate / sqrt(t)`**, in the direction of g.

So two weights with slopes of 10 and 0.1 take **equal steps**. And the steps shrink with the square root of the time: after 100 steps they are 10 times smaller, and after 10000 steps 100 times smaller.

### Why AdaDelta needs no learning rate

A slope is "cost per unit of weight". Plain gradient descent subtracts it from a weight, and the units do not fit. AdaDelta multiplies the slope by "size of recent moves", measured in units of the weight, and divides by "size of recent slopes". The slope units cancel, and a move in units of the weight remains.

## Walkthrough with numbers

### AdaGrad on the two weights, rate 0.1

Weight 1, slope 10:

- Step 1: the total is 100, with root 10. The step is 0.1 times 10 / 10 = **0.1**.
- Step 2: the total is 200. Step **0.0707**.
- Step 3: the total is 300. Step **0.0577**.
- Step 4: the total is 400. Step **0.05**.

Weight 2, slope 0.1: the steps are **0.1, 0.0707, 0.0577, 0.05**. Exactly the same.

Plain gradient descent would have moved the first weight by 1 and the second by 0.01 each time.

### A common word and a rare word

Each has a slope of 1 when it appears.

- The common word, step 4: its step is 0.05. Step 8: **0.0354**.
- The rare word, step 4, its first appearance: **0.1**. Step 8, its second: **0.0707**.

The rare word keeps its large steps, because its total has hardly grown.

### The weakness

Use AdaGrad on the valley (w - 3)^2 from 0, with rate 0.1:

- after 10 steps: 0.485
- after 100 steps: 1.605
- after 1000 steps: 2.968

It becomes slower and slower. The total never forgets, so large slopes from the first minutes still hold the steps back an hour later.

### AdaDelta on the two weights

Steps for a slope of 10: 0.00316, 0.00324, 0.00330, 0.00334. For a slope of 0.1 they are the same.

The steps do not shrink. They even grow slowly. But they begin very small, because `moves` starts at 0 and only `tiny` pushes it off. So AdaDelta starts slowly, and here `tiny` matters. We used 0.000001.

## The code

```python
import math


def adagrad(gradients, rate=0.1, tiny=1e-8):
    total, steps = 0.0, []
    for g in gradients:
        total += g * g
        steps.append(rate * g / (math.sqrt(total) + tiny))
    return steps


def adadelta(gradients, memory=0.9, tiny=1e-6):
    slopes, moves, steps = 0.0, 0.0, []
    for g in gradients:
        slopes = memory * slopes + (1 - memory) * g * g
        move = math.sqrt(moves + tiny) / math.sqrt(slopes + tiny) * g
        moves = memory * moves + (1 - memory) * move * move
        steps.append(move)
    return steps
```

PyTorch has `Adagrad` and `Adadelta`. PyTorch's `Adadelta` multiplies the move by a `lr` of 1 by default, and that is the method as described here.

## What the sighted picture shows

A contour map with long thin rings. Plain descent shoots across the ravine. AdaGrad starts diagonally, with equal steps in both directions, and heads more directly for the centre. Its steps become shorter and shorter, even where the ground is still sloping.

## When it goes wrong

- **The training stops too early.** With AdaGrad, the totals have become too large. Use RMSprop or Adam.
- **AdaDelta hardly moves at the beginning.** This is its nature. Give it more time, or a larger `tiny`.
- **A deep network with AdaGrad.** It was made for problems with rare features, such as text with a large vocabulary. There it still does well.

## The most important line

```python
steps.append(rate * g / (math.sqrt(total) + tiny))
```

The slope divided by its own history. What remains is mostly a direction.

## Mental model to keep

### As a picture

Students in a class want to speak. The teacher remembers how much each one has already said. Those who talk all the time get less and less time for each turn. The quiet student who speaks once a month gets full attention. AdaGrad's teacher never forgets, so in the end nobody is allowed more than a word. AdaDelta's teacher remembers only the last few lessons.

### As a rule, without a picture

Divide each slope by the root of the sum of its past squares. Equal steps for large and small slopes. Rare slopes keep large steps. AdaGrad's sum only grows, and a fading average repairs that.

## If you get confused, explore it by touch

Press a fresh sponge: it gives way a lot. Press the same place again and again without letting go, and each push goes in less deeply. A place that you have not touched is still soft. AdaGrad treats each weight like such a place.

## Check yourself

1. The slopes of a weight were 3 and 4. The rate is 0.1. What is the second step?
2. Why do slopes of 10 and 0.1 lead to equal steps?
3. What is the main weakness of AdaGrad?

### Answers

1. The total is 9 + 16 = 25, with root 5. The step is 0.1 times 4 / 5 = 0.08.
2. Each slope is divided by its own size.
3. Its steps only become smaller, and they can become too small before the goal.

## Try next

- [RMSprop](07-rmsprop.md)
