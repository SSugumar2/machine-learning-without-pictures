# The learning rate

- **Category**: Gradient descent and optimisers
- **Graphs used**: one, as lists. x is the step, and y is the weight.
- **Prerequisites**: [Gradient descent with one knob, then two](01-gradient-descent-with-one-knob-then-two.md)
- **Code file**: [03-the-learning-rate.py](../code/05-gradient-descent-and-optimisers/03-the-learning-rate.py)

## The idea in plain words

The learning rate says how far to move for a given slope. It is the most important setting in deep learning.

Too small: you will arrive next year. Too large: you jump over the valley, and perhaps further away each time. In between lies a useful range, and this file shows how to find it.

## The example we will use

The valley `cost = (w - 3)^2`, starting at w = 0. The goal is w = 3. We try six learning rates: 0.01, 0.1, 0.5, 0.9, 1.0 and 1.1.

## The equation, piece by piece

```
w_new = w - rate * 2 * (w - 3)
```

We can write the same thing as a rule for the distance from the goal:

```
new distance = (1 - 2 * rate) * old distance
```

**Read aloud:** "the new distance equals one minus two times the rate, times the old distance."

The number in the brackets is the **multiplier**. It tells the whole story:

- between 0 and 1: closer, from the same side
- exactly 0: there in one step
- between -1 and 0: closer, but jumping from side to side
- exactly -1: jumping for ever between two places
- below -1: further away each time

## The derivation

Where is the limit, for any valley?

1. Near its bottom, every smooth valley looks like `(b/2) * distance^2`, where **b** is the bending, the second derivative.
2. Its slope is `b * distance`.
3. One step: `new distance = distance - rate * b * distance`.
4. Take out the common part: `(1 - rate * b) * distance`.
5. It comes closer only if the multiplier is between -1 and 1. The critical side is -1: `1 - rate*b > -1`.
6. Move the terms: `rate * b < 2`, so **`rate < 2 / b`**.

For our valley, b = 2, so the limit is **1**. For a steep one with b = 50 it is **0.04**. Steeper bending needs a smaller rate. With many weights, the steepest direction sets the limit for all.

## Walkthrough with numbers

**Rate 0.01**, multiplier 0.98. Weights: 0, 0.06, 0.12, 0.18, 0.23, 0.29. Safe, but after 20 steps it is still **2** away from the goal.

**Rate 0.1**, multiplier 0.8. Weights: 0, 0.6, 1.08, 1.46, 1.77, 2.02. After 20 steps the distance is **0.035**.

**Rate 0.5**, multiplier 0. Weights: 0, 3, 3, 3. It arrives in **one step**. This is possible only because the valley is a perfect parabola.

**Rate 0.9**, multiplier -0.8. Weights: 0, 5.4, 1.08, 4.54, 1.77, 3.98. It jumps over the goal each time, but lands nearer each time. After 20 steps the distance is 0.035, the same as with 0.1.

**Rate 1.0**, multiplier -1. Weights: 0, 6, 0, 6, 0, 6. It never comes closer.

**Rate 1.1**, multiplier -1.2. Weights: 0, 6.6, -1.32, 8.18, -3.22, 10.46. Each jump is larger. After 20 steps it is **115** away.

### Reading the cost while you train

You will rarely know the bending. But the list of costs tells you a lot:

- falls evenly and very slowly: the rate is too **small**
- falls quickly, then more slowly: **good**
- falls quickly and then stays at a poor level, or jumps up and down: somewhat too **large**
- grows, or becomes "nan": far too **large**

### The rate finder

Start with a tiny rate, multiply it after every step, and watch the cost. Here it is multiplied by 3 each time.

- 0.001: cost 9
- 0.003: 8.96
- 0.009: 8.86
- 0.027: 8.54
- 0.081: 7.64
- 0.243: 5.37
- 0.729: 1.42

At first nothing happens. From about 0.08 the cost falls quickly. Go on far enough and it would explode. Choose a rate from the part where the cost falls fastest, some distance before the explosion. For real networks this test takes a few hundred small batches.

### Where to begin

Common first values are 0.001 for Adam and 0.1 or 0.01 for plain gradient descent on scaled data. Then try 3 times more and 3 times less. Search in multiples, not in equal steps. The way from 0.001 to 0.01 is as important as the way from 0.01 to 0.1.

## The code

```python
def path(rate, steps, w=0.0):
    out = [w]
    for _ in range(steps):
        w = w - rate * 2 * (w - 3)
        out.append(w)
    return out
```

## What the sighted picture shows

Three U-shaped curves. In the first, tiny arrows hardly leave the starting place. In the second, a few good arrows reach the bottom. In the third, the arrows jump from wall to wall and climb higher each time, out of the valley.

## When it goes wrong

- **"nan" in the cost.** Divide the rate by 10. If that helps, the rate was the reason. If not, look for a log of 0 or a division by 0.
- **The inputs are not scaled.** One column in thousands and another in fractions give very different bending, so no single rate suits both. Scale first.
- **The batch size changed, but the rate did not.** With other batch sizes, test the rate again.
- **A rate from another project is copied.** The right value depends on the model, the data, the optimiser and the batch size.

## The most important line

```python
w = w - rate * 2 * (w - 3)
```

The same slope, and six different fates. Only `rate` was changed.

## Mental model to keep

### As a picture

You are adjusting the water of a shower. Tiny turns of the tap: you stand there for ten minutes until it is warm. Huge turns: freezing, boiling, freezing, boiling. Sensible turns: a little too cold, then good.

### As a rule, without a picture

Each step multiplies the distance by 1 - rate times bending. Keep the rate below 2 divided by the bending. Search in multiples of 3 or 10.

## If you get confused, explore it by touch

Place a coin on a table as the goal and put your hand 30 centimetres away. Move by a fixed share of the remaining distance: half of it, then half of the rest. Now try one and a half times the distance: you pass the coin and end on the other side, nearer. With twice the distance, you jump between two places for ever.

## Check yourself

1. The bending is 10. What is the largest rate that still comes closer?
2. With bending 10 and rate 0.25, what is the multiplier, and what happens?
3. The cost falls steadily but very slowly. What do you try?

### Answers

1. It must be below 2 divided by 10 = 0.2.
2. 1 - 2.5 = -1.5. It jumps further away each time.
3. A larger rate, for example 3 times as large.

## Try next

- [Learning rate schedules](04-learning-rate-schedules.md)
