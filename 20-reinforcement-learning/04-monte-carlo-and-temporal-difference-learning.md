# Monte Carlo and temporal difference learning

- **Category**: Reinforcement learning
- **Graphs used**: a corridor of rooms, named A to E.
- **Prerequisites**: [Value functions and the Bellman equation](03-value-functions-and-the-bellman-equation.md)
- **Code file**: [04-monte-carlo-and-temporal-difference-learning.py](../code/20-reinforcement-learning/04-monte-carlo-and-temporal-difference-learning.py)

## The idea in plain words

When the rules of the world are unknown, values must be learned from trips.

- **Monte Carlo:** wait until the trip ends, then move each visited room's value towards the actual return.
- **Temporal difference**, TD(0): after every single step, move the room's value towards the reward plus the next room's current value. It learns from a guess of a guess, without waiting.

## The example we will use

A corridor of five rooms in a row: **A, B, C, D, E**, from left to right. Each trip starts in C. Each step goes left or right at random. Leaving past E, on the right, gives a reward of **1**; leaving past A, on the left, gives **0**. No discount.

The true values: the chance of leaving on the right, **1/6, 2/6, 3/6, 4/6, 5/6** for A to E: 0.167, 0.333, 0.5, 0.667, 0.833.

All values start at 0.5. Step size alpha 0.5.

## The equation, piece by piece

```
Monte Carlo:  V(s) = V(s) + alpha * (G - V(s))
TD(0):        V(s) = V(s) + alpha * (r + gamma * V(next) - V(s))
```

- **G**: the return actually received from s to the end.
- **r + gamma V(next)**: the TD target. The difference from V(s) is the **TD error**.

## The derivation

Both rules move V(s) a share alpha of the way towards a target. For Monte Carlo, the target is a real return, whose average is the true value: no bias, but it wobbles a lot, since it depends on every later random step. For TD, the target uses only one real step and then the current guess: less wobble, but biased while the guesses are wrong. By the Bellman equation, the target and V(s) agree once the values are right.

## Walkthrough with numbers

### Three trips

1. C, D, E, leave right.
2. C, B, A, leave left.
3. C, D, C, D, E, leave right.

### After trip 1

- Monte Carlo: C, D and E each move halfway to the return 1: **0.75**. A and B stay 0.5.
- TD: C's target is V(D) = 0.5, so C stays **0.5**. D's target is V(E) = 0.5: stays. E's target is 1: becomes **0.75**. Only the last room learned.

### After all three

Values for A to E:

- Monte Carlo: **0.25, 0.25, 0.8438, 0.9375, 0.875**
- TD: **0.25, 0.5, 0.5, 0.625, 0.875**

TD changed less, spreading news one room per trip.

### After 300 random trips, alpha 0.05

The average squared error from the true values: Monte Carlo **0.0312**, TD **0.0011**. Here TD learned much more accurately, thanks to its steadier targets.

## The code

```python
def mc(episodes, alpha=0.5):
    V = {k: 0.5 for k in ROOMS}
    for ep in episodes:
        g = 1.0 if ep[-1] == "right" else 0.0
        for s in ep[:-1]:
            V[s] += alpha * (g - V[s])
    return V


def td(episodes, alpha=0.5):
    V = {k: 0.5 for k in ROOMS}
    for ep in episodes:
        for s, nxt in zip(ep[:-1], ep[1:]):
            if nxt in ("left", "right"):
                target = 1.0 if nxt == "right" else 0.0
            else:
                target = V[nxt]
            V[s] += alpha * (target - V[s])
    return V
```

## What the sighted picture shows

A line chart of error against trips, TD dropping faster and lower than Monte Carlo. A row of five boxes with values, filling in from right to left.

## When it goes wrong

- **Monte Carlo** needs trips that end, and wobbles with long trips.
- **TD** can be biased by bad early guesses.
- **Step size** too large: values jump around; too small: slow.

## The most important line

```python
V[s] += alpha * (target - V[s])
```

Move a little towards the target. The two methods differ only in what the target is.

## Mental model to keep

### As a picture

Guessing your arrival time on a drive. Monte Carlo: only after you arrive, correct every earlier guess. TD: at each town, correct the previous guess using your new guess from here.

### As a rule, without a picture

Monte Carlo target: the real return. TD target: r + gamma V(next). Update: V += alpha times (target - V).

## If you get confused, explore it by touch

Five cups in a row, each holding half its beads. After each trip, move beads in the visited cups: Monte Carlo moves all at the end, TD moves one cup at each step.

## Check yourself

1. V(s) 0.5, return 1, alpha 0.1. What is the Monte Carlo update?
2. V(s) 0.5, reward 0, V(next) 0.6, alpha 0.1, no discount. What is the TD update?
3. Which method can learn before the trip ends?

### Answers

1. 0.55.
2. 0.51.
3. TD.

## Try next

- [Q-learning](05-q-learning.md)
