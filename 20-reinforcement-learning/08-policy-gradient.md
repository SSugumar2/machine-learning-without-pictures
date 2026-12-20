# Policy gradient

- **Category**: Reinforcement learning
- **Graphs used**: none.
- **Prerequisites**: [Output activations](../13-neural-network-basics/05-output-activations.md), [Explore or exploit](02-explore-or-exploit.md)
- **Code file**: [08-policy-gradient.py](../code/20-reinforcement-learning/08-policy-gradient.py)

## The idea in plain words

Instead of learning scores and picking the best, a **policy gradient** method learns the **policy itself**: the chance of each action, from a softmax. It then makes actions that led to high returns more likely, and those that led to low returns less likely.

**REINFORCE**: after each trip, move the policy's numbers in the direction that raises the log chance of the action taken, scaled by the return.

A **baseline**: subtract a typical return before scaling. Then only better-than-usual actions are made more likely. The average step stays the same, but it wobbles much less.

## The example we will use

Two actions, with average rewards **1 and 3**, plus random noise. The policy's two numbers theta start at 0, so each action has chance **0.5, 0.5**.

## The equation, piece by piece

```
chances = softmax(theta)
step = rate * (G - b) * gradient of ln chance(action taken)
for softmax: gradient of ln chance(a) = one-hot(a) - chances
```

- **G**: the return. **b**: the baseline.

## The derivation

### The policy gradient

We want to raise J = average return = sum over actions of chance(a) times R(a).

1. Its slope: sum of R(a) times the slope of chance(a).
2. Use the identity slope of p = p times slope of ln p.
3. So slope of J = sum of chance(a) R(a) slope of ln chance(a): an **average over actions taken**.
4. One sampled action gives an estimate: R(a) times slope of ln chance(a).

### Why the baseline does not change the average

Sum over a of chance(a) times slope of ln chance(a) = slope of sum of chance(a) = slope of 1 = 0. So subtracting any b that does not depend on the action changes nothing on average.

### The softmax slope

ln chance(a) = theta_a - ln(sum of e^theta). Its slope with respect to theta_j is 1 if j = a, minus chance(j).

## Walkthrough with numbers

### One step

Chances 0.5, 0.5. The agent takes action 2 and gets return 3.

- Slope of ln chance(action 2): **-0.5, 0.5**. The nudge test agrees.
- REINFORCE step with rate 0.1: theta becomes **-0.15, 0.15**.
- With baseline 2: **-0.05, 0.05**. A smaller step, because 3 is only 1 better than usual.

### The baseline's effect on wobble

20,000 one-sample estimates of the step for theta 2, at the start:

- Without baseline: average **0.5**, spread **1.118**
- With baseline 2: average **0.5**, spread **0.498**

The same direction on average, with less than half the wobble.

### Training

Chance of the better action after 50, 150 and 300 steps, rate 0.05:

- No baseline: **0.829, 0.948, 0.98**
- With a running-average baseline: **0.889, 0.977, 0.992**

## The code

```python
def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def train(baseline, steps=300, rate=0.05):
    th, avg, probs = np.zeros(2), 0.0, []
    for _ in range(steps):
        pr = softmax(th)
        a = int(rng.choice(2, p=pr))
        g = REWARD[a] + rng.normal(0, 1)
        b = avg if baseline else 0.0
        th = th + rate * (g - b) * (np.eye(2)[a] - pr)
        avg += 0.05 * (g - avg)
        probs.append(pr[1])
    return probs
```

## What the sighted picture shows

A curve of the chance of the better action climbing towards 1, the baseline curve climbing faster and more smoothly.

## When it goes wrong

- **High wobble** without a baseline: slow, noisy learning.
- **Steps too large:** the policy jumps to a bad place and cannot recover. See PPO in [Actor-critic family](09-actor-critic-family.md).
- **Waiting for whole trips** to get returns.

## The most important line

```python
th = th + rate * (g - b) * (np.eye(2)[a] - pr)
```

Make the action taken more likely in proportion to how much better than usual it did.

## Mental model to keep

### As a picture

A cook adjusting a recipe by taste: each time a dish turns out better than usual, she leans a little more towards what she did; worse than usual, a little away.

### As a rule, without a picture

Step = rate times (return - baseline) times (one-hot(action) - chances). The baseline does not change the average, only the wobble.

## If you get confused, explore it by touch

Two piles of beads for two choices. After each try, move beads to the pile of the choice you made if the result beat your usual result, and away from it if it fell short.

## Check yourself

1. Chances 0.5, 0.5, action 1 taken. What is the slope of ln chance for theta 1?
2. Why can any baseline be subtracted?
3. What does the baseline reduce?

### Answers

1. 1 - 0.5 = 0.5.
2. On average its contribution is zero, because the chances always add to 1.
3. The wobble, or spread, of the step estimates.

## Try next

- [Actor-critic family](09-actor-critic-family.md)
