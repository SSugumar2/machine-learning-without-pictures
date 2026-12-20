# RMSprop

- **Category**: Gradient descent and optimisers
- **Graphs used**: none. The steps are given as lists.
- **Prerequisites**: [AdaGrad and AdaDelta](06-adagrad-and-adadelta.md)
- **Code file**: [07-rmsprop.py](../code/05-gradient-descent-and-optimisers/07-rmsprop.py)

## The idea in plain words

AdaGrad divides each slope by the size of all the slopes it has ever seen. It never forgets, so its steps shrink until nothing moves.

RMSprop changes one thing: **it forgets**. It keeps a fading average of the squared slopes, so only the recent ones count. The steps adapt to the present ground and not to the distant past.

The name means "root mean square propagation": the square root of the mean of the squares.

## The example we will use

One weight whose slope is 10 for 20 steps, and then 0.1 for 60 steps. First the ground is steep, then nearly level. The learning rate is 0.01 and the memory is 0.9.

## The equation, piece by piece

```
average = memory * average + (1 - memory) * slope^2
w       = w - rate * slope / (square root of average + tiny)
```

**Read aloud:** "the average is the memory times the old average, plus one minus the memory, times the squared slope. Then w moves by the rate times the slope, divided by the root of the average."

- **memory**, often written rho or beta, says how much of the old average stays. 0.9 is usual.
- **(1 - memory)** is the weight of the newest slope: 0.1.
- The average is kept separately for every weight.

LaTeX: `s \leftarrow \rho s + (1 - \rho) g^2, \quad \theta \leftarrow \theta - \eta \frac{g}{\sqrt{s} + \epsilon}`

## The derivation

### What does the fading average contain?

1. The newest squared slope has the weight 0.1.
2. The one before it was multiplied by 0.9 once more: 0.09.
3. The one before that: 0.081.
4. In general, k steps ago: **`0.1 * 0.9^k`**. Ten steps ago it is 0.0349, and twenty steps ago 0.0122.
5. After about 6.6 steps, the weight has fallen to half.

So with a memory of 0.9, it remembers roughly the last 10 steps. With 0.99, roughly the last 100.

### How long are the steps?

1. Let the slope be g for a long time. The average settles at `g^2`.
2. Its root is the size of g.
3. The step is `rate * g / |g|`, which is **the rate itself**, in the direction of g.

So the learning rate in RMSprop has a simple meaning: it is about **how far each weight moves per step**.

## Walkthrough with numbers

### The first steps, slope 10

- Step 1: average 0.9 times 0, plus 0.1 times 100 = **10**. Root 3.16. Step: 0.01 times 10 / 3.16 = **0.0316**.
- Step 2: average 9 + 10 = **19**. Step **0.0229**.
- Step 3: average **27.1**. Step **0.0192**.
- Step 4: average **34.39**. Step **0.0171**.

The steps go towards 0.01, the learning rate. The first ones are too large, because the average starts at 0 and needs time to grow. Adam repairs this.

After 60 steps, the step is 0.01 for a slope of 10, and also 0.01 for a slope of 0.1.

### The slope changes

How to read this table: each row is one moment, and the columns compare the steps of the two methods. The first row says: at step 20, still on steep ground, RMSprop moves 0.01067 and AdaGrad 0.002236.

| step | RMSprop | AdaGrad |
|---|---|---|
| 20, last with slope 10 | 0.01067 | 0.002236 |
| 21, first with slope 0.1 | 0.00011 | 0.000022 |
| 40 | 0.00031 | 0.000022 |
| 80 | 0.00244 | 0.000022 |

When the ground becomes level, both take tiny steps at first. Then RMSprop slowly forgets the steep part, and its steps grow again. AdaGrad stays stuck, because its total still contains the large slopes.

### In the ravine

On `x^2 + 25y^2` from (10, 1) with rate 0.1, the first places are (9.684, 0.684), (9.458, 0.499) and (9.271, 0.369).

Look at the first step: x fell by 0.316, and y also fell by 0.316. The slope along y was 50 and along x only 20, but both got the same step. y does not jump across to the other wall, and x is not left behind.

## The code

```python
import math


def rmsprop(gradients, rate=0.01, memory=0.9, tiny=1e-8):
    average, steps = 0.0, []
    for g in gradients:
        average = memory * average + (1 - memory) * g * g
        steps.append(rate * g / (math.sqrt(average) + tiny))
    return steps
```

In Keras the memory is called `rho`, and the default is 0.9. In PyTorch it is called `alpha`, and the default is 0.99. So the same name, RMSprop, can behave differently in the two libraries.

## What the sighted picture shows

The contour map with long rings again. Plain descent goes zigzag. RMSprop goes in a nearly smooth curve, first diagonally towards the bottom of the ravine, and then along it.

## When it goes wrong

- **It trembles around the goal.** The steps have about the size of the learning rate, even when the slope is tiny. Let the rate fall with a schedule.
- **The first steps are too large.** Use a warm-up, or Adam.
- **`tiny` is too small for rarely used weights.** If the average is nearly 0, a sudden slope is divided by almost nothing, and the weight jumps. A larger `tiny`, such as 0.001, helps.

## The most important line

```python
average = memory * average + (1 - memory) * g * g
```

AdaGrad had `total += g * g` here. The forgetting is the whole difference.

## Mental model to keep

### As a picture

Your hearing in a loud street. After a while you no longer notice the noise, and you can follow a voice. When you enter a quiet room, you hear nothing for a moment, and then your ears adapt and even a clock becomes audible. RMSprop adjusts its loudness to the last few moments in the same way. AdaGrad would stay deaf for ever after one loud bang.

### As a rule, without a picture

Divide the slope by the root of the fading average of its squares. The step becomes about as large as the learning rate. The memory decides how long the past counts: about 1 / (1 - memory) steps.

## If you get confused, explore it by touch

Hold one hand in cold water and the other in warm water for a minute. Then put both in the same bowl of lukewarm water. One hand feels warmth and the other cold. Each judges by its own recent past, as each weight does here.

## Check yourself

1. The old average is 4, the memory is 0.9, and the new slope is 3. What is the new average?
2. With rate 0.01, how large is the step in question 1?
3. About how long are the steps when the slope has been steady for a long time?

### Answers

1. 0.9 times 4, plus 0.1 times 9 = 4.5.
2. 0.01 times 3, divided by the root of 4.5 = 0.0141.
3. About as long as the learning rate.

## Try next

- [Adam](08-adam.md)
