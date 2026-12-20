# Adam

- **Category**: Gradient descent and optimisers
- **Graphs used**: none. The whole trace is given as numbers.
- **Prerequisites**: [Momentum](05-momentum.md), [RMSprop](07-rmsprop.md)
- **Code file**: [08-adam.py](../code/05-gradient-descent-and-optimisers/08-adam.py)

## The idea in plain words

Adam joins two ideas that you already know:

- From **momentum**: remember the recent slopes, for a steady direction.
- From **RMSprop**: remember the recent squared slopes, for a suitable step size for each weight.

Then it adds a small repair for the first steps, when both memories are still empty. It is the most used optimiser in deep learning, because it works well with its default settings. The name stands for "adaptive moment estimation".

## The example we will use

One weight, `cost = (w - 3)^2`, starting at w = 0, with a learning rate of 0.1. We will follow three complete steps.

## The equation, piece by piece

```
m      = b1 * m + (1 - b1) * slope
v      = b2 * v + (1 - b2) * slope^2
m_fair = m / (1 - b1^t)
v_fair = v / (1 - b2^t)
w      = w - rate * m_fair / (square root of v_fair + tiny)
```

**Read aloud,** line by line:

1. "m is the fading average of the slopes."
2. "v is the fading average of the squared slopes."
3. "m fair is m, divided by one minus b 1 to the power t."
4. "v fair is the same for v, with b 2."
5. "w moves by the rate times m fair, divided by the root of v fair."

- **b1** = 0.9: the memory for the direction, about 10 steps.
- **b2** = 0.999: the memory for the size, about 1000 steps.
- **t** is the number of the step, beginning with 1.
- **tiny** prevents a division by 0.

In books the fair versions are written with a hat, so m hat and v hat. The betas are the Greek letter beta with a small 1 and 2.

LaTeX: `\theta \leftarrow \theta - \eta \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}`

## The derivation

### Why is the repair needed?

1. m starts at 0. Let the slope always be g.
2. After step 1: `m = 0.1 * g`. Only a tenth of the truth.
3. After step 2: `0.9 * 0.1*g + 0.1*g = 0.19 * g`.
4. After step 3: `0.271 * g`.
5. The pattern is `(1 - 0.9^t) * g`. Check: 1 - 0.81 = 0.19, and 1 - 0.729 = 0.271.
6. So we divide by exactly this: `m / (1 - 0.9^t) = g`. **Now the average is right from the first step.**

The repair for v works in the same way. The factors for m are 10, 5.263, 3.69 at steps 1, 2 and 3. At step 10 it is 1.535, and at step 50 only 1.005. For v they are 1000 at step 1, 500.3 at step 2, and still 1.6 at step 1000.

Without the repair, the first step here would be 0.3162 in place of 0.1: more than 3 times too long.

### How long is a step?

1. At step 1, m_fair is g and the root of v_fair is the size of g.
2. So the step is `rate * g / |g|`: **exactly the rate**.

It is 0.1 for a slope of 1000, and also 0.1 for a slope of 6 or of 0.001. Later steps are mostly about as long or shorter. If the slope keeps changing its sign, m becomes small while v stays large, and so the step becomes small. For a slope of 5, -5, 5, -5 and so on, the step at step 50 is only about 0.005. **Adam moves boldly when the slopes agree, and carefully when they do not.**

## Walkthrough with numbers

### Step 1, w = 0

- Slope: 2 times (0 - 3) = **-6**
- m: 0.9 times 0, plus 0.1 times -6 = **-0.6**
- v: 0.999 times 0, plus 0.001 times 36 = **0.036**
- m_fair: -0.6 divided by 0.1 = **-6**
- v_fair: 0.036 divided by 0.001 = **36**
- w: 0 - 0.1 times -6 / 6 = **0.1**

### Step 2, w = 0.1

- Slope: **-5.8**
- m: 0.9 times -0.6, plus 0.1 times -5.8 = **-1.12**
- v: **0.0696**
- m_fair: -1.12 divided by 0.19 = **-5.8947**
- v_fair: **34.8194**, with root 5.9
- w: 0.1 + 0.1 times 5.8947 / 5.9 = **0.1999**

### Step 3, w = 0.1999

- Slope: **-5.6002**
- m: **-1.568**
- v: **0.1009**
- m_fair: **-5.7861**
- v_fair: **33.6659**
- w: **0.2996**

Each step is almost exactly 0.1 long.

### Later

- step 10: 0.986
- step 20: 1.881
- step 30: 2.580
- step 40: 3.008
- step 50: 3.169. It has passed the goal, because of its momentum.
- step 100: 2.981
- step 200: 3.000

The highest point was 3.177. Then it swings back and settles.

Plain gradient descent with the same rate reached 2.996 after 30 steps. In this one simple valley, Adam is slower. Its strength shows when there are millions of weights with very different slopes.

## The code

```python
import math


def adam(slope, w, steps, rate=0.1, b1=0.9, b2=0.999, tiny=1e-8):
    m, v, rows = 0.0, 0.0, []
    for t in range(1, steps + 1):
        g = slope(w)
        m = b1 * m + (1 - b1) * g           # memory of the slopes
        v = b2 * v + (1 - b2) * g * g       # memory of their squares
        m_fair = m / (1 - b1 ** t)          # repair the cold start
        v_fair = v / (1 - b2 ** t)
        w = w - rate * m_fair / (math.sqrt(v_fair) + tiny)
        rows.append((g, m, v, m_fair, v_fair, w))
    return rows
```

The usual defaults in libraries: rate 0.001, b1 0.9, b2 0.999. The `tiny` value differs: 0.00000001 in PyTorch and 0.0000001 in Keras.

## What the sighted picture shows

Often an animation with several balls on one surface. Momentum shoots ahead and swings back. RMSprop and Adam go directly towards the goal at a steady speed, and Adam's path is the smoother one of the two.

## When it goes wrong

- **The cost jumps from time to time, late in the training.** Adam's steps do not shrink by themselves. Use a schedule.
- **Good on the training data, worse on new data.** For some image tasks, SGD with momentum ends with a better result. Test both.
- **Weight decay does not do what you expect.** In plain Adam it is mixed into the slopes. Use AdamW, which is explained in the next walkthrough.
- **The learning rate of SGD was kept.** 0.1 is normal for SGD, but usually far too large for Adam. Start with 0.001.

## The most important line

```python
w = w - rate * m_fair / (math.sqrt(v_fair) + tiny)
```

Above the line: where do the recent slopes point? Below the line: how large are they usually?

## Mental model to keep

### As a picture

A careful driver in an unknown town. One passenger remembers the direction of the last few turns and says "mostly north". Another remembers how rough the roads have been and says "you can drive at normal speed". If the first one says "north, south, north, south, I am not sure", the driver goes slowly. At the very start neither has seen anything yet, so their first words are given more weight.

### As a rule, without a picture

Average slope divided by usual size of the slope, times the rate. Repair both averages in the first steps. Each weight moves by about the rate, and less if its slopes disagree.

## If you get confused, explore it by touch

Keep two cups for one weight. In the first, put a bean on the left or on the right side for each slope, as the direction memory. In the second, put one bean for each slope, whatever its sign, as the size memory. Compare them: if all the beans of the first cup lie on one side, take a full step. If they are equally shared, hardly move.

## Check yourself

1. The first slope is 2, with b1 = 0.9. What are m and m_fair after step 1?
2. The rate is 0.001. About how far does a weight move in the first step, if its slope is 500?
3. Why is b2 larger than b1?

### Answers

1. m is 0.2, and m_fair is 2.
2. 0.001. The size of the slope does not matter.
3. The usual size of the slopes should be a calm, long-term value. The direction should react more quickly.

## Try next

- [The Adam family](09-the-adam-family.md)
