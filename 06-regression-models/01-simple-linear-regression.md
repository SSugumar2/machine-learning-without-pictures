# Simple linear regression

- **Category**: Regression
- **Graphs used**: two. In the first, x is km and y is rupees. In the second, x is the slope m and y is the cost.
- **Prerequisites**: [The graph picture in your mind](../00-foundations/02-the-graph-picture-in-your-mind.md), for the axes, the origin and coordinates
- **Code file**: [01-simple-linear-regression.py](../code/06-regression-models/01-simple-linear-regression.py)

## The idea in plain words

We have some past examples. Each example has one number we know, called **x**, and one number we want to predict, called **y**. Linear regression finds one straight line that passes as close as possible to all the examples. Then, for a new x, the y value of the line at that x is our prediction.

"Straight line" has an exact meaning that needs no picture: **every time x grows by 1, y changes by the same amount.** Never more, never less. That one fact is the whole line.

## The example we will use

You are sitting in an auto-rickshaw with a talking meter. When you sit down, before the auto moves, the meter says 30 rupees. After that, it adds 15 rupees for every km.

- After 0 km, the meter says 30.
- After 1 km, it says 45.
- After 2 km, it says 60.
- After 3 km, it says 75.
- After 4 km, it says 90.

Real passengers do not always pay exactly what the meter says. Some bargain, some lose time in traffic. Here are four real rides:

- Ride A: 1 km, the passenger paid 40.
- Ride B: 2 km, paid 70.
- Ride C: 3 km, paid 70.
- Ride D: 4 km, paid 90.

Nobody tells the computer the numbers 30 and 15. It gets only these four rides, and it has to find the line by itself. At the end of this walkthrough it will find exactly **15 per km and 30 to start**.

## The equation, piece by piece

```
y_pred = m * x + c
```

**Read aloud:** "y predicted equals m times x, plus c."

Each symbol, with its job and its value in our example:

- **x** is the input: the distance in km.
- **y_pred** is the prediction: the fare the line gives. Textbooks write it as a y with a small pointed roof on top, and say "y hat".
- **y**, without "pred", is the real fare the passenger paid. Keep these two apart: y is what happened, y_pred is what the line says.
- **m** is the **slope**: how much y changes when x grows by 1. Here m = 15 rupees per km.
- **c** is the **intercept**: the value of y when x is 0. Here c = 30 rupees, what the meter says before the auto moves.

Put in x = 3:

```
y_pred = 15 * 3 + 30
       = 45 + 30
       = 75
```

In other books, m is often called w (weight) or beta 1, and c is called b (bias) or beta 0. They are the same two numbers.

For writing it in a paper or notebook, the LaTeX is `\hat{y} = m x + c`.

## The graph, step by step

On this graph, x is the distance in km, and y is the fare in rupees. We give the points of the line y = 15x + 30 from left to right, as the distance grows.

### The starting point: what c is, and where it is

The auto has not moved, so x is 0. The meter already says 30, so y is 30. The coordinates are **(0, 30)**.

This is **c**, the starting fare. Because x is 0, the point is on the y axis. It is 30 above the origin. So c is **the place where the line crosses the y axis**. That is why its name is the intercept.

If the meter started at 0, c would be 0, and the line would start at the origin itself.

### After 1 km

x goes from 0 to 1. y goes from 30 to 45, because the meter adds 15. The coordinates are **(1, 45)**.

### After 2 km

x goes from 1 to 2. y goes from 45 to 60. The coordinates are **(2, 60)**.

### After 3 km

x goes from 2 to 3. y goes from 60 to 75. The coordinates are **(3, 75)**.

### After 4 km

x goes from 3 to 4. y goes from 75 to 90. The coordinates are **(4, 90)**.

### What m is, and where it is

Look at the changes, not the points. Each time x grew by 1, y grew by 15. That change is **m**, the slope. So c is one place on the graph, but m is not a place. It is the **change between one km and the next**, and it is the same all along the line.

### The whole shape

The line starts on the y axis at (0, 30), rises to the right by the same amount for every km, and reaches (4, 90). It is one straight, rising line.

The line also exists between these points. At 2.5 km, y is 67.5, halfway between 60 and 75.

### A common mix-up

After 1 km, x grows by **1**, not by 15. The 15 belongs to y. So the point is (1, 45). The point (15, 30) would mean something else: a ride of 15 km that costs 30 rupees.

## Turn one knob at a time

Think of m and c as two knobs on the meter. We change one, leave the other alone, and see what happens to the line.

### Knob 1: the slope, m, from 15 to 20

c stays at 30. This is a second auto. Its meter also starts at 30, but it adds 20 for every km. Its line is **y = 20x + 30**:

- km 0: **(0, 30)**. The same starting point as the first auto.
- km 1: **(1, 50)**
- km 2: **(2, 70)**
- km 3: **(3, 90)**
- km 4: **(4, 110)**

Now compare the two autos at the same km. The gap is how much more the second auto charges.

- **km 0:** first auto 30, second auto 30. Gap **0**.
- **km 1:** first 45, second 50. Gap **5**.
- **km 2:** first 60, second 70. Gap **10**.
- **km 3:** first 75, second 90. Gap **15**.
- **km 4:** first 90, second 110. Gap **20**.

The gap is 0 at the start, because the slope only matters once the auto moves. Then it grows by 5 for every km, because 20 is 5 more than 15.

**So changing m keeps the starting point (0, 30) where it is, and makes the line rise faster or slower from there.** Sighted people say "the line gets steeper".

### Other values of m

- **m = 0.** The points are (0, 30), (1, 30), (2, 30), (3, 30) and (4, 30). y never changes, so the line is level. Distance makes no difference to the fare.
- **m = -5.** The points are (0, 30), (1, 25), (2, 20), (3, 15) and (4, 10). y drops by 5 for every km, so the line falls to the right.

The sign of m tells you whether the line rises or falls. The size of m tells you how quickly.

### Knob 2: the intercept, c, from 30 to 40

m goes back to 15. This is a third auto. It also adds 15 for every km, but its meter starts at 40. Its line is **y = 15x + 40**:

- km 0: **(0, 40)**. A higher point on the y axis.
- km 1: **(1, 55)**
- km 2: **(2, 70)**
- km 3: **(3, 85)**
- km 4: **(4, 100)**

Compare it with the first auto:

- **km 0:** first auto 30, third auto 40. Gap **10**.
- **km 1:** 45 and 55. Gap **10**.
- **km 2:** 60 and 70. Gap **10**.
- **km 3:** 75 and 85. Gap **10**.
- **km 4:** 90 and 100. Gap **10**.

The gap is the same at every km.

**So changing c moves the whole line up or down by the same amount, and the slant stays the same.** Sighted people say "the line shifts up".

### How to tell which knob was turned

- If the gap is **0 at km 0 and then grows**, the slope m changed.
- If the gap is **the same at every km**, the intercept c changed.

## How wrong is it?

### Putting the four rides on the graph

Each real ride is a single point. We compare it with the point of the line at the same km. We use the line y = 15x + 30.

- **Ride A is at (1, 40).** At km 1 the line is at (1, 45). The ride is 5 rupees **below** the line.
- **Ride B is at (2, 70).** At km 2 the line is at (2, 60). The ride is 10 rupees **above** the line.
- **Ride C is at (3, 70).** At km 3 the line is at (3, 75). The ride is 5 rupees **below** the line.
- **Ride D is at (4, 90).** At km 4 the line is at (4, 90). The ride is exactly **on** the line.

So the line runs between the rides: two are below it, one is above it, and one is on it. No straight line can touch all four.

### Error for one ride

```
error = y_pred - y
```

**Read aloud:** "error equals predicted y minus real y."

A positive error means the line is too high at that ride. A negative error means it is too low.

- Ride A: 45 minus 40 = **5**. Too high by 5.
- Ride B: 60 minus 70 = **-10**. Too low by 10.
- Ride C: 75 minus 70 = **5**. Too high by 5.
- Ride D: 90 minus 90 = **0**. Exact.

Some books subtract the other way round. The signs flip, but the squares below stay the same.

### Why we square

Add the errors as they are: 5 - 10 + 5 + 0 = **0**. That looks like a perfect line, but it is not. The too-high and too-low errors cancelled each other.

Squaring fixes this, because any number times itself is never negative. Squaring also makes a big error count much more: ride B is 2 times as wrong as ride A, but its square is 4 times as large.

- Ride A: 5 times 5 = **25**
- Ride B: -10 times -10 = **100**
- Ride C: 5 times 5 = **25**
- Ride D: 0 times 0 = **0**

### Loss and cost

The **loss** is the wrongness of one ride: 25, 100, 25 and 0. The **cost** is one number for the whole line: the average of the losses. This cost is called **mean squared error**, MSE.

```
cost = (1/n) * sum of (m*x_i + c - y_i)^2, for i = 1 to n
```

**Read aloud:** "cost equals one over n, times the sum, over all rides, of the squared error, where the error is m times x i, plus c, minus y i."

- **n** is the number of rides: 4.
- **i** is the ride number: 1 for A, 2 for B, 3 for C, 4 for D. So x_2 means "the x of ride 2", which is 2 km.
- **sum**, written with the Greek capital letter sigma in textbooks, means: do this for every ride and add the results.

For our line: 25 + 100 + 25 + 0 = 150. Then 150 divided by 4 = **37.5**.

The LaTeX is `J(m, c) = \frac{1}{n} \sum_{i=1}^{n} (m x_i + c - y_i)^2`.

### How good is that?

- **Root mean squared error**: the square root of 37.5 is about **6.12**. This is back in rupees, so we can say the line is typically wrong by about 6 rupees.
- **R squared**: compare with a lazy model that always answers the average fare, 67.5, whatever the distance. Its squared errors add up to 1275. Ours add up to 150. So R squared = 1 - 150 / 1275 = **0.88**. The line removes about 88 percent of the squared error that the lazy model makes.

## How it learns

### The second graph: the cost valley

This is a new graph, and x and y now mean different things. Here **x is the slope m**, and **y is the cost** of using that slope. So every point stands for one whole line. We keep c at 30.

- **(5, 787.5).** With m = 5, the cost is 787.5. A very bad line.
- **(10, 225).** m grows by 5, and the cost falls by 562.5.
- **(15, 37.5).** m grows by 5 again, and the cost falls by 187.5. A smaller fall.
- **(20, 225).** m grows by 5, and now the cost **rises** by 187.5.
- **(25, 787.5).** m grows by 5, and the cost rises by 562.5.

The cost falls quickly, then slowly, then rises slowly, then quickly. From the foundation file, you know this shape: it is a **valley**. Both sides match, and the lowest point is at m = 15.

The lowest point is not at cost 0. It is at 37.5, because no straight line touches all four rides. The best line is the least wrong line, not a perfect one.

### The computer cannot see the valley

We worked out five points, so we know where the lowest one is. The computer does not have this graph. It has one value of m, and it can ask only one question: if I change m a little, does the cost fall or rise, and how quickly?

The answer to that question is the **gradient**.

### The nudge test

Take m = 10. The cost is 225. Increase m a tiny bit, to 10.01. The cost becomes about 224.25.

- The change in cost is about -0.75.
- The nudge was 0.01.
- -0.75 divided by 0.01 is about **-75**.

So at m = 10 the gradient is -75. Read it as: "if m grows by 1 at this steepness, the cost falls by 75."

- The **minus sign** says the cost falls when m grows. So m should increase.
- The **size**, 75, says how quickly the cost changes.

The gradient at each of the five points:

- m = 5: gradient **-150**. The cost falls quickly as m grows. Increase m.
- m = 10: gradient **-75**. The cost falls, but less quickly. Increase m.
- m = 15: gradient **0**. The cost is level here. This is the lowest point.
- m = 20: gradient **75**. The cost rises as m grows. Decrease m.
- m = 25: gradient **150**. The cost rises quickly. Decrease m.

### The update rule

```
m_new = m - rate * gradient_m
c_new = c - rate * gradient_c
```

**Read aloud:** "new m equals old m, minus the learning rate times the gradient for m." The same for c.

- **Why minus?** The gradient tells us which way the cost rises. We want it to fall, so we go the opposite way. If the gradient is -75, subtracting it makes m bigger, which is right.
- **rate**, the learning rate, decides how big a step to take. Textbooks write it as the Greek letter alpha or eta. We use 0.05.

With two knobs there are two gradients. The gradient for m says how the cost changes when only m is nudged. The gradient for c says the same for c. We work out both first, and then change both knobs in the same step.

## The derivation

Here we get the gradient formula and the exact formula, one change per line. Each line says what was done and why.

### Part 1: the gradient for one ride

1. Start with the loss of one ride: `loss = error^2`.
2. The error is `error = m*x + c - y`.
3. **What happens to the error if we nudge m?** If m grows by 1, then m times x grows by x. c and y do not change. So the error changes by **x** for each unit of m.
4. **What happens to the error if we nudge c?** If c grows by 1, the error grows by **1**.
5. **What happens to the loss if we nudge the error?** Let the error grow by a tiny amount d.
   - The new loss is `(error + d)^2`.
   - Multiply it out: `error^2 + 2*error*d + d^2`.
   - Take away the old loss, error^2. The change is `2*error*d + d^2`.
   - Divide by the nudge, d: `2*error + d`.
   - d is as tiny as we like, so it disappears. What is left is **2 times error**.
6. **Join the two effects.** m changes the error, and the error changes the loss. When one change causes another, we multiply them. This is the **chain rule**.
   - For m: 2 times error, times x.
   - For c: 2 times error, times 1.

### Part 2: the gradient for all rides

7. The cost is the average of the losses, so its gradient is the average of the gradients:

```
gradient_m = (2/n) * sum of (error_i * x_i)
gradient_c = (2/n) * sum of (error_i)
```

**Read aloud:** "the gradient for m equals two over n, times the sum, over all rides, of the error times x. The gradient for c is the same, without the x."

8. **What the x means.** A ride far from km 0 has a large x, so it pulls harder on the slope. We saw why with the second auto: changing m by 5 moved the fare by only 5 at km 1, but by 20 at km 4.
9. **Check at m = 10, c = 30.** The line gives 40, 50, 60 and 70. The errors are 0, -20, -10 and -20.
   - Each error times its km: 0, -40, -30 and -80. They add up to -150.
   - 2 divided by 4, times -150 = **-75**. The nudge test gave the same answer.

LaTeX: `\frac{\partial J}{\partial m} = \frac{2}{n} \sum_{i=1}^{n} (m x_i + c - y_i) x_i`.

### Part 3: the exact formula, with no steps at all

At the lowest point of the valley, both gradients are 0. For a straight line we can solve that directly.

10. Set the gradient for c to 0: the errors must add up to 0.
11. Write the errors out: m times the sum of x, plus n times c, minus the sum of y, equals 0.
12. Divide everything by n. A sum divided by n is an average: `m * mean_x + c - mean_y = 0`.
13. Move things across to leave c alone: **`c = mean_y - m * mean_x`**.
14. Put this c back into the error: `error = m*(x - mean_x) - (y - mean_y)`. So we only need to know how far each x and each y is from its own average.
15. Set the gradient for m to 0: the sum of error times x must be 0. The errors already add up to 0, so we may use (x - mean_x) in place of x without changing the sum.
16. Put in the error from line 14:
    `m * sum of (x - mean_x)^2 - sum of (x - mean_x)*(y - mean_y) = 0`.
17. Leave m alone:

```
m = sum of (x_i - mean_x)*(y_i - mean_y) / sum of (x_i - mean_x)^2
c = mean_y - m * mean_x
```

**In words:** the top asks, "when x is above its average, is y above its average too, and by how much?" The bottom asks, "how spread out are the x values?" The slope is the first divided by the second.

## Walkthrough with numbers

### Method 1: the exact formula

Average km: (1 + 2 + 3 + 4) divided by 4 = **2.5**. Average fare: (40 + 70 + 70 + 90) divided by 4 = **67.5**.

Now each ride, measured from the averages:

- **Ride A.** km: 1 - 2.5 = -1.5. Fare: 40 - 67.5 = -27.5. Multiply the two: 41.25. Square the km part: 2.25.
- **Ride B.** km: -0.5. Fare: 2.5. Product: -1.25. Square: 0.25.
- **Ride C.** km: 0.5. Fare: 2.5. Product: 1.25. Square: 0.25.
- **Ride D.** km: 1.5. Fare: 22.5. Product: 33.75. Square: 2.25.

Add them up:

- Products: 41.25 - 1.25 + 1.25 + 33.75 = **75**.
- Squares: 2.25 + 0.25 + 0.25 + 2.25 = **5**.

Then:

- m = 75 divided by 5 = **15**.
- c = 67.5 - 15 times 2.5 = 67.5 - 37.5 = **30**.

The computer has found the meter: 15 per km, 30 to start.

### Method 2: gradient descent

Start knowing nothing: m = 0 and c = 0. This line is level and lies on the x axis. It says every ride is free. The learning rate is 0.05.

**Step 1.**

- Ride A: the line says 0, paid 40. Error -40. Times km 1: -40.
- Ride B: says 0, paid 70. Error -70. Times km 2: -140.
- Ride C: says 0, paid 70. Error -70. Times km 3: -210.
- Ride D: says 0, paid 90. Error -90. Times km 4: -360.
- Cost: **4875**. Every error is negative: the line is too low everywhere.
- Gradient for m: the last numbers add up to -750. Times 2, divided by 4: **-375**.
- Gradient for c: the errors add up to -270. Times 2, divided by 4: **-135**.
- New m: 0 - 0.05 times -375 = **18.75**.
- New c: 0 - 0.05 times -135 = **6.75**.

One step took the line from level to rising 18.75 for every km.

**Step 2.**

- Ride A: the line says 25.5, paid 40. Error -14.5. Times km: -14.5.
- Ride B: says 44.25, paid 70. Error -25.75. Times km: -51.5.
- Ride C: says 63, paid 70. Error -7. Times km: -21.
- Ride D: says 81.75, paid 90. Error -8.25. Times km: -33.
- Cost: about **247.59**, down from 4875.
- Gradient for m: the sum is -120, so **-60**.
- Gradient for c: the sum is -55.5, so **-27.75**.
- New m: 18.75 + 3 = **21.75**.
- New c: 6.75 + 1.3875 = **8.1375**.

Every later step does the same thing.

**How to read this table:** each row is one moment. The first column says how many steps have been taken. The next two say where the knobs are. The last says how wrong the line is. For example, the row for 2 steps reads: after 2 steps, m is 21.75, c is 8.14, and the cost is 119.33.

| steps taken | m | c | cost |
|---|---|---|---|
| 0 | 0 | 0 | 4875 |
| 1 | 18.75 | 6.75 | 247.59 |
| 2 | 21.75 | 8.14 | 119.33 |
| 3 | 22.15 | 8.64 | 113.58 |
| 10 | 21.53 | 10.81 | 99.02 |
| 50 | 18.57 | 19.50 | 55.91 |
| 100 | 16.68 | 25.06 | 41.57 |
| 200 | 15.37 | 28.91 | 37.70 |
| 500 | 15.00 | 29.99 | 37.50 |

**What happened.** m went past 15, up to 22.15, and then came slowly back. Why? At the start c was far too small. The line was too low everywhere, and a large m was the quickest way to lift it. As c slowly grew towards 30, the line no longer needed such a steep slope, so m came back down to 15. The two knobs were helping each other.

Both methods end at the same place: **m = 15, c = 30, cost 37.5**.

## The code

```python
def predict(x, m, c):
    return m * x + c


def gradient(xs, ys, m, c):
    sum_error_x = 0
    sum_error = 0
    for x, y in zip(xs, ys):
        error = predict(x, m, c) - y
        sum_error_x += error * x
        sum_error += error
    n = len(xs)
    return 2 * sum_error_x / n, 2 * sum_error / n


def fit_gradient_descent(xs, ys, rate=0.05, steps=1000):
    m, c = 0.0, 0.0
    for _ in range(steps):
        grad_m, grad_c = gradient(xs, ys, m, c)
        m = m - rate * grad_m
        c = c - rate * grad_c
    return m, c


def fit_formula(xs, ys):
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    top = 0
    bottom = 0
    for x, y in zip(xs, ys):
        top += (x - mean_x) * (y - mean_y)
        bottom += (x - mean_x) ** 2
    if bottom == 0:
        raise ValueError("every x is the same, so no slope can be found")
    m = top / bottom
    c = mean_y - m * mean_x
    return m, c
```

The same model with scikit-learn:

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression().fit([[1], [2], [3], [4]], [40, 70, 70, 90])
print(model.coef_[0], model.intercept_)    # 15 and 30, up to tiny rounding
```

The code file runs both methods, the nudge test and this comparison, and prints PASS for each check.

## What the sighted picture shows

When a sighted person opens this topic in a textbook, they usually see two drawings. Now you know both.

1. **A scatter plot with a line.** Four dots at (1, 40), (2, 70), (3, 70) and (4, 90), and a straight line climbing from left to right between them. Often short vertical lines join each dot to the line. Those are the errors: 5, 10, 5 and 0 rupees long.
2. **A U-shaped curve.** This is the cost valley, with a ball or an arrow moving down towards the bottom. It shows gradient descent. When both m and c are shown, it becomes a bowl, like the inside of a soup bowl.

Words you will hear:

- "Fit a line through the points": find m and c.
- "The line of best fit": the line with the smallest cost.
- "The residuals": the errors.
- "It converged": the steps became so small that m and c stopped changing.

## When it goes wrong

- **The learning rate is too large.** With 0.15 in place of 0.05, each step jumps right over the valley and lands higher on the other side. The cost goes 4875, then about 10883, then 24504, then 55368. It grows for ever. If your cost is rising, make the learning rate smaller first.
- **One strange ride.** Suppose ride D paid 190 in place of 90. The best line becomes m = 45, c = -20. One ride pulled the slope to 3 times its value, because squaring makes a big error very loud. Its km is also far from the average, so it pulls hard on the slope.
- **Going far outside the data.** We only saw rides of 1 to 4 km. The line says a 40 km ride costs 630 rupees. It may be nowhere near that. The line knows nothing about long rides.
- **The truth is not straight.** If y changes by a different amount for each km, a straight line cannot follow it. See polynomial regression.

## The most important line

```python
error = predict(x, m, c) - y
```

Everything comes from this one number. Squared and averaged, it is the cost. Multiplied by x and averaged, it tells m where to go. Averaged by itself, it tells c where to go.

## Mental model to keep

### As a picture

Think of the handrail beside a staircase. The stair number is the km, and the height of the rail is the fare.

- **c** is the height of the rail at the bottom, before the first stair.
- **m** is how much the rail rises with every stair. It rises the same amount each time, so the rail is straight.
- **Change c**, and the whole rail is fixed higher or lower, with the same slant.
- **Change m**, and the bottom of the rail stays at the same height, but the rail becomes steeper or flatter.
- **Between two stairs** the rail is still there. At 2.5 km, halfway between stair 2 and stair 3, the fare is 67.5.
- **The real rides** are four people, one on each of the first four stairs, each holding a hand at their own height. The **error** is the gap between the rail and a hand.
- **Learning** means adjusting the rail, its height and its slant, until it is as close as possible to all four hands together.

### As a rule, without a picture

Think of the auto meter. Start at c. Add m for every 1 of x. Choose the m and c that make the average squared error smallest.

## If you get confused, explore it by touch

These are only examples. The walkthrough does not depend on them.

- **The slope.** Lay a ruler on a table. Hold its left end still and push the right end away from you. Near the held end it hardly moves. At the far end it moves a lot. That is a change in m.
- **The intercept.** Push the whole ruler away from you without changing its tilt. Every part moves by the same amount. That is a change in c.
- **The cost valley.** Feel the inside of a bowl from the rim to the bottom and up the other side. The bottom is level. That is gradient 0.

## Check yourself

1. For the line y = 10x + 20, give the coordinates at km 0, 1, 2 and 3. Which one shows c?
2. Two lines have a gap of 5 at km 0, 5 at km 1 and 5 at km 2. Which knob was turned?
3. Three rides: 1 km paid 30, 2 km paid 40, 3 km paid 60. Using y = 10x + 20, what are the three errors and the cost?
4. For question 3, should m go up or down?

### Answers

1. (0, 20), (1, 30), (2, 40) and (3, 50). The first one, (0, 20), shows c, because x is 0 there.
2. The intercept, c. The gap is the same everywhere.
3. The line says 30, 40 and 50. The errors are 0, 0 and -10. The squares are 0, 0 and 100. The cost is 100 divided by 3, about 33.33.
4. Up. The gradient for m is 2 divided by 3, times -30, which is -20. It is negative, so m should increase.

## Try next

- [Multiple linear regression](02-multiple-linear-regression.md): more than one input, so the line becomes a tilted flat surface
- [Gradient descent with one knob, then two](../05-gradient-descent-and-optimisers/01-gradient-descent-with-one-knob-then-two.md)
- [Squared losses](../03-loss-and-cost-functions/02-squared-losses.md), and after it absolute and in-between losses
- [Ridge](05-ridge-regression-l2.md) and [lasso](06-lasso-regression-l1.md): keeping the slopes small on purpose
