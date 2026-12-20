# The chain rule

- **Category**: Foundations
- **Prerequisites**: [Derivatives by the nudge test](07-derivatives-by-the-nudge-test.md)
- **Code file**: [08-the-chain-rule.py](../code/00-foundations/08-the-chain-rule.py)

## The idea in plain words

Often one thing changes a second thing, and the second changes a third. The chain rule tells you how the first affects the last: **multiply the effects along the way.**

Suppose 1 litre of petrol takes your scooter 40 km, and you earn 3 rupees for every km. Then 1 more litre earns you 40 times 3 = 120 rupees more. You have just used the chain rule.

A deep network is a long chain. A weight changes a neuron, the neuron changes the next layer, and so on until the cost. Training a network means using this rule again and again. That is what backpropagation is.

## The example we will use

`y = (3x + 1)^2` at x = 2.

There are two machines, one after the other.

- **The inner machine:** u = 3x + 1. For x = 2, u = 7.
- **The outer machine:** y = u^2. For u = 7, y = 49.

## Following a nudge through the chain

Nudge x from 2 to 2.001.

1. The inner machine: u goes from 7 to 7.003. The nudge of 0.001 has become 0.003. **The inner machine multiplied it by 3.**
2. The outer machine: y goes from 49 to 49.042009. The nudge of 0.003 has become about 0.042. **The outer machine multiplied it by about 14.**
3. All together: 0.042009 divided by 0.001 = 42.009. So x affects y by a factor of about **42**, which is 3 times 14.

## The rule

```
dy/dx = dy/du * du/dx
```

**Read aloud:** "d y by d x equals d y by d u, times d u by d x."

In words: the slope of the whole chain is the slope of the outer part, times the slope of the inner part.

For our example:

- Outer slope: the derivative of u^2 is 2u. With u = 7, that is **14**.
- Inner slope: the derivative of 3x + 1 is **3**.
- Product: **42**.

One point causes most mistakes: the outer slope is calculated **at the value of u, which is 7, and not at x**. Each machine is asked about its slope at the input it really received. This is why a network must first run forward and remember its values, and only then go backward.

LaTeX: `\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}`

## The derivation

1. A tiny nudge dx into the inner machine gives a change du. By the meaning of the derivative, `du = (du/dx) * dx`.
2. That du is the nudge into the outer machine. It gives `dy = (dy/du) * du`.
3. Put line 1 into line 2: `dy = (dy/du) * (du/dx) * dx`.
4. Divide both sides by dx: **`dy/dx = (dy/du) * (du/dx)`**.

Each machine only multiplies the nudge it receives and passes it on.

## A longer chain

`y = square root of (2x^2 + 1)` at x = 2. Three machines:

1. a = x^2. Value 4. Slope 2x = **4**.
2. b = 2a + 1. Value 9. Slope **2**.
3. y = square root of b. Value 3. Slope 1 / (2 times the square root of b) = 1/6, about **0.167**.

Multiply all three: 4 times 2 times 1/6 = **1.333**. The nudge test on the whole function gives the same.

A chain of any length works this way. There is always one slope for each machine, and they are all multiplied.

## When there is more than one path

Sometimes x reaches y by two roads. Take y = a times b, where a = 2x and b = x + 1, at x = 3.

- a = 6, b = 4, y = 24.

**Road 1, through a.** a answers x with a factor of 2. y answers a with a factor of b, which is 4. Together: 4 times 2 = **8**.

**Road 2, through b.** b answers x with a factor of 1. y answers b with a factor of a, which is 6. Together: 6 times 1 = **6**.

**Add the roads:** 8 + 6 = **14**. The nudge test on the whole function gives 14.

So there are two parts to the complete rule:

- **Along one road, multiply.**
- **Where roads meet, add.**

In a network, one neuron usually feeds many neurons in the next layer, so its effect on the cost arrives by many roads. All of them are added.

## A chain you will use often: the sigmoid

The sigmoid is `s(x) = 1 / (1 + e^-x)`. Its derivative, found with the chain rule, has a very neat form.

1. Let `u = 1 + e^-x`. Then `s = 1/u`.
2. The outer slope: the derivative of 1/u is `-1/u^2`.
3. The inner slope: the derivative of e^-x is `-e^-x`, because the minus sign in the exponent is one more small chain.
4. Multiply. Two minus signs give plus: `e^-x / u^2`.
5. Split it into two fractions: `(1/u) * (e^-x / u)`.
6. The first is s. The second is 1 - s, because `e^-x / u = (u - 1)/u = 1 - 1/u`.
7. So **the derivative of the sigmoid is `s * (1 - s)`**.

With numbers:

- At x = 0: s = 0.5, so the slope is 0.5 times 0.5 = **0.25**. This is the steepest place.
- At x = 2: s = 0.881, so the slope is 0.881 times 0.119 = **0.105**.

## What happens in very long chains

Multiply 0.25 by itself 10 times. You get about **0.00000095**. Almost nothing is left of the nudge.

Multiply 2 by itself 10 times. You get **1024**. The nudge has become huge.

These are the two famous problems of deep networks. If most slopes are below 1, the effect of the early layers fades away: **vanishing gradients**. If most are above 1, it blows up: **exploding gradients**. Both are only the chain rule with many links.

## What the sighted picture shows

A sighted learner sees boxes joined by arrows from left to right: x, then u, then y. The slope of each machine is written on its arrow. For two roads, the arrows separate and join again. Such a drawing is called a **computational graph**. As a list it is:

- x goes to a, slope 2
- x goes to b, slope 1
- a goes to y, slope 4
- b goes to y, slope 6

## Mental model to keep

### As a picture

Think of bicycle gears. Turn the pedals once, and the first gear turns the second by some factor, and that turns the wheel by another factor. To know how far the wheel turns for one turn of the pedals, multiply the factors. If one gear is stuck, with factor 0, the wheel does not move, however hard you pedal.

### As a rule, without a picture

Write one slope for each step, each at the value that step really received. Multiply along a road. Add where roads join.

## Check yourself

1. Find the derivative of (2x - 1)^3 at x = 2.
2. Find the derivative of e^(3x) at x = 0.
3. Three machines in a row have slopes 5, 0 and 8. What is the slope of the whole chain?

### Answers

1. The inside is 3. The outer slope is 3 times 3^2 = 27. The inner slope is 2. The product is 54.
2. The outer slope is e^0 = 1. The inner slope is 3. The product is 3.
3. 0. One machine that does not answer blocks everything.

## Try next

- [Partial derivatives and gradients](09-partial-derivatives-and-gradients.md)
