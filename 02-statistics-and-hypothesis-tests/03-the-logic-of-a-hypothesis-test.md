# The logic of a hypothesis test

- **Category**: Statistics and hypothesis tests
- **Graphs used**: none.
- **Prerequisites**: [Probability by counting people](../00-foundations/16-probability-by-counting.md), [Confidence intervals](02-confidence-intervals.md)
- **Code file**: [03-the-logic-of-a-hypothesis-test.py](../code/02-statistics-and-hypothesis-tests/03-the-logic-of-a-hypothesis-test.py)

## The idea in plain words

A hypothesis test asks: could this result easily happen by chance alone?

1. The **null hypothesis**: the boring explanation, such as "the coin is fair".
2. The **alternative**: what we suspect instead, such as "the coin is not fair".
3. The **p-value**: if the null were true, the chance of a result at least as extreme as ours.
4. If the p-value is below a chosen limit, **alpha**, usually 0.05, we **reject** the null.

Two ways to be wrong:

- **Type 1 error:** rejecting a true null, a false alarm. Its rate is alpha.
- **Type 2 error:** missing a real effect. **Power** is 1 minus this: the chance of catching a real effect.

**Two-tailed** tests count extreme results in both directions; **one-tailed** tests count only the direction suspected beforehand.

## The example we will use

A coin is flipped **20** times and lands heads **15** times. Is it fair?

## The equation, piece by piece

```
chance of exactly j heads in n fair flips = C(n, j) / 2^n
p-value (two-tailed) = chance of 15 or more + chance of 5 or fewer
power = chance of rejecting, if the alternative is true
```

- **C(n, j)**: the number of ways to choose which j flips are heads.

## The derivation

Why the two tails are equal here: with a fair coin, 15 or more heads is exactly as likely as 15 or more tails, which is 5 or fewer heads. So the two-tailed p-value is twice one tail.

Why the type 1 error rate is the rejection rule's chance under the null: we reject whenever the result falls in the rejection region. If the null is true, that happens exactly as often as the region's chance.

## Walkthrough with numbers

### The p-value

- Chance of 15 or more heads with a fair coin: **0.0207**.
- Two-tailed p-value: **0.0414**. scipy's binomial test agrees.
- One-tailed, if we had suspected more heads from the start: **0.0207**.

In 100 worlds where the coin is fair, about **4.1** would give a result this lopsided. That is below 5 in 100, so at alpha 0.05 we reject "the coin is fair".

### The errors of this rule

The rule "reject if 15 or more heads, or 5 or fewer":

- Its real type 1 error rate: **0.0414**, a little below 0.05 because counts jump in whole steps.
- If the coin really lands heads 70 percent of the time, the power is only **0.4164**. The type 2 error rate is **0.5836**: more often than not, 20 flips would miss this unfair coin.

### More flips

With 100 flips and the rule "61 or more, or 39 or fewer":

- Type 1 error rate **0.0352**.
- Power at 70 percent: **0.979**.

More data makes real effects much easier to catch.

## The code

```python
upper = sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n
p_two = 2 * upper
```

## What the sighted picture shows

A bar chart of how often each number of heads happens with a fair coin, a hill centred at 10, with the bars at 15 and beyond, and 5 and below, shaded. A second hill centred at 14, for the unfair coin, overlapping the first.

## When it goes wrong

- **A p-value is not the chance the null is true.** It assumes the null and asks how surprising the data is.
- **Not significant is not proof of no effect**, especially with low power.
- **Many tests:** with 20 tests at alpha 0.05, about 1 false alarm is expected.
- **Choosing one-tailed after seeing the data** halves the p-value unfairly.

## The most important line

```python
p_two = 2 * upper
```

How often pure chance would look at least this surprising.

## Mental model to keep

### As a picture

A courtroom. The coin is presumed innocent (fair). The p-value asks how unusual the evidence would be if it were innocent. Only very unusual evidence leads to a guilty verdict, and even then mistakes in both directions can happen.

### As a rule, without a picture

Assume the null. p-value = chance of a result at least this extreme. Reject if p < alpha. Type 1 = false alarm (rate alpha). Type 2 = miss. Power = 1 - type 2 rate; grows with sample size.

## If you get confused, explore it by touch

Flip a coin you know is fair 20 times, write down the number of heads, and repeat many times. Count how often you get 15 or more, or 5 or fewer. That share is the p-value.

## Check yourself

1. A p-value of 0.03. In 100 worlds where the null is true, about how many would give a result this extreme?
2. Power 0.8. What is the type 2 error rate?
3. Why did 20 flips have low power?

### Answers

1. 3.
2. 0.2.
3. With few flips, a coin with a real lean still often lands near half heads by chance.

## Try next

- [Checking assumptions](04-checking-assumptions.md)
