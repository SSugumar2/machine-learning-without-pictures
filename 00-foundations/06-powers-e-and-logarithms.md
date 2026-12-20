# Powers, the number e, and logarithms

- **Category**: Foundations
- **Prerequisites**: [Reading equations](04-reading-equations.md), [Functions and their shapes](05-functions-and-their-shapes.md)
- **Code file**: [06-powers-e-and-logarithms.py](../code/00-foundations/06-powers-e-and-logarithms.py)

## The idea in plain words

A **power** multiplies a number by itself again and again. A **logarithm** asks the question backwards: how many times was it multiplied?

Both are everywhere in machine learning. Probabilities are multiplied together, and that soon gives numbers too small for a computer. Logarithms turn that multiplication into addition, which is safe and easy. This is the reason why nearly every loss function for classification has a log in it.

## Powers

`2^3` means 2 times 2 times 2 = 8. The 2 is the **base**. The 3 is the **exponent**.

### The rules, with numbers

- **Multiplying: add the exponents.** 2^3 times 2^2 = 2^5 = 32. Three 2s and two more 2s make five 2s.
- **Dividing: subtract the exponents.** 2^5 divided by 2^2 = 2^3 = 8. Two of the five 2s cancel.
- **A power of a power: multiply the exponents.** (2^3)^2 = 2^6 = 64. Two groups of three 2s.

### Exponents that are not counting numbers

These follow from the same rules.

- **Zero:** 2^0 = 1. Dividing 2^3 by 2^3 gives 1, and subtracting the exponents gives 0.
- **Negative:** 2^-3 = 1 divided by 2^3 = 0.125. A minus sign in the exponent means "one over". It does not make the result negative.
- **A half:** 9^0.5 = 3. It is the square root, because 9^0.5 times 9^0.5 is 9^1.

## The number e

e is a fixed number, about **2.71828**. It is as natural in growth as pi is in circles.

Put 1 rupee in a bank that pays 100 percent interest in a year.

- Interest added once, at the end: you have 2.
- Added twice, 50 percent each time: 1.5 times 1.5 = 2.25.
- Added 10 times, 10 percent each time: 2.594.
- Added 100 times: 2.705.
- Added 1000 times: 2.717.

The amount does not grow without limit. It settles at e. So e is what 1 becomes when it grows at a rate of 100 percent, without any pause.

Why machine learning likes e: the function `e^x` is its own slope. At any point, its height and its steepness are the same number. This makes derivatives simple.

### Points of e^x

- x = -2: 0.14
- x = -1: 0.37
- x = 0: 1
- x = 1: 2.72
- x = 2: 7.39
- x = 3: 20.09

Two facts to remember. **e^x is never negative and never 0.** And a larger x always gives a larger e^x. That is why softmax uses it: it turns any scores, even negative ones, into positive numbers, and keeps their order.

In code it is written `exp(x)`.

## Logarithms

`log2(8) = 3`

**Read aloud:** "log base 2 of 8 is 3." It means: 2 to the power 3 is 8.

Three bases are common.

- **Base 2**: used in information theory. The answers are in bits.
- **Base 10**: how many zeros. log10(1000) = 3.
- **Base e**: called the **natural logarithm**, written `ln` in maths books and `log` in Python. When a machine learning text says "log", it usually means this one. So do we.

### Points of the natural log

- x = 0.1: -2.30
- x = 0.5: -0.69
- x = 1: 0
- x = 2: 0.69
- x = 10: 2.30

The graph crosses the x axis at (1, 0). Between 0 and 1 the log is **negative**. Probabilities live exactly there, so the log of a probability is never positive. Notice also that 0.1 and 10 give the same size with opposite signs.

### The rules, with numbers in base 2

- **Log of a product: add.** log2(4 times 8) = log2(4) + log2(8) = 2 + 3 = 5. And 2^5 is 32.
- **Log of a division: subtract.** log2(32 divided by 4) = 5 - 2 = 3.
- **Log of a power: bring the exponent to the front.** log2(8^2) = 2 times 3 = 6.
- **Changing the base: divide.** log2(8) = ln(8) divided by ln(2) = 3.

There is **no** rule for the log of a sum. log(a + b) cannot be split.

## The derivation

Why does the log of a product become a sum?

1. Let `a = e^p`. So p is the log of a.
2. Let `b = e^q`. So q is the log of b.
3. Multiply them: `a * b = e^p * e^q`.
4. Multiplying powers adds the exponents: `a * b = e^(p + q)`.
5. Read that line backwards: the log of a times b is p + q.
6. Put back what p and q are: **`log(a * b) = log(a) + log(b)`**.

The power rule follows at once. a^2 is a times a, so its log is log(a) + log(a), which is 2 times log(a).

## Why loss functions use logs

### Reason 1: multiplication becomes addition

A model gives the right answer for three examples with probabilities 0.9, 0.8 and 0.5. The probability of getting all three right is 0.9 times 0.8 times 0.5 = **0.36**.

With logs:

- log of 0.9 = -0.105
- log of 0.8 = -0.223
- log of 0.5 = -0.693
- The sum: **-1.022**

And e^-1.022 is 0.36 again. Nothing was lost.

### Reason 2: the computer does not run out of room

Multiply 0.01 by itself 200 times. The true answer is far smaller than the smallest number an ordinary computer number can hold, so the computer gives exactly **0**. This is called underflow, and all the information is gone. The sum of the logs is **-921.03**, an ordinary number.

### Reason 3: confident mistakes are punished hard

The loss for one example is often minus the log of the probability given to the right answer.

- Probability 1: loss 0
- 0.9: loss 0.105
- 0.5: loss 0.693
- 0.1: loss 2.303
- 0.01: loss 4.605

Going down this list, the model was less and less sure of the right answer. The loss rises slowly at first and then quickly. If the model gives the right answer a probability close to 0, the loss grows without end.

## Mental model to keep

### As a picture

Think of a sheet of paper folded again and again. The exponent is the number of folds, and the power is the number of layers: 3 folds, 8 layers. The logarithm is someone who feels the 8 layers and tells you "3 folds".

### As a rule, without a picture

- Exponent: how many times we multiplied. Logarithm: finds that count.
- Log turns times into plus, divided by into minus, and powers into multipliers.
- The log of 1 is 0. The log of a number between 0 and 1 is negative.
- e^x is always positive, and it is its own slope.

## Check yourself

1. What is 3^2 times 3^2?
2. What is log2(16)? And log2(16 times 2)?
3. A probability is 0.3. Is its log positive or negative?

### Answers

1. 3^4 = 81.
2. 4, and 4 + 1 = 5.
3. Negative, because 0.3 is between 0 and 1.

## Try next

- [Derivatives by the nudge test](07-derivatives-by-the-nudge-test.md)
- [Information](19-information.md), where logs measure surprise
