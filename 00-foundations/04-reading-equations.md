# Reading equations

- **Category**: Foundations
- **Prerequisites**: [How to read these walkthroughs](01-how-to-read-these-walkthroughs.md)
- **Code file**: [04-reading-equations.py](../code/00-foundations/04-reading-equations.py)

## The idea in plain words

An equation is a sentence in short form. Each symbol is a word, and the equals sign is the verb "is". If you can say it in plain words, you have understood it.

On paper, a lot of meaning is carried by position. A small raised 2 means squared. A small lowered 2 means "number 2 in the list". A listener does not hear the position, so this file names every one of these cases.

## Letters and their labels

### Subscript: a small lowered label

`x_i` is read "x i" or "x sub i". The label says **which one**. It is not a calculation.

Take the list x = 3, 5, 4.

- x_1 is 3
- x_2 is 5
- x_3 is 4

The letter i stands for any position. So "x_i for i = 1 to 3" means all three, one after the other.

Two labels, as in `x_ij`, give a row and a column: row i, column j.

### Superscript: a small raised number

`x^2` is read "x squared". The raised number says **how many times to multiply x by itself**.

Be careful: in deep learning, a raised label inside brackets means a layer or an example number, not a power. `w^[2]` is "the weights of layer 2". The walkthroughs always say which one is meant.

### Marks on top of a letter

- **Hat**, a small pointed roof: an estimate or a prediction. "y hat" is the predicted y. We write `y_pred`.
- **Bar**, a short level line: an average. "x bar" is the mean of x. We write `mean_x`.
- **Arrow**, or a bold letter: a whole list of numbers, called a vector.
- **Tilde**, a small wave: a changed or noisy version of something.

## Greek letters you will meet

They are only names. These are their usual jobs.

- **alpha** and **eta**: the learning rate
- **beta**: a coefficient, or how much memory an optimiser keeps
- **gamma**: the discount in reinforcement learning, or the width of a kernel
- **delta**: a small change; the capital delta also means "the change in"
- **epsilon**: a very small number, or a random error
- **theta**: all the numbers a model learns, together
- **lambda**: the strength of a penalty, or an eigenvalue
- **mu**: the mean
- **sigma**: the standard deviation, and also the sigmoid function
- **capital sigma**: add everything up
- **capital pi**: multiply everything together
- **rho**: a correlation
- **phi** and **psi**: functions that change the input

## Adding many things: the sum sign

The sum sign is a capital sigma. Below it stands the starting number, and above it the last number.

```
sum of x_i, for i = 1 to 3
```

**Read aloud:** "the sum of x i, for i from 1 to 3."

It means: take each x and add them. 3 + 5 + 4 = **12**.

LaTeX: `\sum_{i=1}^{3} x_i`

It is the same as this loop:

```python
total = 0
for value in [3, 5, 4]:
    total += value
```

### What exactly is being added?

Everything written after the sum sign is done **for each item first**, and the adding comes after.

- The sum of x_i^2: square each one, then add. 9 + 25 + 16 = **50**.
- The square of the sum: add first, then square. 12 times 12 = **144**.

These are very different, and mixing them up is a common mistake. Brackets tell you which one is meant.

### A sum inside a sum

Two sum signs next to each other are a loop inside a loop. Take the sum over i = 1 to 2, and over j = 1 to 3, of i times j.

- i = 1: 1 + 2 + 3 = 6
- i = 2: 2 + 4 + 6 = 12
- Total: **18**

## Multiplying many things: the product sign

The product sign is a capital pi. The product of x_i for i = 1 to 3 is 3 times 5 times 4 = **60**.

LaTeX: `\prod_{i=1}^{3} x_i`

## The order of working

1. Brackets first.
2. Then powers.
3. Then times and divided by.
4. Then plus and minus.

For example, `2 + 3 * 4^2`: the power first, 16. Then times 3, 48. Then plus 2, **50**. With brackets, `(2 + 3) * 4^2` is 5 times 16 = **80**.

### Fractions

On paper, a long fraction line works as a pair of brackets around everything above it and another pair around everything below it. In plain text we must write those brackets.

- `12 / (2 + 4)` is 12 divided by 6 = **2**.
- `12 / 2 + 4` is 6 plus 4 = **10**.

## Functions

`f(x)` is read "f of x". It means the output of the rule f when the input is x. It is **not** f times x.

If f(x) = 15x + 30, then f(3) is 75.

`f(x; w)` or `f_w(x)` means: the input is x, and w holds the numbers the model has learned.

## Moving terms across an equation

Many derivations need one letter alone on one side. There is only one rule: **do the same thing to both sides.** The equation is like a balance scale. If you add or remove the same weight on both pans, it stays level.

To undo something, use its opposite. Minus undoes plus. Divided by undoes times. A logarithm undoes a power.

### Example 1: the fare was 75. How far did we go?

1. Start: `75 = 15*x + 30`
2. Take 30 from both sides: `45 = 15*x`
3. Divide both sides by 15: `3 = x`

So we went 3 km.

### Example 2: the same with letters

1. Start: `y = m*x + c`
2. Take c from both sides: `y - c = m*x`
3. Divide both sides by x: `(y - c) / x = m`

Check with numbers: (75 - 30) divided by 3 = **15**. In step 3 the brackets matter, because all of y - c is divided. Also, x must not be 0, since nothing can be divided by 0.

### What "moving across" really means

People say "c moves across and changes its sign". Nothing moves. We took c away from both sides. On the side where it was, it disappeared, and on the other side it appeared as minus c. In the same way, a number that multiplies one side ends up dividing the other.

## Other signs

- `=` is equal to. `!=` is not equal to. In books this is an equals sign with a slash through it.
- A wavy equals sign means about equal. We write "about".
- `<=` is less than or equal to. `>=` is greater than or equal to.
- `|x|` is the size of x without its sign. |-3| is 3. For a vector, two bars on each side mean its length.
- `x in S`, written with a sign like a rounded letter E, means x belongs to the set S.
- **argmax** is the input that gives the largest output. **max** is the largest output itself. If the scores of cat, dog and cow are 2, 9 and 4, the max is 9 and the argmax is dog.
- A curly letter d in a fraction is a partial derivative. An upside-down triangle, called **nabla**, is a gradient.

## Writing LaTeX

These few patterns cover most of machine learning.

- Subscript: `x_i`, and `x_{ij}` for more than one character
- Power: `x^2`, and `e^{-x}`
- Fraction: `\frac{top}{bottom}`
- Square root: `\sqrt{x}`
- Hat and bar: `\hat{y}`, `\bar{x}`
- Sum: `\sum_{i=1}^{n} x_i`
- Greek: `\alpha`, `\sigma`, `\theta`
- Partial derivative: `\frac{\partial J}{\partial w}`

## Mental model to keep

### As a picture

An equation is a balance scale with two pans. The equals sign is the middle. Whatever you do to one pan, do to the other. The sum sign is a worker going along a row of people, taking one thing from each, and putting everything in one bag.

### As a rule, without a picture

Say every equation as a sentence. Lowered means "which one". Raised means "how many times multiplied". Sum means loop and add. Work from inside the brackets outward. To free a letter, apply the opposite operation to both sides.

## Check yourself

1. For x = 1, 4, what is the sum of 2 times x_i?
2. Free x in 26 = 4x + 6.
3. Is `x_3` the same as `x^3`?

### Answers

1. 2 + 8 = 10.
2. Take 6 from both sides: 20 = 4x. Divide by 4: x = 5.
3. No. x_3 is the third item in the list. x^3 is x times x times x.

## Try next

- [Functions and their shapes](05-functions-and-their-shapes.md)
