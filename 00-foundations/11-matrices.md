# Matrices

- **Category**: Foundations
- **Prerequisites**: [Vectors](10-vectors.md)
- **Code file**: [11-matrices.py](../code/00-foundations/11-matrices.py)

## The idea in plain words

A matrix is a table of numbers. It has rows and columns.

It has two uses. It can **hold data**: one row for each ride, one column for each measurement. And it can **do work**: multiply it by a list, and it gives you a new list. A layer of a neural network is a matrix doing work.

Matrix multiplication looks strange the first time. It is only many dot products, done in a fixed order.

## How we describe a matrix

We give the shape first, **rows by columns**, and then one row at a time.

A is 2 by 2:

- Row 1: 1, 2
- Row 2: 3, 4

The number in row 2, column 1 is 3. It is written `A_21`, read "A two one". Row first, then column.

## Adding and transposing

**Adding:** both tables must have the same shape. Add the matching places. A plus the matrix with rows (5, 6) and (7, 8) gives the rows (6, 8) and (10, 12).

**Transposing:** rows become columns. The 2 by 3 matrix with rows (1, 2, 3) and (4, 5, 6) becomes a 3 by 2 matrix with rows (1, 4), (2, 5) and (3, 6). It is written with a raised T, `A^T`. Here the T is not a power.

## Matrix times vector

Do you remember the auto, with 15 rupees per km and 30 to start? Here it is for four rides at once.

The data matrix X is 4 by 2. Each row is one ride. Column 1 is the km. Column 2 is always 1, because every ride pays the starting fare once.

- Row 1: 1, 1
- Row 2: 2, 1
- Row 3: 3, 1
- Row 4: 4, 1

The vector w holds the two learned numbers: (15, 30).

**The rule: each row of the matrix, dot the vector.**

- Row 1: 1 times 15, plus 1 times 30 = **45**
- Row 2: 2 times 15, plus 1 times 30 = **60**
- Row 3: 3 times 15, plus 1 times 30 = **75**
- Row 4: 4 times 15, plus 1 times 30 = **90**

One short expression, `X w`, has calculated all four fares. With a million rides it would be the same short expression.

## Matrix times matrix

**The rule: the number in row i, column j of the answer is row i of the first matrix, dot column j of the second.**

A has rows (1, 2) and (3, 4). B has rows (5, 6) and (7, 8). So the columns of B are (5, 7) and (6, 8).

- Answer row 1, column 1: (1, 2) dot (5, 7) = 5 + 14 = **19**
- Row 1, column 2: (1, 2) dot (6, 8) = 6 + 16 = **22**
- Row 2, column 1: (3, 4) dot (5, 7) = 15 + 28 = **43**
- Row 2, column 2: (3, 4) dot (6, 8) = 18 + 32 = **50**

So A times B has rows (19, 22) and (43, 50).

### The order matters

B times A has rows (23, 34) and (31, 46). It is a different answer. With ordinary numbers, 2 times 3 and 3 times 2 are the same. With matrices they usually are not.

### Which shapes fit together

The **inner** numbers must match, and the **outer** numbers give the shape of the answer.

- 4 by **2** times **2** by 1: the 2s match. The answer is 4 by 1.
- 2 by **3** times **2** by 2: 3 and 2 do not match. It cannot be done.

The reason is the dot product: a row with 3 numbers cannot be paired with a column of 2. Most errors in deep learning code are about this, so always say the shapes to yourself.

## The identity matrix

It has 1 on the diagonal and 0 everywhere else. For 2 by 2, the rows are (1, 0) and (0, 1). Multiplying by it changes nothing, like multiplying a number by 1. It is written I.

## The inverse

The inverse of a matrix undoes its work. Their product is the identity. It is written `A^-1`.

M has rows (2, 1) and (1, 1). Its inverse has rows (1, -1) and (-1, 2).

### What it is good for

You buy 2 teas and 1 biscuit for 5 rupees. Your friend buys 1 tea and 1 biscuit for 3 rupees. What does each cost?

As a matrix question: M times (tea, biscuit) = (5, 3). Multiply both sides by the inverse:

- Tea: 1 times 5, minus 1 times 3 = **2**
- Biscuit: -1 times 5, plus 2 times 3 = **1**

Check: 2 times 2, plus 1 = 5. And 2 + 1 = 3. The exact formula for linear regression with many inputs uses an inverse in the same way.

## The determinant

For a 2 by 2 matrix with rows (a, b) and (c, d), the determinant is **a times d, minus b times c**.

- For M: 2 times 1, minus 1 times 1 = **1**.
- For A: 1 times 4, minus 2 times 3 = **-2**.

Its meaning: how much the matrix stretches an area. The matrix with rows (3, 0) and (0, 2) makes everything 3 times as long and 2 times as wide, so areas become 6 times as large, and the determinant is **6**. A minus sign means the shape was also flipped over, like a glove turned from left to right.

### When the determinant is 0

Take rows (1, 2) and (2, 4). The determinant is 4 - 4 = **0**. Row 2 is just 2 times row 1, so it brings nothing new. This matrix flattens every area into a line. What has been flattened cannot be restored, so there is **no inverse**.

The **rank** is the number of rows that really bring something new. Here it is 1 and not 2. In data, this happens when one column can be calculated from others, for example the distance in km and the same distance in metres.

## The derivation

Where does the inverse of a 2 by 2 matrix come from? M has rows (a, b) and (c, d). We want to solve `a*x + b*y = p` and `c*x + d*y = q`.

1. Multiply the first equation by d: `a*d*x + b*d*y = p*d`.
2. Multiply the second by b: `b*c*x + b*d*y = b*q`.
3. Subtract. The y parts cancel: `(a*d - b*c)*x = d*p - b*q`.
4. Divide: `x = (d*p - b*q) / (a*d - b*c)`.
5. In the same way: `y = (a*q - c*p) / (a*d - b*c)`.
6. Written as a matrix that works on (p, q): **rows (d, -b) and (-c, a), all divided by the determinant.**

In words: swap the two numbers on the diagonal, change the sign of the other two, and divide by the determinant. Step 4 also shows why a determinant of 0 is a problem. We would have to divide by 0.

Check with A: rows (4, -2) and (-3, 1), divided by -2, give (-2, 1) and (1.5, -0.5). Multiplied by A, this gives the identity.

## What the sighted picture shows

A matrix is printed as a block of numbers between two tall brackets. As a worker, it is drawn as a square grid before and after: the matrix stretches, turns or leans the whole grid. Straight lines stay straight, and the origin stays where it is.

## Mental model to keep

### As a picture

A matrix is an office with several clerks, one for each row. You give every clerk the same list. Each clerk has their own private weights, makes one dot product, and hands you one number. The answers of all the clerks, in order, are the new list.

### As a rule, without a picture

- Shape: rows by columns.
- Multiply: row dot column. Inner sizes must match.
- The order matters.
- Determinant 0: something was lost, and there is no inverse.

## Check yourself

1. The matrix has rows (2, 0) and (1, 3). Multiply it by the vector (1, 2).
2. Can a 5 by 3 matrix be multiplied by a 3 by 7 matrix? What is the shape of the answer?
3. Is there an inverse for the matrix with rows (1, 1) and (3, 3)?

### Answers

1. Row 1: 2 + 0 = 2. Row 2: 1 + 6 = 7. The answer is (2, 7).
2. Yes. The answer is 5 by 7.
3. No. The determinant is 3 - 3 = 0.

## Try next

- [Eigenvalues and eigenvectors](12-eigenvalues-and-eigenvectors.md)
- [Tensors and shapes](13-tensors-and-shapes.md)
