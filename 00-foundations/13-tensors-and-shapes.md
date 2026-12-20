# Tensors and shapes

- **Category**: Foundations
- **Prerequisites**: [Matrices](11-matrices.md)
- **Code file**: [13-tensors-and-shapes.py](../code/00-foundations/13-tensors-and-shapes.py)

## The idea in plain words

A tensor is a block of numbers with any number of directions. A single number, a list and a table are all tensors. Deep learning needs more directions than a table has, for example a pile of colour photographs.

Nobody pictures a block with 5 directions. Everyone, sighted or not, works with its **shape**: a short list of sizes. This file teaches you to think in shapes. It is one area where a blind programmer is at no disadvantage, because the shape is already text.

## From one number to many directions

- **Scalar**, 0 directions: one number, such as 7. Shape ().
- **Vector**, 1 direction: a list of 3 numbers. Shape (3).
- **Matrix**, 2 directions: 2 rows and 3 columns. Shape (2, 3).
- **3 directions**: a pile of 5 such tables. Shape (5, 2, 3).
- **4 directions**: a batch of colour pictures. Shape (32, 28, 28, 3).

Each direction is called an **axis**, or a dimension. They are numbered from 0.

### Reading a shape

Read (32, 28, 28, 3) from left to right, like a postal address from the largest to the smallest: 32 pictures, each with 28 rows, each row with 28 columns, each place with 3 colours.

To count all the numbers, multiply: 32 times 28 times 28 times 3 = **75264**. For grey pictures the last size is 1, and there are 25088.

Text works the same way. 16 sentences, each with 50 words, each word a vector of 300 numbers: shape (16, 50, 300), and 240000 numbers.

The first axis is nearly always the **batch**: how many examples are processed together.

**A warning:** libraries order the axes differently. TensorFlow usually puts the colours last. PyTorch puts them before the rows: (32, 3, 28, 28).

## Working along an axis

We use this table, with shape (2, 3):

- Row 1: 1, 2, 3
- Row 2: 4, 5, 6

**Sum over axis 0** gives (5, 7, 9). **Sum over axis 1** gives (6, 15).

Many people mix these up. The rule is: **the axis you name is the one that disappears.** Axis 0 has size 2, the rows. Summing over it removes the rows, and 3 column totals remain. Axis 1 has size 3, the columns. Summing over it removes the columns, and 2 row totals remain.

- (2, 3), sum over axis 0: shape (3)
- (2, 3), sum over axis 1: shape (2)

## Changing the shape

**Reshape** keeps the numbers in the same reading order and cuts them into new rows. Our table in shape (3, 2):

- Row 1: 1, 2
- Row 2: 3, 4
- Row 3: 5, 6

**Transpose** also gives shape (3, 2), but it is a different table, because it turns rows into columns:

- Row 1: 1, 4
- Row 2: 2, 5
- Row 3: 3, 6

Same shape, different contents. This mistake gives no error message, so check it with care.

**Flatten** is a reshape into one long list. A picture of 28 by 28 becomes a vector of 784.

The count of numbers must stay the same. (2, 3) can become (3, 2), (6) or (1, 6), but not (4, 2).

## Broadcasting

You can add a small tensor to a large one, and the library repeats the small one as needed. This is called broadcasting.

**Add (10, 20, 30) to our table.** The list has shape (3). It is added to every row:

- Row 1: 11, 22, 33
- Row 2: 14, 25, 36

**Add a column with 100 and 200**, shape (2, 1). Each is added along its whole row:

- Row 1: 101, 102, 103
- Row 2: 204, 205, 206

### The rule

Write the two shapes and compare them **from the right end**. Two sizes fit if they are equal, or if one of them is 1. If one shape is shorter, imagine 1s in front of it.

- (2, 3) and (3): 3 and 3 fit. Then 2 and nothing, which counts as 1. The result is **(2, 3)**.
- (2, 3) and (2, 1): 3 and 1 fit, 2 and 2 fit. The result is **(2, 3)**.
- (32, 1, 10) and (5, 10): 10 and 10, 1 and 5, 32 and nothing. The result is **(32, 5, 10)**.
- (2, 3) and (2): 3 and 2 do not fit. **Error.**

## The shape list: how to follow a network

For every network we keep a shape list. It replaces the drawing with circles and lines.

Take a network that reads a 28 by 28 picture of a digit and gives 10 scores. The batch has 32 pictures.

1. Input: (32, 784)
2. Multiply by the first weights, (784, 128): the inner 784s match. Result (32, 128).
3. Add the first bias, (128): broadcast to every picture. Still (32, 128).
4. Activation: works on each number alone, so the shape stays (32, 128).
5. Multiply by the second weights, (128, 10): result (32, 10).
6. Add the second bias, (10): still (32, 10).

So we get 10 scores for each of the 32 pictures. The batch size, 32, passes through the whole network unchanged.

### Counting the learned numbers

- First layer: 784 times 128 = 100352 weights, plus 128 biases = **100480**.
- Second layer: 128 times 10 = 1280 weights, plus 10 biases = **1290**.
- Total: **101770**.

The batch size is not part of this count. The same weights are used for every picture.

## The derivation

Why is the number of learned values in a dense layer "inputs times outputs, plus outputs"?

1. Each output neuron looks at every input, and has one weight for each. That is `inputs` weights.
2. Each output neuron also has its own bias. That makes `inputs + 1` values per neuron.
3. There are `outputs` neurons: `(inputs + 1) * outputs`.
4. Multiply out: **`inputs * outputs + outputs`**.

Check: (784 + 1) times 128 = 100480.

## Mental model to keep

### As a picture

Think of a library. The shape (5, 8, 30) is 5 shelves, each with 8 books, each with 30 pages. To find one page you say three numbers, from the largest thing to the smallest. Summing over an axis is like asking "how many pages in each book?": you no longer care about the single pages, so that axis is gone.

### As a rule, without a picture

- The shape is an address, from large to small. The batch comes first.
- Multiplying the sizes gives the count of numbers.
- The axis you sum over disappears.
- In matrix multiplication the inner sizes must match, and they disappear.
- Broadcasting: compare from the right. Equal, or 1.

## Check yourself

1. A layer gets an input of shape (8, 20) and its weights are (20, 5). What is the shape of the output?
2. How many learned values does this layer have, with biases?
3. A tensor of shape (4, 6) is averaged over axis 0. What is the new shape?

### Answers

1. (8, 5).
2. 20 times 5, plus 5 = 105.
3. (6). Axis 0, with size 4, disappears.

## Try next

- [Describing data with numbers](14-describing-data-with-numbers.md)
