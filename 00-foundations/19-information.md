# Information

- **Category**: Foundations
- **Prerequisites**: [Powers, the number e, and logarithms](06-powers-e-and-logarithms.md), [Probability by counting people](16-probability-by-counting.md)
- **Code file**: [19-information.py](../code/00-foundations/19-information.py)

## The idea in plain words

"The sun rose this morning." You learn nothing, because you knew it already. "It snowed in Chennai." That tells you a lot, because it is so unlikely.

Information is **surprise**. The less likely something was, the more you learn when it happens. Four tools are built on this idea, and you will meet all of them in machine learning: entropy in decision trees, cross-entropy in classification, KL divergence in variational autoencoders, and mutual information in choosing features.

## Surprise

```
surprise = -log2(p)
```

**Read aloud:** "surprise equals minus log base 2 of p."

- p = 1: surprise **0**. It was certain.
- p = 0.5: **1**
- p = 0.25: **2**
- p = 0.125: **3**

The unit is a **bit**. One bit is the answer to one fair yes or no question. A probability of 0.25 means one out of four equal possibilities, and you need 2 yes or no questions to find it.

Why a log? If two independent things happen, their probabilities multiply, but we want the surprises to **add**. The log does exactly that.

## Entropy: the average surprise

Take each possible result, multiply its surprise by its probability, and add.

```
H(p) = - sum of p_i * log2(p_i)
```

**Read aloud:** "the entropy of p is minus the sum of p i times log base 2 of p i."

**A fair coin:** 0.5 times 1, plus 0.5 times 1 = **1 bit**. You cannot guess it.

**A coin with 0.9 heads:**

- Heads: surprise 0.152. Times 0.9 = 0.137.
- Tails: surprise 3.322. Times 0.1 = 0.332.
- Total: **0.469 bits**.

A tail is a big surprise, but a rare one. On average this coin surprises you less, because you can usually guess it.

**Four equal choices:** **2 bits**. **A certain result:** **0**.

**Weather:** sun 0.5, rain 0.25, cloud 0.25. The entropy is 0.5 times 1, plus 0.25 times 2, plus 0.25 times 2 = **1.5 bits**.

So entropy measures **uncertainty**. It is largest when everything is equally likely, and 0 when one thing is certain. A decision tree chooses the question that lowers the entropy most.

## Cross-entropy: surprise when you believe the wrong thing

The real coin is fair: p = (0.5, 0.5). But you believe q = (0.9, 0.1). Your surprise follows your **belief**, while the events follow **reality**.

- Heads comes half of the time, and surprises you by 0.152.
- Tails comes half of the time, and surprises you by 3.322.
- Average: 0.5 times 0.152, plus 0.5 times 3.322 = **1.737 bits**.

```
H(p, q) = - sum of p_i * log2(q_i)
```

**Read aloud:** "the cross-entropy of p and q is minus the sum of p i times log base 2 of q i." The probability outside the log is the truth. The one inside is the belief.

If you had believed the truth, the average would be only **1 bit**. Wrong beliefs always cost extra surprise.

### As a loss function

In classification the truth is one certain class. Let the true class be dog, so p = (cat 0, dog 1, cow 0). The model says q = (0.2, 0.7, 0.1).

Only the dog term remains, because the others are multiplied by 0. The loss is -log(0.7) = **0.357**. If the model had given the dog only 0.2, the loss would be **1.609**.

Deep learning uses the natural log here, so the unit is called a **nat**. One bit is 0.693 nats. The best model is the same either way.

## KL divergence: the extra cost

How much extra surprise did the wrong belief cause? Cross-entropy minus entropy: 1.737 - 1 = **0.737 bits**.

```
KL(p || q) = sum of p_i * log2(p_i / q_i)
```

**Read aloud:** "the K L divergence of q from p is the sum of p i times log base 2 of p i over q i." The two bars only separate the two distributions.

- It is **0** when both are the same.
- It is never negative.
- It is **not symmetric**. From p to q it is 0.737, but from q to p it is **0.531**. So it is not a real distance. The order must always be stated.
- If q gives 0 to something that really can happen, it is infinite. Never tell a model that something possible is impossible.

## Jensen-Shannon divergence: a fair version

To treat both sides equally, compare each of them with their average, m = (0.7, 0.3).

- KL from p to m: 0.126
- KL from q to m: 0.168
- The average of the two: **0.147**

It is symmetric and always between 0 and 1 in bits. The theory of GANs uses it.

## Mutual information: what one thing tells about another

Take two yes or no questions about 100 days: does the sky look dark in the morning, and does it rain later?

- dark and rain: 0.4
- dark and no rain: 0.1
- clear and rain: 0.1
- clear and no rain: 0.4

Each question alone has an entropy of 1 bit. If they had nothing to do with each other, every box would be 0.25.

```
I(x, y) = sum of P(x, y) * log2( P(x, y) / (P(x) * P(y)) )
```

Here it is **0.278 bits**. So if you know about the sky, 0.278 of the 1 bit of uncertainty about rain is gone. It is 0 only if the two are independent.

Unlike correlation, it also notices relations that are not straight lines. That makes it useful for choosing features.

## The derivation

Why is cross-entropy equal to entropy plus KL?

1. Start with `KL = sum of p_i * log(p_i / q_i)`.
2. The log of a division is a difference: `sum of p_i * log(p_i) - sum of p_i * log(q_i)`.
3. The first part is minus the entropy: `-H(p)`.
4. The second part, with its minus sign, is the cross-entropy: `+H(p, q)`.
5. So `KL = H(p, q) - H(p)`. Move H(p) to the other side: **`H(p, q) = H(p) + KL(p || q)`**.

Check: 1 + 0.737 = 1.737.

Why this matters: during training the truth p does not change, so H(p) is a constant. **Making the cross-entropy smaller is therefore exactly the same as making the KL divergence smaller.** The model's belief is moved towards the truth.

## Mental model to keep

### As a picture

You are playing a guessing game with yes or no questions. Entropy is the average number of questions that a perfect player needs. Cross-entropy is the number that you need when you have studied the wrong list. KL is the number of questions you wasted.

### As a rule, without a picture

- Surprise: minus the log of the probability.
- Entropy: average surprise, when your belief is right.
- Cross-entropy: average surprise, when your belief is q but the truth is p.
- KL: the difference between the two.
- Mutual information: how much knowing one thing reduces the uncertainty of the other.

## Check yourself

1. What is the entropy of a fair choice among 8 doors?
2. The truth is certain, (1, 0), and the model says (0.5, 0.5). What is the KL divergence in bits?
3. Can a cross-entropy be smaller than the entropy of the truth?

### Answers

1. 3 bits.
2. 1 bit. Here the entropy of the truth is 0, so KL and cross-entropy are the same.
3. No, because KL is never negative.

## Try next

- [The shape of a cost surface](20-the-shape-of-a-cost-surface.md)
