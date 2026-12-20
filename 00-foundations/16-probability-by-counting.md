# Probability by counting people

- **Category**: Foundations
- **Prerequisites**: [Reading equations](04-reading-equations.md)
- **Code file**: [16-probability-by-counting.py](../code/00-foundations/16-probability-by-counting.py)

## The idea in plain words

Probability is a share. "The probability is 0.2" means: out of 100 similar cases, expect about 20.

Formulas of probability confuse many people. Counts hardly ever do. So in this repository we first imagine 100 cases, count them, and only then write the formula. All the rules below come from one small table of counts.

## The example we will use

You have 100 messages on your phone. Some are spam. Some contain the word "prize".

- 20 are spam. 15 of these contain "prize" and 5 do not.
- 80 are normal. 4 of these contain "prize" and 76 do not.

So the 100 messages are in four boxes: **15, 5, 4 and 76**. Everything in this file is calculated from these four numbers.

## Simple probability

Count the cases you want, and divide by all cases.

- P(spam) = 20 out of 100 = **0.2**
- P(prize) = 15 + 4 = 19 out of 100 = **0.19**

**Read aloud:** "the probability of spam is 0.2."

Every probability is between 0 and 1. 0 means never, and 1 means always.

**The opposite:** P(not spam) = 1 - 0.2 = **0.8**.

## Both at once: joint probability

How many messages are spam **and** contain "prize"? 15 out of 100.

P(spam and prize) = **0.15**

## One or the other

How many are spam **or** contain "prize", or both? Adding 20 and 19 gives 39, but that counts the 15 twice. So 20 + 19 - 15 = 24.

P(spam or prize) = 0.2 + 0.19 - 0.15 = **0.24**

## Conditional probability: change the group

**Among the spam messages**, how many contain "prize"? Now we look only at the 20 spam messages. 15 of them do.

P(prize given spam) = 15 out of 20 = **0.75**

It is written P(prize | spam). The upright bar is read "given". What stands after the bar is the group that we are looking at.

```
P(A | B) = P(A and B) / P(B)
```

**Read aloud:** "the probability of A given B equals the probability of A and B, divided by the probability of B."

Now the other way round. **Among the messages with "prize"**, how many are spam? There are 19 of them, and 15 are spam.

P(spam given prize) = 15 out of 19 = **0.789**

These two numbers, 0.75 and 0.789, answer different questions. One starts from spam, the other starts from the word. **The group after the bar is everything.** Mixing them up is the most common mistake in probability.

## The multiplication rule

Turn the conditional formula around:

P(A and B) = P(B) times P(A | B)

20 percent are spam, and 75 percent of those contain "prize": 0.2 times 0.75 = **0.15**. It matches the count.

## The total, from its parts

"Prize" can come from spam or from normal messages. Add both roads:

- From spam: 0.2 times 0.75 = 0.15
- From normal: 0.8 times 0.05 = 0.04
- Total: **0.19**

## Bayes' rule

Usually we know how often spam contains a word. We want the reverse: given the word, is it spam? Bayes' rule turns the question around.

```
P(spam | prize) = P(prize | spam) * P(spam) / P(prize)
```

**Read aloud:** "the probability of spam given prize equals the probability of prize given spam, times the probability of spam, divided by the probability of prize."

With numbers: 0.75 times 0.2, divided by 0.19 = **0.789**. The same as by counting.

The parts have names:

- **Prior**, P(spam) = 0.2: what you believed before reading the message.
- **Likelihood**, P(prize | spam) = 0.75: how well spam explains the word.
- **Evidence**, P(prize) = 0.19: how common the word is in general.
- **Posterior**, P(spam | prize) = 0.789: what you believe now.

One word has moved your belief from 0.2 to 0.789.

### When the prior is small

Suppose that only 2 messages in 100 are spam. The word behaves as before.

- Spam with "prize": 0.02 times 0.75 = 0.015
- Normal with "prize": 0.98 times 0.05 = 0.049
- Share of spam: 0.015 divided by 0.064 = **0.234**

The same word, and now the message is probably normal. Normal messages are so many that even their few accidents outnumber the spam. People often forget the prior, and so do badly tested models.

## Independence

Two events are independent if one tells you nothing about the other.

- Two coins: the first shows heads with 0.5. The second, with 0.5. Both: 0.5 times 0.5 = **0.25**.

**Only for independent events** may you simply multiply the probabilities.

Test spam and "prize": if they were independent, both together would be 0.2 times 0.19 = 0.038. The real value is 0.15. So they are strongly connected, and that is why the word is useful.

### "At least one"

Toss three coins. What is the probability of at least one head? Counting directly is long. Use the opposite: no head at all is 0.5 times 0.5 times 0.5 = 0.125. So at least one is 1 - 0.125 = **0.875**.

## Expected value

The expected value is the average result over very many repetitions. Multiply each result by its probability, and add.

```
E[x] = sum of x_i * P(x_i)
```

- **A die:** (1 + 2 + 3 + 4 + 5 + 6) divided by 6 = **3.5**. No single throw shows 3.5. It is the average of many throws.
- **A lottery ticket** costs 10 rupees and wins 500 with probability 0.01. The expected win is 0.01 times 500 = 5 rupees. So on average you lose **5** rupees with each ticket.

The **variance** is the expected squared distance from this mean. For the die it is about 2.92.

The expected value is important for training: the cost of a model is the average loss, which is an estimate of the expected loss on all possible data.

## The derivation

Bayes' rule in four lines:

1. `P(A and B) = P(B) * P(A | B)`, by the multiplication rule.
2. `P(A and B) = P(A) * P(B | A)`, the same rule, starting from A.
3. Both left sides are the same, so `P(B) * P(A | B) = P(A) * P(B | A)`.
4. Divide by P(B): **`P(A | B) = P(B | A) * P(A) / P(B)`**.

In counts, line 3 only says: 15 messages are 15 messages, whichever group you started from.

## Mental model to keep

### As a picture

A hall with 100 people. "Spam" people stand on the left, the others on the right. Now someone calls: "Everyone with the word, come to the front!" 15 come from the left and 4 from the right. Bayes' rule is turning to this small group at the front and asking how many of them came from the left.

### As a rule, without a picture

- "Given" changes the group you divide by.
- And: multiply along the road. Or: add, and take away what was counted twice.
- Posterior = likelihood times prior, divided by evidence.
- Multiply plain probabilities only if the events are independent.

## Check yourself

Of 100 students, 60 live in the hostel and 40 at home. 6 hostel students and 12 home students came late.

1. Given that a student was late, what is the probability that they live at home?
2. Given that a student lives at home, what is the probability of being late?

### Answers

1. 18 students were late, and 12 of them live at home: 12 out of 18, about 0.67.
2. 12 out of 40 = 0.3.

## Try next

- [Probability distributions](17-probability-distributions.md)
